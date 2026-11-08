"""Cluster labels.

``rules``: dominant target(s) + modality from the per-family topics, plus a qualifier from the
dominant ADC payload class or the top c-TF-IDF title keywords, e.g. ``TROP2 · ADC (topoisomerase payloads)``.

``llm``: the representative patents (closest to the centroid) are sent to Claude with a versioned
system prompt (cached with ``cache_control``); responses are cached on disk keyed by
(cluster content hash, model, prompt version) so reruns cost nothing. Any failure (no credentials,
refusal, invalid JSON) falls back to the rules label for that cluster.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from oncopatent.vocab import MODALITY_LABELS, MODALITY_PHRASES, TARGETS

log = logging.getLogger(__name__)

PROMPT_VERSION = "cluster-label-v1"

# Short display names used by practitioners (fallback: the HGNC symbol)
TARGET_DISPLAY = {
    "ERBB2": "HER2", "ERBB3": "HER3", "TACSTD2": "TROP2", "NECTIN4": "Nectin-4", "CLDN18": "CLDN18.2",
    "CD276": "B7-H3", "SLC39A6": "LIV-1", "FOLR1": "FRα", "CEACAM5": "CEACAM5", "MUC16": "MUC16 (CA125)",
    "FOLH1": "PSMA", "MS4A1": "CD20", "TNFRSF17": "BCMA", "CD3E": "CD3", "PDCD1": "PD-1", "CD274": "PD-L1",
    "CTLA4": "CTLA-4", "LAG3": "LAG-3", "HAVCR2": "TIM-3", "CTAG1B": "NY-ESO-1", "MAGEA4": "MAGE-A4",
    "VEGFA": "VEGF-A", "KDR": "VEGFR2", "PARP1": "PARP1", "MSLN": "Mesothelin", "MET": "c-Met",
}
MODALITY_SHORT = {"small_molecule": "small molecule", "mab": "mAb", "adc": "ADC", "bispecific": "bispecific",
                  "car_t": "CAR-T", "cell_therapy": "cell therapy", "vaccine": "vaccine", "rna": "RNA",
                  "radioligand": "radioligand", "other": "other"}
PAYLOAD_CLASS = {
    "DXd": "topoisomerase", "exatecan": "topoisomerase", "SN-38": "topoisomerase",
    "topoisomerase I inhibitor": "topoisomerase", "MMAE": "auristatin", "MMAF": "auristatin",
    "DM1": "maytansinoid", "DM4": "maytansinoid", "PBD": "PBD", "calicheamicin": "calicheamicin",
    "duocarmycin": "duocarmycin", "eribulin": "eribulin",
}
GENERIC_TERMS = {
    "use", "uses", "thereof", "method", "methods", "composition", "compositions", "treatment", "treating",
    "cancer", "novel", "comprising", "useful", "compound", "compounds", "antibody", "antibodies", "anti",
    "targeting", "binding", "inhibitor", "inhibitors", "conjugate", "conjugates", "drug", "pharmaceutical",
    "agents", "agent", "tumor", "tumour", "therapy", "therapeutic", "derivatives", "preparation", "cells", "cell",
    "use thereof", "uses thereof", "methods use", "methods treating", "and uses",
    # generic patent / clinical words that carry no topic information (seen as noisy label keywords)
    "inhibiting", "inhibition", "protein", "proteins", "expression", "cancers", "tumors", "tumours", "patients",
    "subjects", "labeled", "labelled", "improved", "stable", "fragments", "molecules", "associated",
}


def target_display(sym: str) -> str:
    return TARGET_DISPLAY.get(sym, sym)


def _modality_tokens() -> set[str]:
    toks = set()
    for phrases in MODALITY_PHRASES.values():
        for ph in phrases:
            toks.update(t for t in re.split(r"[^a-z0-9]+", ph.lower()) if len(t) > 2)
    return toks | {"radiopharmaceuticals", "conjugates", "engaging", "bispecifics", "antibodys", "car", "positive",
                   "directed", "multiple", "molecules", "engineered", "receptors", "recognizing", "encoding",
                   "substituted", "derivative", "solid", "process"}


def _alias_tokens() -> set[str]:
    toks = set()
    for sym, al in TARGETS.items():
        for a in [sym, *al]:
            toks.update(t for t in re.split(r"[^a-z0-9]+", a.lower()) if t)
    return toks


# ----------------------------------------------------------------------------- c-TF-IDF
def ctfidf_keywords(docs_by_cluster: dict[int, list[str]], top_n: int = 6, exclude: set[str] | None = None) -> dict[int, list[str]]:
    """Class-based TF-IDF (BERTopic style): tf per class x log(1 + avg words per class / term freq overall)."""
    from sklearn.feature_extraction.text import CountVectorizer

    keys = sorted(docs_by_cluster)
    if not keys:
        return {}
    joined = [" ".join(d for d in docs_by_cluster[k] if d) for k in keys]
    vec = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b")
    try:
        X = vec.fit_transform(joined).astype(float)
    except ValueError:  # empty vocabulary
        return {k: [] for k in keys}
    terms = np.asarray(vec.get_feature_names_out())
    tf = X.multiply(1.0 / np.maximum(X.sum(axis=1), 1)).tocsr()
    A = X.sum() / X.shape[0]
    f = np.asarray(X.sum(axis=0)).ravel()
    idf = np.log(1 + A / np.maximum(f, 1))
    W = tf.multiply(idf).tocsr()
    excl = {e.lower() for e in (exclude or set())} | GENERIC_TERMS

    def banned(term: str) -> bool:
        # drop a term if any of its word/hyphen parts is an alias fragment, modality word or generic word
        return term in excl or any(p in excl for p in re.split(r"[\s\-]+", term) if p)

    out = {}
    for i, k in enumerate(keys):
        row = W.getrow(i).toarray().ravel()
        order = np.argsort(-row, kind="stable")
        kws = []
        for j in order:
            if row[j] <= 0:
                break
            t = terms[j]
            if banned(t):
                continue
            if any(t in k2 or k2 in t for k2 in kws):  # skip overlapping n-grams
                continue
            kws.append(t)
            if len(kws) >= top_n:
                break
        out[k] = kws
    return out


# ----------------------------------------------------------------------------- rules labeler
def cluster_profile(sub: pd.DataFrame, n_top: int = 5) -> dict:
    """Shares of targets / modalities / payload classes / assignees among cluster members."""
    n = max(len(sub), 1)
    tcount = Counter(t for ts in sub["targets"] for t in dict.fromkeys(ts or []))
    mcount = Counter(sub["modality"].fillna("other"))
    pcount = Counter(PAYLOAD_CLASS.get(p, p) for p in sub.get("payload", pd.Series(dtype=object)).dropna())
    acount = Counter(sub["assignee_primary"].dropna()) if "assignee_primary" in sub else Counter()
    return {
        "n": len(sub),
        "targets": [(t, c / n) for t, c in tcount.most_common(n_top)],
        "modalities": [(m, c / n) for m, c in mcount.most_common(n_top)],
        "payload_classes": [(p, c / n) for p, c in pcount.most_common(3)],
        "assignees": [a for a, _ in acount.most_common(n_top)],
    }


def rules_label(profile: dict, keywords: list[str] | None = None, min_target_share: float = 0.25,
                second_share: float = 0.3) -> str:
    tg = profile["targets"]
    md = profile["modalities"]
    parts = []
    if tg and tg[0][1] >= min_target_share:
        names = [target_display(tg[0][0])]
        if len(tg) > 1 and tg[1][1] >= second_share:
            names.append(target_display(tg[1][0]))
        parts.append(" / ".join(names))
    mod = None
    if md and md[0][1] >= 0.4:
        mod = md[0][0]
        mname = MODALITY_SHORT.get(mod, mod)
        if len(md) > 1 and md[1][1] >= 0.3:
            mname += " / " + MODALITY_SHORT.get(md[1][0], md[1][0])
        parts.append(mname)
    if parts and parts[-1] == "other" and len(parts) == 1:
        parts = ["Other modalities"]
    head = " · ".join(parts) if parts else "Mixed oncology"
    qual = None
    pc = profile.get("payload_classes") or []
    if mod == "adc" and pc and pc[0][1] >= 0.35:
        qual = f"{pc[0][0]} payloads"
    elif keywords:
        qual = ", ".join(keywords[:2])
    return f"{head} ({qual})" if qual else head


def dedupe_labels(labels: dict[int, str], keywords: dict[int, list[str]]) -> dict[int, str]:
    """Make labels unique: add the next distinctive keyword, else a numeric suffix."""
    out = dict(labels)
    groups: dict[str, list[int]] = {}
    for k, v in out.items():
        groups.setdefault(v, []).append(k)
    for lab, ks in groups.items():
        if len(ks) < 2:
            continue
        for k in ks:
            extra = next((w for w in keywords.get(k, []) if w not in lab), None)
            if extra:
                out[k] = f"{lab} — {extra}"
    seen: Counter = Counter()
    for k in sorted(out):
        seen[out[k]] += 1
        if seen[out[k]] > 1:
            out[k] = f"{out[k]} #{seen[out[k]]}"
    return out


# ----------------------------------------------------------------------------- LLM labeler
SYSTEM_PROMPT = """You name clusters of oncology patent families for a patent-landscape map.

You receive, for one cluster: summary statistics (dominant targets, modalities, ADC payload classes,
assignees, frequent title keywords) and the titles and abstracts of the representative patents
closest to the cluster centre.

Return a short, specific label (at most 60 characters) of the form
"<target(s)> · <modality> (<distinguishing technical detail>)", for example
"TROP2 · ADC (topoisomerase payloads)" or "KRAS G12C · covalent small molecules".
Use the protein names practitioners use (HER2, TROP2, PSMA, BCMA, PD-1). Do not invent targets that
are absent from the input. If the cluster is mixed, say what unifies it.
Also return a one-sentence description (at most 200 characters)."""

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string"}, "description": {"type": "string"}},
    "required": ["label", "description"],
    "additionalProperties": False,
}


def build_llm_prompt(profile: dict, keywords: list[str], reps: pd.DataFrame, max_abstract_chars: int = 600) -> str:
    def fmt(pairs):
        return ", ".join(f"{k} ({v:.0%})" for k, v in pairs) or "n/a"

    lines = [
        f"Cluster size: {profile['n']} families",
        f"Top targets (HGNC): {fmt(profile['targets'])}",
        f"Top modalities: {fmt(profile['modalities'])}",
        f"ADC payload classes: {fmt(profile.get('payload_classes', []))}",
        f"Top assignees: {', '.join(profile.get('assignees', [])[:5]) or 'n/a'}",
        f"Distinctive title keywords: {', '.join(keywords) or 'n/a'}",
        "",
        "Representative patents:",
    ]
    for i, r in enumerate(reps.itertuples(index=False), 1):
        ab = (getattr(r, "abstract", "") or "")[:max_abstract_chars]
        lines.append(f"{i}. {getattr(r, 'title', '') or ''}\n   {ab}")
    return "\n".join(lines)


def _extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class LLMLabeler:
    """Claude-backed cluster labeler with an on-disk cache. ``client`` is injectable for tests."""

    def __init__(self, model: str, cache_dir: Path, client=None, max_tokens: int = 1024, effort: str | None = "low",
                 prompt_version: str = PROMPT_VERSION):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.max_tokens = int(max_tokens)
        self.effort = effort
        self.prompt_version = prompt_version
        self._client = client
        self.disabled_reason: str | None = None
        self.stats = Counter()

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _key(self, prompt: str) -> str:
        h = hashlib.sha256(f"{self.model}\n{self.prompt_version}\n{SYSTEM_PROMPT}\n{prompt}".encode()).hexdigest()[:16]
        return f"{h}__{self.prompt_version}"

    def label(self, prompt: str) -> dict | None:
        """{'label', 'description'} or None (caller falls back to rules)."""
        path = self.cache_dir / f"{self._key(prompt)}.json"
        if path.exists():
            self.stats["cache_hit"] += 1
            return json.loads(path.read_text(encoding="utf-8"))
        if self.disabled_reason:
            self.stats["skipped"] += 1
            return None
        try:
            import anthropic
        except ImportError:  # pragma: no cover
            self.disabled_reason = "anthropic SDK not installed"
            return None
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config={"format": {"type": "json_schema", "schema": LABEL_SCHEMA},
                           **({"effort": self.effort} if self.effort else {})},
        )
        try:
            resp = self.client.messages.create(**kwargs)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            self.disabled_reason = f"{type(e).__name__}: {getattr(e, 'message', e)}"
            log.warning("LLM labeler disabled (%s); falling back to rules", self.disabled_reason)
            return None
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            self.stats["api_error"] += 1
            log.warning("LLM label request failed (%s); rules fallback for this cluster", type(e).__name__)
            return None
        except Exception as e:  # missing credentials raise at client construction / request time
            self.disabled_reason = f"{type(e).__name__}: {e}"
            log.warning("LLM labeler unavailable (%s); falling back to rules", self.disabled_reason)
            return None
        if getattr(resp, "stop_reason", None) == "refusal":
            self.stats["refusal"] += 1
            return None
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), "")
        try:
            data = _extract_json(text)
            out = {"label": str(data["label"]).strip()[:80], "description": str(data.get("description", "")).strip()[:300]}
        except (json.JSONDecodeError, KeyError, TypeError):
            self.stats["invalid"] += 1
            return None
        if not out["label"]:
            self.stats["invalid"] += 1
            return None
        out.update({"model": self.model, "prompt_version": self.prompt_version})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        self.stats["api_call"] += 1
        return out


# ----------------------------------------------------------------------------- driver
def label_clusters(fam_topics: pd.DataFrame, labels: np.ndarray, reps: dict[int, list[str]], method: str = "rules",
                   llm: LLMLabeler | None = None) -> tuple[pd.DataFrame, dict]:
    """fam_topics: family_id, title, abstract, targets, modality, payload, assignee_primary (row order = labels)."""
    df = fam_topics.copy()
    df["cluster_id"] = labels
    clustered = df[df["cluster_id"] >= 0]
    docs = {int(c): g["title"].fillna("").tolist() for c, g in clustered.groupby("cluster_id")}
    kws = ctfidf_keywords(docs, exclude=_alias_tokens() | _modality_tokens())
    by_id = df.set_index("family_id")
    rows, rule_labels, final = [], {}, {}
    source = {}
    for c, g in clustered.groupby("cluster_id"):
        c = int(c)
        prof = cluster_profile(g)
        rule_labels[c] = rules_label(prof, kws.get(c))
        desc, src = None, "rules"
        if method == "llm" and llm is not None:
            rep_df = by_id.loc[[r for r in reps.get(c, []) if r in by_id.index], ["title", "abstract"]]
            res = llm.label(build_llm_prompt(prof, kws.get(c, []), rep_df))
            if res:
                final[c], desc, src = res["label"], res.get("description"), f"llm:{llm.model}"
        source[c] = src
        rows.append({"cluster_id": c, "profile": prof, "keywords": kws.get(c, []), "description": desc})
    merged = {c: final.get(c, rule_labels[c]) for c in rule_labels}
    merged = dedupe_labels(merged, kws)
    out = pd.DataFrame([{
        "cluster_id": r["cluster_id"], "label": merged[r["cluster_id"]], "label_source": source[r["cluster_id"]],
        "rules_label": rule_labels[r["cluster_id"]], "description": r["description"], "keywords": r["keywords"],
        "top_targets": [t for t, _ in r["profile"]["targets"]],
        "top_target_shares": [round(s, 3) for _, s in r["profile"]["targets"]],
        "top_modalities": [m for m, _ in r["profile"]["modalities"][:3]],
        "top_assignees": r["profile"]["assignees"],
    } for r in rows])
    info = {"labeler": method, "n_llm": int(sum(s.startswith("llm") for s in source.values())),
            "n_rules": int(sum(s == "rules" for s in source.values()))}
    if llm is not None:
        info.update({"llm_stats": dict(llm.stats), "llm_disabled_reason": llm.disabled_reason,
                     "llm_model": llm.model, "prompt_version": llm.prompt_version})
    return out, info


__all__ = ["label_clusters", "rules_label", "cluster_profile", "ctfidf_keywords", "LLMLabeler", "MODALITY_LABELS",
           "PROMPT_VERSION", "target_display"]
