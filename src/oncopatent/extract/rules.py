"""Rule-based extractor: title + abstract + independent claims -> ``schemas.PatentExtraction``.

The dictionary matchers in ``oncopatent.textmatch`` find *mentions*; this module decides which
mentions describe the claimed invention. Each mention of a target is scored by

* **position**: claim 1 > first abstract sentence > title > other abstract sentences / claims.
  Repetition inside one segment does not add up (max per segment, summed over segments).
* **role cues** that mark a target role ("binds X", "anti-X", "X inhibitor", "X x CD3").
* **contrast / negation** ("unlike prior X inhibitors", "does not bind X", "rather than X"):
  the mention is dropped while the cue is in scope (up to the next clause boundary).
* **background** ("resistance to existing X-directed therapies", "after progression on X",
  "standard of care such as X"): heavily discounted.
* **hedged combinations** ("combination with X ... is contemplated"): discounted, whereas a
  combination partner recited in a claim ("in combination with an anti-PD-1 antibody") is a
  target in this schema.
* **biomarker qualifiers** ("HER2-low breast cancer", "EGFR-mutant NSCLC"): the gene describes
  the patient population, not the drug's target, unless it is also named in a target role.

A target is kept when its score clears an absolute and a relative threshold. Bispecific
T-cell engagers whose second arm is not named ("redirects T cells") get CD3E, the near-universal
effector arm (configurable). Modality is decided on position-weighted evidence with combination
partner clauses and distractor sentences removed. The extractor also returns a confidence
in [0, 1] used by the hybrid rules -> LLM router.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from oncopatent import textmatch as tm
from oncopatent.schemas import PatentExtraction

RULES_VERSION = "rules-v2"

# ----------------------------------------------------------------------------- segmentation
_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9(\[])")
_CLAUSE_BOUNDARY = re.compile(r"[,;:]|\b(?:but|whereas|while|however|the present|the invention|herein)\b", re.IGNORECASE)

W_TITLE, W_FIRST, W_ABS, W_CLAIM1, W_CLAIM = 1.5, 2.0, 1.0, 2.5, 1.0


@dataclass
class Segment:
    kind: str  # title | abstract | claim
    text: str
    weight: float
    index: int = 0


def _as_list(claims) -> list[str]:
    if claims is None:
        return []
    if isinstance(claims, str):
        return [claims] if claims.strip() else []
    return [str(c) for c in list(claims) if c is not None and str(c).strip()]


def segments(title: str | None, abstract: str | None, independent_claims) -> list[Segment]:
    segs: list[Segment] = []
    if title and title.strip():
        segs.append(Segment("title", title.strip(), W_TITLE))
    if abstract and abstract.strip():
        for i, s in enumerate(_SENT_SPLIT.split(abstract.strip())):
            if s.strip():
                segs.append(Segment("abstract", s.strip(), W_FIRST if i == 0 else W_ABS, i))
    for i, c in enumerate(_as_list(independent_claims)):
        c = re.sub(r"^\s*\d+\s*[.)]\s*", "", c)
        segs.append(Segment("claim", c.strip(), W_CLAIM1 if i == 0 else W_CLAIM, i))
    return segs


# ----------------------------------------------------------------------------- context cues
_CONTRAST = re.compile(
    r"\b(?:unlike|in contrast to|as opposed to|rather than|instead of|other than|compared (?:with|to)|"
    r"relative to|independent(?:ly)? of|irrespective of|regardless of|"
    r"(?:does|do|did|need|needs) not (?:bind|target|inhibit|recogni[sz]e|require|need|depend on)|"
    r"(?:not|non-?)\s?(?:bind\w*|target\w*)|without (?:binding|targeting|inhibiting)|lacks? (?:binding|affinity))\b",
    re.IGNORECASE,
)
_BACKGROUND = re.compile(
    r"\b(?:prior|existing|conventional|previously|currently (?:available|approved)|approved|"
    r"resistan(?:ce|t) to|refractory to|(?:after|following|upon) (?:progression|failure) (?:on|of)|"
    r"pretreated with|pre-treated with|treated previously with|standard[- ]of[- ]care|background|"
    r"known (?!as)\w*|first-generation|second-generation)\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(r"\b(?:contemplated|envisaged|envisioned|may (?:optionally )?be combined|can be combined|"
                    r"optionally (?:in combination|combined))\b", re.IGNORECASE)
_BIOMARKER_AFTER = re.compile(
    r"^(?:-|\s)?(?:low|positive|negative|high|null|expressing|overexpressing|over-expressing|amplified|"
    r"amplification|mutant|mutated|mutation|mutations|altered|alteration|driven|dependent|status|fusion|"
    r"rearranged|\+)(?![A-Za-z])", re.IGNORECASE)
_DISEASE_NEAR = re.compile(r"\b(?:cancers?|tumou?rs?|carcinomas?|neoplasms?|malignanc\w+|leuka?emias?|lymphomas?|"
                           r"myelomas?|melanomas?|sarcomas?|nsclc|patients?|subjects?|disease|population)\b",
                           re.IGNORECASE)
_ROLE_BEFORE = re.compile(
    r"(?:anti-|anti |binds?(?: specifically)?(?: to)?|binding(?: to)?|specific(?:ally)? (?:for|to|binds?)|"
    r"against|targeting|targets|directed (?:against|to)|inhibit(?:s|ing|ion of|ors? of)|antagonists? of|"
    r"agonists? of|recogni[sz]\w*|expression of|degrad\w+(?: of)?|knock-?down of|modulators? of|blocks?|"
    r"blockade of|(?:first|second) (?:antigen-)?binding domain (?:that binds |specific for )?)\s*"
    r"(?:human |the |a |an |mutant |oncogenic )?$", re.IGNORECASE)
_ROLE_AFTER = re.compile(
    r"^(?:-|\s)?(?:inhibitors?|antagonists?|agonists?|antibod\w*|targeting|targeted|directed|specific|binding|"
    r"car\b|car-t|adcs?\b|bispecific|degraders?|engagers?|engaging|ligands?|radioligands?|"
    r"immunoconjugates?|antibody-drug|conjugates?|vaccines?|sirna|antisense|-derived|epitopes?|"
    r"kinase inhibitors?|blockade|\s*x\s|\s*×|/)", re.IGNORECASE)
_REDIRECT = re.compile(r"redirect\w*\s+(?:the\s+)?t[- ]?cells?|t[- ]cell[- ](?:engag|redirect|recruit|bispecific)|"
                       r"\bbites?\b|cd3", re.IGNORECASE)
# combination-partner clauses: kept for targets, removed for modality scoring
_PARTNER_CLAUSE = re.compile(
    r"\b(?:in combination with|in combination therapy with|combined with|co-?administ\w* with|together with|"
    r"with)\s+(?:an?\s+|the\s+)?(?:anti-[^\s,.;]+\s+(?:antibod\w+|agents?|therap\w+)|"
    r"[^\s,.;]+\s+(?:inhibitors?|blockade|antagonists?|antibod\w+)|[a-z]+(?:mab|nib|rasib|parib|ciclib))",
    re.IGNORECASE)

M_CONTRAST, M_BACKGROUND, M_HEDGE, M_BIOMARKER, B_ROLE = 0.0, 0.1, 0.3, 0.15, 1.5
ACCEPT_ABS, ACCEPT_REL, FALLBACK_MIN, WEAK_ONLY_CAP = 1.0, 0.1, 0.3, 0.9


def _cue_in_scope(sentence: str, pos: int, pattern: re.Pattern) -> bool:
    """True if a cue occurs before `pos` in the sentence with no clause boundary in between."""
    before = sentence[:pos]
    last = None
    for m in pattern.finditer(before):
        last = m
    if last is None:
        return False
    gap = before[last.end():]
    return not _CLAUSE_BOUNDARY.search(gap)


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _SENT_SPLIT.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def mention_multiplier(text: str, start: int, end: int) -> tuple[float, list[str]]:
    """Context multiplier for one mention at text[start:end], plus the cues that fired."""
    s0, s1 = next(((a, b) for a, b in _sentence_spans(text) if a <= start < b), (0, len(text)))
    sent, rel = text[s0:s1], start - s0
    cues, mult = [], 1.0
    if _cue_in_scope(sent, rel, _CONTRAST):
        return M_CONTRAST, ["contrast"]
    if _cue_in_scope(sent, rel, _BACKGROUND):
        mult *= M_BACKGROUND
        cues.append("background")
    if _HEDGE.search(sent):
        mult *= M_HEDGE
        cues.append("hedge")
    after = text[end:end + 60]
    bm = _BIOMARKER_AFTER.match(after)
    if bm and _DISEASE_NEAR.search(after[bm.end():bm.end() + 45]):
        mult *= M_BIOMARKER
        cues.append("biomarker")
    elif _ROLE_BEFORE.search(text[max(s0, start - 60):start]) or _ROLE_AFTER.match(after):
        mult *= B_ROLE
        cues.append("role")
    return mult, cues


def _distractor_sentence(sent: str) -> bool:
    """Sentence about prior art / background / hedged combinations: excluded from modality etc."""
    return bool(_CONTRAST.search(sent) or _HEDGE.search(sent) or
                re.search(r"\b(?:unlike|resistance to|prior|existing|conventional|standard[- ]of[- ]care)\b",
                          sent, re.IGNORECASE))


# ----------------------------------------------------------------------------- result object
@dataclass
class RulesResult:
    extraction: PatentExtraction
    confidence: float
    target_scores: dict[str, float] = field(default_factory=dict)
    modality_scores: dict[str, float] = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)


@dataclass
class RulesConfig:
    infer_cd3_partner: bool = True
    use_known_drugs: bool = True
    accept_abs: float = ACCEPT_ABS
    accept_rel: float = ACCEPT_REL

    @classmethod
    def from_config(cls, cfg) -> RulesConfig:
        r = (cfg.get("extract.rules") or {}) if cfg is not None else {}
        return cls(infer_cd3_partner=bool(r.get("infer_cd3_partner", True)),
                   use_known_drugs=bool(r.get("use_known_drugs", True)),
                   accept_abs=float(r.get("accept_abs", ACCEPT_ABS)),
                   accept_rel=float(r.get("accept_rel", ACCEPT_REL)))


# ----------------------------------------------------------------------------- extractor
def score_targets(segs: list[Segment], use_known_drugs: bool = True) -> tuple[dict[str, float], dict[str, list]]:
    per_seg: dict[str, dict[int, float]] = {}
    cues: dict[str, list] = {}
    max_mult: dict[str, float] = {}
    for si, seg in enumerate(segs):
        for sym, surf, pos in tm.target_mentions(seg.text):
            mult, fired = mention_multiplier(seg.text, pos, pos + len(surf))
            max_mult[sym] = max(max_mult.get(sym, 0.0), mult)
            s = seg.weight * mult
            d = per_seg.setdefault(sym, {})
            d[si] = max(d.get(si, 0.0), s)
            cues.setdefault(sym, []).append((seg.kind, seg.index, surf, round(s, 2), fired))
        if use_known_drugs:
            for drug in tm.find_known_drugs(seg.text):
                mult, fired = mention_multiplier(seg.text, drug["position"], drug["position"] + len(drug["name"]))
                for sym in drug["targets"]:
                    max_mult[sym] = max(max_mult.get(sym, 0.0), mult * B_ROLE)
                    s = seg.weight * mult * B_ROLE
                    d = per_seg.setdefault(sym, {})
                    d[si] = max(d.get(si, 0.0), s)
                    cues.setdefault(sym, []).append((seg.kind, seg.index, drug["name"], round(s, 2), fired + ["inn"]))
    scores = {sym: sum(v.values()) for sym, v in per_seg.items()}
    # a gene seen only in discounted contexts (biomarker / background / hedge) never clears the
    # absolute threshold by repetition; it can still be the fallback when nothing else is named
    for sym in scores:
        if max_mult.get(sym, 0.0) < 1.0:
            scores[sym] = min(scores[sym], WEAK_ONLY_CAP)
    return scores, cues


def _select_targets(scores: dict[str, float], order: list[str], accept_abs: float, accept_rel: float) -> list[str]:
    if not scores:
        return []
    top = max(scores.values())
    keep = [s for s in order if scores.get(s, 0) >= accept_abs and scores[s] >= accept_rel * top]
    if not keep and top >= FALLBACK_MIN:
        keep = [max(scores, key=scores.get)]
    return keep


def _modality_evidence(segs: list[Segment]) -> dict[str, float]:
    agg: dict[str, float] = {}
    for seg in segs:
        for sent in _SENT_SPLIT.split(seg.text) if seg.kind != "claim" else [seg.text]:
            if _distractor_sentence(sent):
                continue
            clean = _PARTNER_CLAUSE.sub(" ", sent)
            for mod, sc in tm.modality_scores(clean).items():
                agg[mod] = agg.get(mod, 0.0) + seg.weight * min(sc, 3.0)
    return agg


def _clean_text(segs: list[Segment], kinds: tuple[str, ...] = ("title", "abstract", "claim")) -> str:
    parts = []
    for seg in segs:
        if seg.kind not in kinds:
            continue
        sents = _SENT_SPLIT.split(seg.text) if seg.kind != "claim" else [seg.text]
        parts.extend(s for s in sents if not _distractor_sentence(s))
    return " \n".join(parts)


def extract(title: str | None, abstract: str | None, independent_claims, rcfg: RulesConfig | None = None) -> RulesResult:
    rcfg = rcfg or RulesConfig()
    segs = segments(title, abstract, independent_claims)
    claims = _as_list(independent_claims)

    # ---- modality
    mscores = _modality_evidence(segs)
    modality = tm.decide_modality(mscores) or "other"
    ranked = sorted(mscores.values(), reverse=True)
    mod_margin = 1.0 if len(ranked) < 2 else (ranked[0] - ranked[1]) / max(ranked[0], 1e-9)
    mod_conf = 0.0 if not mscores else min(1.0, 0.35 + 0.65 * mod_margin + (0.15 if ranked[0] >= 4 else 0.0))

    # ---- targets
    tscores, tcues = score_targets(segs, rcfg.use_known_drugs)
    order: list[str] = []  # order of first mention: claims, then abstract, then title
    for kind in ("claim", "abstract", "title"):
        for seg in segs:
            if seg.kind == kind:
                for sym, _, _ in tm.target_mentions(seg.text):
                    if sym not in order:
                        order.append(sym)
    order += [s for s in tscores if s not in order]
    targets = _select_targets(tscores, order, rcfg.accept_abs, rcfg.accept_rel)
    inferred = []
    full = " ".join(s.text for s in segs)
    if (rcfg.infer_cd3_partner and modality == "bispecific" and "CD3E" not in targets and len(targets) == 1
            and _REDIRECT.search(_clean_text(segs))):
        targets.append("CD3E")
        inferred.append("CD3E")
    borderline = [s for s, v in tscores.items() if s not in targets and FALLBACK_MIN <= v < rcfg.accept_abs]
    if not targets:
        tgt_conf = 0.15
    else:
        top = max(tscores.get(t, 0) for t in targets)
        tgt_conf = min(1.0, 0.4 + 0.15 * top) - 0.2 * len(borderline) - (0.45 if inferred else 0.0)
    tgt_conf = max(0.0, tgt_conf)

    # ---- ADC parts, indications, codes, claim type (distractor sentences removed)
    clean = _clean_text(segs)
    payload = linker = None
    if modality == "adc":
        claim_txt = " ".join(claims)
        payload = tm.find_payload(claim_txt) or tm.find_payload(clean)
        linker = tm.find_linker(claim_txt) or tm.find_linker(clean)
        inn_p, inn_l = tm.adc_inn_parts(clean)
        payload = payload or inn_p
        linker = linker or inn_l
    indications = tm.find_indications(clean) or tm.find_indications(full)
    codes = tm.find_drug_codes(clean)
    ct, ct_ev = tm.claim_type_detail(claims, title)
    ct_conf = {"claim": 1.0, "claim_prefix": 0.8, "title": 0.6, "default": 0.3}[ct_ev]

    ext = PatentExtraction(targets=targets, modality=modality, payload=payload, linker=linker,
                           indications=indications, claim_type=ct, drug_codes=codes)
    conf = round(0.4 * mod_conf + 0.4 * tgt_conf + 0.2 * ct_conf, 3)
    return RulesResult(
        extraction=ext, confidence=conf, target_scores={k: round(v, 3) for k, v in tscores.items()},
        modality_scores={k: round(v, 3) for k, v in mscores.items()},
        evidence={"target_cues": tcues, "inferred_targets": inferred, "borderline_targets": borderline,
                  "claim_type_evidence": ct_ev, "modality_conf": round(mod_conf, 3), "target_conf": round(tgt_conf, 3)},
    )


def extract_naive(title: str | None, abstract: str | None, independent_claims) -> PatentExtraction:
    """Context-free baseline: every matcher on the concatenated text (the pre-M2 approach)."""
    claims = _as_list(independent_claims)
    txt = " ".join([title or "", abstract or "", *claims])
    mod, _ = tm.find_modality(txt)
    return PatentExtraction(targets=tm.find_targets(txt), modality=mod or "other", payload=tm.find_payload(txt),
                            linker=tm.find_linker(txt), indications=tm.find_indications(txt),
                            claim_type=tm.claim_type(claims, title), drug_codes=tm.find_drug_codes(txt))
