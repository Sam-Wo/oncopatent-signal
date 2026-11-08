"""Development-model features, computed strictly as of t* = priority_date + feature_horizon_months.

Every feature is a function of information that was public at the family's own t*:

* publications with ``publication_date <= t*`` (family size, jurisdictions, claims, assignees,
  backward citations) - never ``families.n_jurisdictions`` etc., which are "as of today";
* citation edges with ``citation_date <= t*`` (early forward citations);
* *other* families that are (a) strictly earlier by priority date and (b) already published by t*
  ("visible prior families": target novelty, assignee portfolio, embedding novelty);
* linked trials / filings of those prior families dated ``<= t*`` (assignee track record).

The family's *own* links are never used: they are the outcome being predicted.
Extraction fields (targets, modality, claim type) describe the invention as filed and are treated
as static; see docs/leakage_audit.md for the residual-risk discussion.
"""

from __future__ import annotations

import json
import logging
import re
import warnings

import numpy as np
import pandas as pd

from oncopatent.ingest.families import independent_claims, split_claims
from oncopatent.vocab import CLAIM_TYPES, MODALITIES

log = logging.getLogger(__name__)

DAY = np.int64(86_400_000_000_000)  # ns per day
ID_COLUMNS = ["family_id", "priority_year"]
ACADEMIC_RE = re.compile(
    r"(UNIVERSIT|INSTITUT|COLLEGE|HOSPITAL|MEDICAL CENT|CANCER CENT|FOUNDATION|SCHOOL OF|"
    r"RESEARCH COUNCIL|\bCNRS\b|\bINSERM\b|NATIONAL CANCER|\bNIH\b|ACADEMY|REGENTS|TRUSTEES)", re.I)
_SUFFIXES = {"INC", "LTD", "LLC", "PLC", "CORP", "CORPORATION", "CO", "AG", "SA", "GMBH", "KK", "BV", "NV",
             "LIMITED", "COMPANY", "SE", "SAS", "SPA", "AB", "AS", "LP", "THE"}


def assignee_key(name: str | None) -> str | None:
    """Coarse name normalisation (case, punctuation, legal suffixes, plural 'therapeutic(s)')."""
    if not isinstance(name, str) or not name.strip():
        return None
    toks = re.sub(r"[^A-Z0-9 ]+", " ", name.upper()).split()
    toks = ["THERAPEUTICS" if t == "THERAPEUTIC" else t for t in toks]
    while toks and toks[-1] in _SUFFIXES:
        toks.pop()
    while toks and toks[0] == "THE":
        toks.pop(0)
    return " ".join(toks) or None


def t_star(priority: pd.Series, horizon_months: int) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(priority))
    return pd.Series(idx + pd.DateOffset(months=int(horizon_months)), index=priority.index)


def _days(s) -> np.ndarray:
    """datetime -> int days since epoch (NaT -> very large, i.e. 'never')."""
    v = pd.to_datetime(pd.Series(s)).to_numpy(dtype="datetime64[ns]").astype("int64")
    out = v // DAY
    out[pd.isna(pd.Series(s)).to_numpy()] = np.iinfo(np.int64).max // 4
    return out


# ----------------------------------------------------------------------------- visible-prior aggregates
def _prior_aggregates(prio: np.ndarray, fpub: np.ndarray, tstar: np.ndarray, sig: dict[str, np.ndarray] | None = None,
                      recent_days: int = 3 * 365, chunk: int = 2048) -> dict[str, np.ndarray]:
    """For each row i of a group: aggregates over j with prio[j] < prio[i] and fpub[j] <= tstar[i].

    Returns count, min prior priority, count within ``recent_days`` before prio[i], and for every
    entry of ``sig`` (per-j event dates) the number of visible prior j whose event is <= tstar[i]."""
    n = len(prio)
    out = {"count": np.zeros(n), "min_prio": np.full(n, np.nan), "recent": np.zeros(n)}
    for k in (sig or {}):
        out[k] = np.zeros(n)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        m = (prio[None, :] < prio[a:b, None]) & (fpub[None, :] <= tstar[a:b, None])
        out["count"][a:b] = m.sum(1)
        out["recent"][a:b] = (m & (prio[None, :] >= prio[a:b, None] - recent_days)).sum(1)
        big = np.where(m, prio[None, :], np.iinfo(np.int64).max)
        mn = big.min(1)
        out["min_prio"][a:b] = np.where(mn == np.iinfo(np.int64).max, np.nan, mn)
        for k, d in (sig or {}).items():
            out[k][a:b] = (m & (d[None, :] <= tstar[a:b, None])).sum(1)
    return out


def _group_prior(df: pd.DataFrame, key: str, sig_cols: list[str] | None = None) -> pd.DataFrame:
    """Apply _prior_aggregates within groups of ``key`` (rows with null key get NaN)."""
    res = []
    for _, g in df[df[key].notna()].groupby(key, sort=False):
        sig = {c: g[c].to_numpy() for c in (sig_cols or [])}
        agg = _prior_aggregates(g["_prio"].to_numpy(), g["_fpub"].to_numpy(), g["_tstar"].to_numpy(), sig)
        res.append(pd.DataFrame(agg, index=g.index))
    if not res:
        return pd.DataFrame(index=df.index)
    return pd.concat(res).reindex(df.index)


# ----------------------------------------------------------------------------- publication-level (as of t*)
def _publication_features(fam: pd.DataFrame, pubs: pd.DataFrame) -> pd.DataFrame:
    p = pubs[["family_id", "publication_date", "country_code", "claims", "assignees", "cited_publications"]].merge(
        fam[["family_id", "t_star"]], on="family_id", how="inner")
    p = p[p["publication_date"] <= p["t_star"]].sort_values(["family_id", "publication_date"])
    g = p.groupby("family_id", sort=False)
    out = pd.DataFrame({
        "family_size_t": g.size(),
        "n_jurisdictions_t": g["country_code"].nunique(),
        "has_ep_t": g["country_code"].agg(lambda s: float((s == "EP").any())),
        "has_wo_t": g["country_code"].agg(lambda s: float((s == "WO").any())),
        "n_backward_citations_t": g["cited_publications"].agg(lambda s: len({c for lst in s for c in (lst if lst is not None else [])})),
    })
    # claims: earliest publication (by date) published by t* that carries English claims
    first_claims = p[p["claims"].map(lambda c: isinstance(c, str) and bool(c.strip()))].groupby("family_id").first()["claims"]

    def claim_stats(text: str) -> dict:
        allc, ind = split_claims(text), independent_claims(text)
        words = [len(c.split()) for c in ind] or [np.nan]
        return {"n_claims": float(len(allc)), "n_independent_claims": float(len(ind)),
                "first_indep_claim_words": float(words[0]), "shortest_indep_claim_words": float(np.nanmin(words))}

    cs = pd.DataFrame([claim_stats(t) for t in first_claims], index=first_claims.index)
    # assignees as of t*
    ass = g["assignees"].agg(lambda s: list(dict.fromkeys(a for lst in s for a in (lst if lst is not None else []))))
    first_ass = g["assignees"].agg(lambda s: next((lst[0] for lst in s if lst is not None and len(lst)), None))
    keys = ass.map(lambda lst: sorted({k for k in (assignee_key(a) for a in lst) if k}))
    out["n_assignees_t"] = keys.map(len).astype(float)
    out["has_co_assignee"] = (out["n_assignees_t"] > 1).astype(float)
    out["is_academic"] = ass.map(lambda lst: float(any(ACADEMIC_RE.search(a or "") for a in lst)))
    out["_assignee_key"] = first_ass.map(assignee_key)
    return out.join(cs, how="left")


def _citation_features(fam: pd.DataFrame, cites: pd.DataFrame) -> pd.DataFrame:
    ts = fam.set_index("family_id")["t_star"]
    c = cites[["citing_family_id", "cited_family_id", "citation_date"]]
    fwd = c.assign(t=c["cited_family_id"].map(ts))
    fwd = fwd[fwd["t"].notna() & (fwd["citation_date"] <= fwd["t"])].groupby("cited_family_id").size()
    back = c.assign(t=c["citing_family_id"].map(ts))
    back = back[back["t"].notna() & (back["citation_date"] <= back["t"])].groupby("citing_family_id").size()
    return pd.DataFrame({"fwd_citations_t": fwd, "backward_inset_citations_t": back}).reindex(ts.index).fillna(0.0)


# ----------------------------------------------------------------------------- embeddings
def choose_embedding_tag(cfg, paths) -> tuple[str | None, int | None, str]:
    """Leakage-safe embedding tag for the dev model.

    Preference: ``finetuned_pre{Y}`` with Y <= devmodel.test_from_year (largest Y), else ``base``.
    The plain ``finetuned`` tag (trained on *all* citations, incl. ones made after t*) is never used.
    Returns (tag, citation_cutoff_year, reason)."""
    want = cfg.get("devmodel.embedding_tag", "auto") or "auto"
    test_from = int(cfg["devmodel"]["test_from_year"])
    root = paths.artifacts / "embeddings"

    def ok(tag: str) -> bool:
        return paths.embedding_vectors(tag).exists() and paths.embedding_ids(tag).exists()

    if want not in ("auto", "finetuned"):
        if ok(want):
            y = _cutoff_of(paths, want)
            return want, y, f"configured devmodel.embedding_tag={want}"
        log.warning("devmodel.embedding_tag=%s not found; falling back to auto selection", want)
    if want == "finetuned":
        log.warning("refusing devmodel.embedding_tag=finetuned (trained on future citations); using auto selection")
    cands = []
    if root.exists():
        for d in root.glob("finetuned_pre*"):
            y = _cutoff_of(paths, d.name)
            if y is not None and y <= test_from and ok(d.name):
                cands.append((y, d.name))
    if cands:
        y, tag = max(cands)
        return tag, y, f"leakage-safe fine-tuned tag (citations before {y} <= test_from_year {test_from})"
    if ok("base"):
        return "base", None, "base (not fine-tuned) encoder: leakage-safe by construction"
    return None, None, "no leakage-safe embeddings found (need finetuned_pre{Y<=test_from_year} or base)"


def _cutoff_of(paths, tag: str) -> int | None:
    meta = paths.embedding_dir(tag) / "meta.json"
    if meta.exists():
        try:
            y = json.loads(meta.read_text(encoding="utf-8")).get("citation_cutoff")
            if y is not None:
                return int(str(y)[:4])
        except (ValueError, OSError):
            pass
    m = re.match(r"finetuned_pre(\d{4})", tag)
    return int(m.group(1)) if m else None


def load_embeddings(paths, tag: str) -> tuple[pd.Series, np.ndarray]:
    ids = pd.read_parquet(paths.embedding_ids(tag))["family_id"].astype(str)
    vec = np.load(paths.embedding_vectors(tag)).astype(np.float32)
    nrm = np.linalg.norm(vec, axis=1, keepdims=True)
    vec = vec / np.where(nrm == 0, 1, nrm)
    return ids, vec


def _embedding_features(fam: pd.DataFrame, ids: pd.Series, vec: np.ndarray, topk: int = 10,
                        chunk: int = 1024) -> pd.DataFrame:
    pos = pd.Series(np.arange(len(ids)), index=ids.values)
    f = fam[fam["family_id"].isin(pos.index)]
    idx = pos.loc[f["family_id"]].to_numpy()
    V = vec[idx]
    prio, fpub, ts = f["_prio"].to_numpy(), f["_fpub"].to_numpy(), f["_tstar"].to_numpy()
    n = len(f)
    mx, mean, top = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        S = V[a:b] @ V.T
        m = (prio[None, :] < prio[a:b, None]) & (fpub[None, :] <= ts[a:b, None])
        cnt = m.sum(1)
        Sm = np.where(m, S, -np.inf)
        mx[a:b] = np.where(cnt > 0, Sm.max(1), np.nan)
        mean[a:b] = np.where(cnt > 0, np.where(m, S, 0).sum(1) / np.maximum(cnt, 1), np.nan)
        k = min(topk, S.shape[1])
        part = -np.partition(-Sm, k - 1, axis=1)[:, :k]
        part = np.where(np.isfinite(part), part, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows with no visible prior family
            top[a:b] = np.where(cnt > 0, np.nanmean(part, axis=1), np.nan)
    return pd.DataFrame({"emb_max_sim_prior": mx, "emb_mean_sim_prior": mean, f"emb_top{topk}_sim_prior": top},
                        index=f.index).reindex(fam.index)


# ----------------------------------------------------------------------------- main entry
def compute_features(families: pd.DataFrame, publications: pd.DataFrame, citations: pd.DataFrame,
                     extractions: pd.DataFrame, links: pd.DataFrame, horizon_months: int,
                     min_link_confidence: float = 0.5,
                     embeddings: tuple[pd.Series, np.ndarray] | None = None) -> pd.DataFrame:
    """Feature table (one row per family). See module docstring for the as-of rules."""
    fam = families[["family_id", "priority_date"]].copy()
    fam["priority_date"] = pd.to_datetime(fam["priority_date"])
    fam["priority_year"] = fam["priority_date"].dt.year.astype("int64")
    fam["t_star"] = t_star(fam["priority_date"], horizon_months)
    pubs = publications[publications["family_id"].isin(fam["family_id"])]
    first_pub = pubs.groupby("family_id")["publication_date"].min()
    fam["_prio"] = _days(fam["priority_date"])
    fam["_tstar"] = _days(fam["t_star"])
    fam["_fpub"] = _days(fam["family_id"].map(first_pub))
    fam = fam.reset_index(drop=True)

    pf = _publication_features(fam, pubs)
    fam = fam.join(pf, on="family_id")
    fam = fam.join(_citation_features(fam, citations), on="family_id")
    for c in ("family_size_t", "n_jurisdictions_t", "has_ep_t", "has_wo_t", "n_backward_citations_t"):
        fam[c] = fam[c].fillna(0.0)

    # ---- extraction-derived (static facts about the invention as filed)
    ex = extractions.drop_duplicates("family_id").set_index("family_id")
    tg = fam["family_id"].map(ex["targets"]).map(lambda v: list(v) if v is not None and not isinstance(v, float) else [])
    fam["n_targets"] = tg.map(len).astype(float)
    fam["_target"] = tg.map(lambda v: v[0] if v else None)
    mod = fam["family_id"].map(ex["modality"])
    ct = fam["family_id"].map(ex["claim_type"])
    for m in MODALITIES:
        fam[f"modality_{m}"] = (mod == m).astype(float)
    for c in CLAIM_TYPES:
        fam[f"claim_type_{c}"] = (ct == c).astype(float)
    fam["_target_mod"] = np.where(fam["_target"].notna(), fam["_target"].astype(str) + "|" + mod.astype(str), None)

    # ---- target novelty / crowding (visible prior families with the same primary target)
    tp = _group_prior(fam, "_target")
    fam["target_prior_families"] = tp["count"]
    fam["target_prior_families_3y"] = tp["recent"]
    fam["target_years_since_first"] = np.where(tp["count"] > 0, (fam["_prio"] - tp["min_prio"]) / 365.25, 0.0)
    fam.loc[fam["_target"].isna(), "target_years_since_first"] = np.nan
    fam["target_modality_prior_families"] = _group_prior(fam, "_target_mod")["count"]

    # ---- assignee size + track record (prior families' linked signals dated <= t*)
    lk = links[links["confidence"].astype(float) >= float(min_link_confidence)].merge(
        fam[["family_id", "priority_date"]], on="family_id")
    lk = lk[pd.to_datetime(lk["record_date"]) >= lk["priority_date"]]
    trial = lk[(lk["source"] == "ctgov") & lk["is_interventional"].astype(bool)].groupby("family_id")["record_date"].min()
    signal = lk.groupby("family_id")["record_date"].min()
    big = np.iinfo(np.int64).max // 4
    fam["_trial"] = np.where(fam["family_id"].isin(trial.index), _days(fam["family_id"].map(trial)), big)
    fam["_signal"] = np.where(fam["family_id"].isin(signal.index), _days(fam["family_id"].map(signal)), big)
    ap = _group_prior(fam, "_assignee_key", ["_trial", "_signal"])
    fam["assignee_prior_families"] = ap["count"].fillna(0.0)
    fam["assignee_prior_families_3y"] = ap["recent"].fillna(0.0)
    fam["assignee_prior_trial_families"] = ap["_trial"].fillna(0.0)
    fam["assignee_prior_signal_families"] = ap["_signal"].fillna(0.0)
    fam["assignee_trial_rate"] = np.where(fam["assignee_prior_families"] > 0,
                                          fam["assignee_prior_trial_families"] / fam["assignee_prior_families"].clip(lower=1),
                                          np.nan)
    fam["assignee_prior_families_log"] = np.log1p(fam["assignee_prior_families"])

    # ---- embedding novelty
    if embeddings is not None:
        fam = fam.join(_embedding_features(fam, *embeddings))

    keep = [c for c in fam.columns if not c.startswith("_") and c not in ("priority_date", "t_star")]
    out = fam[keep].copy()
    for c in out.columns:
        if c not in ID_COLUMNS:
            out[c] = out[c].astype(float)
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLUMNS]


def leaky_features(families: pd.DataFrame, citations: pd.DataFrame) -> pd.DataFrame:
    """DELIBERATELY LEAKY features for the leakage demonstration only (never used by the real model):
    today's jurisdiction count and all-time forward citations."""
    fwd = citations.groupby("cited_family_id").size()
    return pd.DataFrame({
        "family_id": families["family_id"].values,
        "leak_n_jurisdictions_today": families["n_jurisdictions"].astype(float).values,
        "leak_fwd_citations_total": families["family_id"].map(fwd).fillna(0).astype(float).values,
    })


def rep_publication_after_tstar(families: pd.DataFrame, publications: pd.DataFrame, horizon_months: int) -> float:
    """Share of families whose representative publication (source of the extraction text) postdates t*."""
    d = families[["family_id", "priority_date", "rep_publication_number"]].merge(
        publications[["publication_number", "publication_date"]], left_on="rep_publication_number",
        right_on="publication_number", how="left")
    ts = t_star(d["priority_date"], horizon_months)
    return float((d["publication_date"] > ts).mean()) if len(d) else float("nan")

