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


# ----------------------------------------------------------------------------- claims (streamed for real data)
def _claim_stats(text: str) -> dict:
    allc, ind = split_claims(text), independent_claims(text)
    words = [len(c.split()) for c in ind] or [np.nan]
    return {"n_claims": float(len(allc)), "n_independent_claims": float(len(ind)),
            "first_indep_claim_words": float(words[0]), "shortest_indep_claim_words": float(np.nanmin(words))}


def _nonblank(s: pd.Series) -> pd.Series:
    return s.map(lambda c: isinstance(c, str) and bool(c.strip()))


def read_publications_light(path, columns: list[str]) -> pd.DataFrame:
    """Publications without the (multi-GB) claims text, plus a ``has_claims`` flag.

    The claims column is read one row group at a time, so peak memory stays at one row group of text."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = [c for c in columns if c != "claims"]
    df = pf.read(columns=cols).to_pandas()
    if "claims" not in pf.schema_arrow.names:
        df["has_claims"] = False
        return df
    flags = []
    for i in range(pf.num_row_groups):
        c = pf.read_row_group(i, columns=["claims"]).column("claims")
        ok = pc.greater(pc.utf8_length(pc.utf8_trim_whitespace(c)), 0)
        flags.append(pc.fill_null(ok, False).to_numpy(zero_copy_only=False))
    df["has_claims"] = np.concatenate(flags) if flags else np.zeros(0, bool)
    return df


def streamed_claim_stats(path, wanted) -> pd.DataFrame:
    """Claim statistics for the publications in ``wanted`` only, one row group of claims text at a time.
    Returns a frame indexed by publication_number."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    want = pa.array(sorted({str(w) for w in wanted}), type=pa.string())
    pf = pq.ParquetFile(path)
    rows, idx = [], []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["publication_number", "claims"])
        t = t.filter(pc.is_in(t.column("publication_number").cast(pa.string()), value_set=want))
        for pn, txt in zip(t.column("publication_number").to_pylist(), t.column("claims").to_pylist()):
            idx.append(pn)
            rows.append(_claim_stats(txt))
        log.debug("claim stats: row group %d/%d, %d publications so far", i + 1, pf.num_row_groups, len(idx))
    out = pd.DataFrame(rows, index=pd.Index(idx, name="publication_number"))
    return out[~out.index.duplicated()]


# ----------------------------------------------------------------------------- publication-level (as of t*)
def _publication_features(fam: pd.DataFrame, pubs: pd.DataFrame, claims_path=None) -> pd.DataFrame:
    """``pubs`` either carries the ``claims`` text (in-memory/tests) or a ``has_claims`` flag plus
    ``publication_number``; then claim statistics are streamed from ``claims_path``."""
    cols = ["family_id", "publication_date", "country_code", "assignees", "cited_publications"]
    cols += [c for c in ("publication_number", "claims", "has_claims") if c in pubs.columns]
    p = pubs[cols].merge(fam[["family_id", "t_star"]], on="family_id", how="inner")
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
    if "claims" in p.columns:
        first_claims = p[_nonblank(p["claims"]).to_numpy(bool)].groupby("family_id").first()["claims"]
        cs = pd.DataFrame([_claim_stats(t) for t in first_claims], index=first_claims.index)
    else:
        if claims_path is None or "publication_number" not in p.columns:
            raise ValueError("publications without claims text need publication_number + claims_path")
        first_pub = p[p["has_claims"].to_numpy(bool)].groupby("family_id", sort=False)["publication_number"].first()
        stats = streamed_claim_stats(claims_path, first_pub.to_numpy())
        cs = stats.reindex(first_pub.astype(str).to_numpy())
        cs.index = first_pub.index
    if cs.empty:
        cs = pd.DataFrame(columns=["n_claims", "n_independent_claims", "first_indep_claim_words",
                                   "shortest_indep_claim_words"], dtype=float)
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
                        chunk: int = 512) -> pd.DataFrame:
    """Similarity to visible prior families. Rows are processed in priority order, so each chunk is only
    compared with the prefix of strictly earlier families (about half the work of a full n x n pass, and
    peak memory ~ chunk x n float32)."""
    pos = pd.Series(np.arange(len(ids)), index=ids.values)
    f = fam[fam["family_id"].isin(pos.index)]
    order = np.argsort(f["_prio"].to_numpy(), kind="stable")
    f = f.iloc[order]
    V = np.ascontiguousarray(vec[pos.loc[f["family_id"]].to_numpy()], dtype=np.float32)
    prio, fpub, ts = f["_prio"].to_numpy(), f["_fpub"].to_numpy(), f["_tstar"].to_numpy()
    n = len(f)
    mx, mean, top = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        J = int(np.searchsorted(prio, prio[b - 1], side="left"))  # j < J  <=>  prio[j] < max prio of the chunk
        if J == 0:
            continue
        S = V[a:b] @ V[:J].T
        m = (prio[None, :J] < prio[a:b, None]) & (fpub[None, :J] <= ts[a:b, None])
        cnt = m.sum(1)
        has = cnt > 0
        S[~m] = -np.inf
        mx[a:b] = np.where(has, S.max(1), np.nan)
        mean[a:b] = np.where(has, np.where(m, S, 0).sum(1, dtype=np.float64) / np.maximum(cnt, 1), np.nan)
        k = min(topk, J)
        part = -np.partition(-S, k - 1, axis=1)[:, :k] if k < J else S
        part = np.where(np.isfinite(part), part, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # rows with no visible prior family
            top[a:b] = np.where(has, np.nanmean(part, axis=1), np.nan)
    return pd.DataFrame({"emb_max_sim_prior": mx, "emb_mean_sim_prior": mean, f"emb_top{topk}_sim_prior": top},
                        index=f.index).reindex(fam.index)


# ----------------------------------------------------------------------------- main entry
def compute_features(families: pd.DataFrame, publications: pd.DataFrame, citations: pd.DataFrame,
                     extractions: pd.DataFrame, links: pd.DataFrame, horizon_months: int,
                     min_link_confidence: float = 0.5,
                     embeddings: tuple[pd.Series, np.ndarray] | None = None, claims_path=None) -> pd.DataFrame:
    """Feature table (one row per family). See module docstring for the as-of rules.

    ``publications`` may omit the claims text if it carries ``has_claims`` and ``publication_number``
    (see ``read_publications_light``); claim statistics are then streamed from ``claims_path``."""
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

    pf = _publication_features(fam, pubs, claims_path)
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

