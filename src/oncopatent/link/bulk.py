"""Corpus-scale record retrieval (real data): one bulk download instead of per-family live queries.

The live retrieval in ``link.live`` issues several CT.gov / EDGAR queries per family, each restricted
to that family's own time window, so the query count grows with the corpus (millions of requests for
~390k families). Here records are fetched once and the blocked engine (``engine.generate_candidates``)
does the matching locally, exactly as on the synthetic data:

* CT.gov: every study matching the oncology condition query with a start date in
  ``[first_year, last_year]``, one start-year slice at a time (~5 pages of 1000 per year, cached per page,
  so an interrupted download resumes). Only the modules the normaliser reads are requested.
* EDGAR (lean): one query per distinct development code in the corpus, and one per
  (filer CIK, target / modality phrase) for assignees whose affiliates have CIKs in the alias table;
  both over the whole date range in ``sec_period_years`` slices. The live path's per-family
  ``"<assignee name>" "<target>"`` fallback is dropped (it scales with families, not with codes).

The time gate (``max_trial_lag_years``) is applied by the engine on the record date, so nothing here
depends on a family's priority date.
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from oncopatent.link import engine
from oncopatent.link.engine import distinctive_names
from oncopatent.link.entities import EntityResolver
from oncopatent.link.live import MODALITY_TERMS, ONCOLOGY_COND, target_phrases
from oncopatent.link.sources import CTGovSource, EdgarFTSSource, sec_frame, trials_frame

log = logging.getLogger(__name__)

BULK_FIELDS = ",".join("protocolSection." + m for m in (
    "identificationModule", "statusModule", "sponsorCollaboratorsModule", "conditionsModule", "designModule",
    "armsInterventionsModule", "descriptionModule.briefSummary"))


def iter_bulk_studies(ctgov: CTGovSource, first_year: int, last_year: int, cond: str = ONCOLOGY_COND,
                      page_size: int = 1000, max_pages_per_year: int = 100):
    """Raw CT.gov study dicts, one start year at a time: yields (year, studies)."""
    for y in range(int(first_year), int(last_year) + 1):
        studies = ctgov.search(cond=cond, start_range=(f"{y}-01-01", f"{y}-12-31"), max_pages=max_pages_per_year,
                               fields=BULK_FIELDS, page_size=page_size)
        if len(studies) >= page_size * max_pages_per_year:
            log.warning("CT.gov %d: hit the page cap (%d studies); raise max_pages_per_year", y, len(studies))
        yield y, studies


def bulk_years(fams_priority: pd.Series, bulk_cfg: dict, as_of) -> tuple[int, int]:
    first = int(bulk_cfg.get("first_year") or pd.to_datetime(fams_priority).dt.year.min())
    last = int(bulk_cfg.get("last_year") or pd.Timestamp(str(as_of)).year)
    return first, last


def fetch_trials_bulk(ctgov: CTGovSource, first_year: int, last_year: int, cond: str = ONCOLOGY_COND,
                      page_size: int = 1000, max_pages_per_year: int = 100) -> pd.DataFrame:
    frames = []
    for y, studies in iter_bulk_studies(ctgov, first_year, last_year, cond, page_size, max_pages_per_year):
        frames.append(trials_frame(studies))
        log.info("CT.gov bulk %d: %d studies (requests %d, cache hits %d)", y, len(studies), ctgov.http.n_requests,
                 ctgov.http.n_cache_hits)
    trials = pd.concat(frames, ignore_index=True).drop_duplicates("nct_id").reset_index(drop=True)
    return trials


def _periods(start: str, end: str, years: int) -> list[tuple[str, str]]:
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while a <= b:
        e = min(b, a + pd.DateOffset(years=years) - pd.Timedelta(days=1))
        out.append((a.date().isoformat(), e.date().isoformat()))
        a = e + pd.Timedelta(days=1)
    return out


def sec_queries(fam: pd.DataFrame, resolver: EntityResolver) -> tuple[list[str], list[tuple[str, str]]]:
    """(distinct code queries, distinct (phrase query, cik) pairs) for the lean EDGAR pass."""
    codes = list(dict.fromkeys(f'"{c}"' for cs in fam["code_keys"] for c in (cs or [])))
    cik_cache: dict = {}
    pairs: dict = {}
    lo = fam["later_owners"] if "later_owners" in fam else [()] * len(fam)
    for eids, later, targets, modality in zip(fam["assignee_entities"], lo, fam["targets"], fam["modality"]):
        ciks: list[str] = []
        for e, *_ in tuple(eids) + tuple(later or ()):
            if e not in cik_cache:
                cik_cache[e] = list(dict.fromkeys(c for o in resolver.closure(e, None) for c in resolver.ciks(o)))
            ciks += cik_cache[e]
        if not ciks:
            continue
        phrases = [f'"{p}"' for t in (targets or [])[:1] for p in target_phrases(t)]
        if modality in MODALITY_TERMS and " OR " not in MODALITY_TERMS[modality]:
            phrases.append(f'"{MODALITY_TERMS[modality]}"')
        for cik in dict.fromkeys(ciks):
            for q in phrases:
                pairs[(q, cik)] = None
    return codes, list(pairs)


def collect_sec_lean(fam: pd.DataFrame, resolver: EntityResolver, edgar: EdgarFTSSource, start: str, end: str,
                     period_years: int = 5, workers: int = 6) -> tuple[pd.DataFrame, dict]:
    """EDGAR latency (~0.7 s) dominates, so ``workers`` threads run queries concurrently; they share the
    source's rate limit (request starts >= min_interval_s apart, SEC fair access <= 10/s). Results keep
    query order, so the output does not depend on ``workers``."""
    from concurrent.futures import ThreadPoolExecutor

    codes, cik_pairs = sec_queries(fam, resolver)
    periods = _periods(start, end, period_years)
    jobs = [(q, start, end, None) for q in codes] + [(q, a, b, cik) for q, cik in cik_pairs for a, b in periods]
    log.info("EDGAR lean: %d code queries + %d (phrase, CIK) queries x %d periods = %d queries, %d workers",
             len(codes), len(cik_pairs), len(periods), len(jobs), workers)

    def run(job):
        q, a, b, cik = job
        return [(h, q) for h in edgar.search(q, startdt=a, enddt=b, ciks=cik)]

    hits: list[tuple[dict, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for n, res in enumerate(pool.map(run, jobs), 1):
            hits.extend(res)
            if n % 2000 == 0:
                log.info("EDGAR queries: %d/%d (requests %d, cache hits %d)", n, len(jobs), edgar.http.n_requests,
                         edgar.http.n_cache_hits)
    sec = sec_frame(hits) if hits else sec_frame([])
    return sec, {"sec_code_queries": len(codes), "sec_cik_queries": len(cik_pairs) * len(periods)}


def name_vocab(trials: pd.DataFrame) -> set:
    """Every intervention name the engine's name bridge can match (records_frame ``names``)."""
    col = trials["intervention_names"] if "intervention_names" in trials else trials["interventions"]
    return {n for lst in col.apply(distinctive_names) for n in lst}


def collect_bulk(fams: pd.DataFrame, extractions: pd.DataFrame | None, resolver: EntityResolver, ctgov: CTGovSource,
                 edgar: EdgarFTSSource | None, bulk_cfg: dict, as_of, reassignments: pd.DataFrame | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Returns (family features, trials frame, sec frame, query log). Trials come first so the
    family token sets can be restricted to the intervention-name vocabulary."""
    end = pd.Timestamp(as_of).date().isoformat() if as_of is not None else dt.date.today().isoformat()
    first, last = bulk_years(fams["priority_date"], bulk_cfg, end)
    trials = fetch_trials_bulk(ctgov, first, last, page_size=int(bulk_cfg.get("ctgov_page_size", 1000)))
    vocab = name_vocab(trials)
    log.info("CT.gov bulk: %d studies, %d distinct intervention names; building family features", len(trials), len(vocab))
    fam = engine.family_features(fams, extractions, resolver, token_vocab=vocab, reassignments=reassignments)
    qlog = {"mode": "bulk", "ctgov_years": [first, last], "n_trials": len(trials),
            "ctgov_http_requests": ctgov.http.n_requests, "ctgov_cache_hits": ctgov.http.n_cache_hits}
    if edgar is not None:
        sec, sq = collect_sec_lean(fam, resolver, edgar, str(bulk_cfg.get("sec_start", "2001-01-01")), end,
                                   int(bulk_cfg.get("sec_period_years", 5)), int(bulk_cfg.get("sec_workers", 6)))
        qlog.update(sq, n_sec=len(sec), sec_http_requests=edgar.http.n_requests, sec_cache_hits=edgar.http.n_cache_hits)
    else:
        sec = sec_frame([])
        qlog["n_sec"] = 0
    log.info("bulk retrieval: %s", qlog)
    return fam, trials, sec, qlog
