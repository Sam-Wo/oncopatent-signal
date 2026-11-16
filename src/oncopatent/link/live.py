"""Candidate-record retrieval from the live registries for a set of families (real data, gold set).

Queries per family (deduplicated across families; every response cached on disk):

* CT.gov  ``query.spons=<sponsor name>`` AND ``query.term=<target term>`` for every name of every
  entity affiliated with the assignee (alias table) and every family target;
* CT.gov  ``query.intr=<code>`` for every development code found in the family text;
* CT.gov  ``query.term=<target term> AND <modality term>`` (target + modality, sponsor-agnostic);
  every CT.gov query is restricted to studies starting inside the link window
  (``filter.advanced=AREA[StartDate]RANGE[priority, priority + max_trial_lag_years]``), oldest first;
* CT.gov  ``query.spons=<sponsor name>`` AND ``query.cond=<oncology terms>`` (earliest oncology trials);
* EDGAR   ``"<code>"``, and ``"<target>"`` restricted to the filers of the assignee and its affiliates
  (CIKs documented in the alias table's notes), within the time window.
"""

from __future__ import annotations

import logging

import pandas as pd

from oncopatent.link.entities import EntityResolver, normalize_name
from oncopatent.link.sources import CTGovSource, EdgarFTSSource, sec_frame, trials_frame
from oncopatent.vocab import TARGETS

log = logging.getLogger(__name__)

MODALITY_TERMS = {
    "adc": "antibody-drug conjugate", "mab": "monoclonal antibody", "bispecific": "bispecific",
    "small_molecule": "inhibitor", "car_t": "CAR-T", "cell_therapy": "cell therapy", "vaccine": "vaccine",
    "rna": "siRNA OR antisense", "radioligand": "radioligand", "other": "oncolytic",
}


def target_term(sym: str) -> str:
    """CT.gov search expression for a target: symbol OR its most common short alias ("ERBB2 OR HER2")."""
    aliases = [a for a in TARGETS.get(sym, []) if 2 < len(a) <= 10 and " " not in a and a.upper() != sym]
    return f"{sym} OR {aliases[0]}" if aliases else sym


def target_phrases(sym: str) -> list[str]:
    aliases = [a for a in TARGETS.get(sym, []) if 2 < len(a) <= 10 and " " not in a and a.upper() != sym]
    return [sym] + aliases[:1]


ONCOLOGY_COND = "cancer OR tumor OR neoplasm OR carcinoma OR lymphoma OR leukemia OR myeloma OR melanoma OR sarcoma"


def entity_query_names(resolver: EntityResolver, eids, raw_names, per_entity: int = 2) -> list[str]:
    """Sponsor search names: the family's own assignee strings, then for every affiliated entity (own
    entities first) up to ``per_entity`` distinct names (one per normalised form, shortest spelling)."""
    out: list[str] = list(dict.fromkeys(n.strip() for n in raw_names if n and n.strip()))
    seen = {normalize_name(n) for n in out}
    order: list[str] = []
    for eid in eids:
        for other in resolver.closure(eid, None):
            if other not in order:
                order.append(other)
    for ent in order:
        groups: dict[str, str] = {}
        for n in resolver.alias_names(ent):
            k = normalize_name(n)
            if k and k not in seen and (k not in groups or len(n) < len(groups[k])):
                groups[k] = n
        for k, n in sorted(groups.items(), key=lambda kv: len(kv[1]))[:per_entity]:
            seen.add(k)
            out.append(n)
    return out


def collect_records(fam: pd.DataFrame, resolver: EntityResolver, ctgov: CTGovSource, edgar: EdgarFTSSource | None,
                    max_lag_years: float = 12, max_pages: int = 3, use_sec: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``fam`` = engine.family_features output. Returns (trials frame, sec frame, query log)."""
    studies: list[dict] = []
    sec_hits: list[tuple[dict, str]] = []
    done: set = set()
    qlog = {"ctgov_queries": 0, "sec_queries": 0}

    def ct(window, **q):
        key = ("ct", tuple(sorted(q.items())), window)
        if key in done:
            return
        done.add(key)
        qlog["ctgov_queries"] += 1
        studies.extend(ctgov.search(max_pages=max_pages, sort="StartDate:asc", start_range=window, **q))

    def ed(q, start, end, cik=None):
        key = ("sec", q, start[:4], end[:4], cik)
        if key in done or edgar is None:
            return
        done.add(key)
        qlog["sec_queries"] += 1
        sec_hits.extend((h, q) for h in edgar.search(q, startdt=start, enddt=end, ciks=cik))

    for r in fam.itertuples():
        eids = [e for e, _ in r.assignee_entities] + [e for e, *_ in getattr(r, "later_owners", ())]
        names = entity_query_names(resolver, eids, r.assignees)
        terms = [target_term(t) for t in (r.targets or [])[:2]]
        start = pd.Timestamp(r.priority_date).date().isoformat()
        end = (pd.Timestamp(r.priority_date) + pd.DateOffset(years=int(max_lag_years))).date().isoformat()
        win = (start, end)
        for n in names:
            # earliest oncology trials of the sponsor in the window (robust to wrong patent-side targets)
            ct(win, spons=n, cond=ONCOLOGY_COND)
            for t in terms:
                ct(win, spons=n, term=t)
        for c in r.code_keys or []:
            ct(win, intr=c)
            if use_sec:
                ed(f'"{c}"', start, end)
        if terms and r.modality:
            ct(win, term=f"{terms[0]} AND {MODALITY_TERMS.get(r.modality, r.modality)}")
        if use_sec:
            # filings of the assignee and its affiliates (CIKs from the alias table) naming the target
            ciks = list(dict.fromkeys(c for e in eids for o in resolver.closure(e, None) for c in resolver.ciks(o)))
            phrases = [f'"{p}"' for t in (r.targets or [])[:1] for p in target_phrases(t)]
            if r.modality in MODALITY_TERMS and " OR " not in MODALITY_TERMS[r.modality]:
                phrases.append(f'"{MODALITY_TERMS[r.modality]}"')
            for cik in ciks:
                for q in phrases:
                    ed(q, start, end, cik)
            if not ciks:
                for n in names[:2]:
                    for q in phrases[:1]:
                        ed(f'"{n}" {q}', start, end)
    trials = trials_frame(studies)
    sec = sec_frame(sec_hits) if sec_hits else sec_frame([])
    qlog.update(n_trials=len(trials), n_sec=len(sec), http_requests=ctgov.http.n_requests,
                cache_hits=ctgov.http.n_cache_hits)
    log.info("live retrieval: %s", qlog)
    return trials, sec, qlog
