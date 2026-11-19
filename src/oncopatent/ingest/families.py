"""Flatten BigQuery-shaped rows, deduplicate to patent families, build citation edges."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

from oncopatent.ingest.filters import OncologyFilter

log = logging.getLogger(__name__)

CLAIM_SPLIT = re.compile(r"(?:^|\n|\s)(\d{1,3})\s*[.)]\s+(?=[A-Z])")
DEPENDENT = re.compile(r"\b(?:of|in|to|according to|as claimed in|as defined in|as in)\s+(?:any\s+(?:one\s+)?of\s+)?claims?\s+\d+",
                       re.IGNORECASE)
PRECEDING = re.compile(r"\bof (?:any (?:one )?of )?the preceding claims\b|\bany preceding claim\b", re.IGNORECASE)


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, float) and np.isnan(v):
        return []
    return list(v)


def _english(localized) -> str | None:
    items = _as_list(localized)
    for it in items:
        if (it.get("language") or "").lower() == "en" and it.get("text"):
            return it["text"]
    return None


def _int_date(v) -> pd.Timestamp | pd.NaT:
    if v is None or (isinstance(v, float) and np.isnan(v)) or int(v) == 0:
        return pd.NaT
    s = str(int(v))
    try:
        return pd.Timestamp(year=int(s[:4]), month=max(1, int(s[4:6])), day=max(1, int(s[6:8])))
    except ValueError:
        return pd.NaT


def flatten_publications(raw: pd.DataFrame, filt: OncologyFilter) -> pd.DataFrame:
    """Nested BigQuery rows -> one flat row per publication with filter flags."""
    rows = []
    for r in raw.itertuples(index=False):
        title = _english(r.title_localized)
        abstract = _english(r.abstract_localized)
        cpc_codes = [c["code"] for c in _as_list(r.cpc)]
        assignees = [a["name"] for a in _as_list(getattr(r, "assignee_harmonized", None)) if a.get("name")]
        if not assignees:
            assignees = [a for a in _as_list(getattr(r, "assignee", None)) if a]
        flags = filt.flags(cpc_codes, title, abstract)
        rows.append({
            "publication_number": r.publication_number,
            "family_id": str(r.family_id),
            "country_code": r.country_code,
            "kind_code": r.kind_code,
            "publication_date": _int_date(r.publication_date),
            "filing_date": _int_date(r.filing_date),
            "priority_date": _int_date(r.priority_date),
            "title": title,
            "abstract": abstract,
            "claims": _english(getattr(r, "claims_localized", None)),
            "description": _english(getattr(r, "description_localized", None)),
            "assignees": assignees,
            "inventors": [i["name"] for i in _as_list(r.inventor_harmonized) if i.get("name")],
            "cpc_codes": cpc_codes,
            "cpc_first": next((c["code"] for c in _as_list(r.cpc) if c.get("first")), cpc_codes[0] if cpc_codes else None),
            "cited_publications": [c["publication_number"] for c in _as_list(r.citation) if c.get("publication_number")],
            "cited_categories": [c.get("category") or "" for c in _as_list(r.citation) if c.get("publication_number")],
            **flags,
        })
    return pd.DataFrame(rows)


def split_claims(claims: str | None) -> list[str]:
    """Split a claims block into individual claims (numbered '1. ...')."""
    if not claims:
        return []
    parts = CLAIM_SPLIT.split("\n" + claims)
    out = []
    # parts = [prefix, num, text, num, text, ...]
    for i in range(1, len(parts) - 1, 2):
        txt = parts[i + 1].strip()
        if txt:
            out.append(txt)
    if not out:
        out = [claims.strip()]
    return out


def independent_claims(claims: str | None) -> list[str]:
    return [c for c in split_claims(claims) if not DEPENDENT.search(c) and not PRECEDING.search(c)]


def _pick_representative(group: pd.DataFrame, preference: Iterable[str]) -> pd.Series:
    pref = {cc: i for i, cc in enumerate(preference)}
    g = group.assign(
        _has_en=group["abstract"].notna() & group["title"].notna(),
        _has_claims=group["claims"].notna(),
        _pref=group["country_code"].map(lambda c: pref.get(c, len(pref))),
    ).sort_values(["_has_en", "_has_claims", "_pref", "publication_date"], ascending=[False, False, True, True])
    return g.iloc[0]


def build_families(pubs: pd.DataFrame, preference: list[str]) -> pd.DataFrame:
    """Deduplicate publications to one row per family (only families flagged oncology).

    Google Patents uses family_id -1 for publications without a family yet (mostly very recent US
    publications); grouping them would build one meaningless "family", so they are left out."""
    no_family = pubs["family_id"].astype(str) == "-1"
    if no_family.any():
        log.info("skipping %d publications without a family (family_id -1, %d flagged oncology)",
                 int(no_family.sum()), int((no_family & pubs["is_oncology"].fillna(False).astype(bool)).sum()))
        pubs = pubs[~no_family]
    onc_fams = set(pubs.loc[pubs["is_oncology"], "family_id"])
    pubs = pubs[pubs["family_id"].isin(onc_fams)]
    out = []
    for fid, g in pubs.groupby("family_id", sort=False):
        rep = _pick_representative(g, preference)
        claims = rep["claims"] if isinstance(rep["claims"], str) else next((c for c in g["claims"] if isinstance(c, str)), None)
        title = rep["title"] if isinstance(rep["title"], str) else next((t for t in g["title"] if isinstance(t, str)), None)
        abstract = rep["abstract"] if isinstance(rep["abstract"], str) else next((a for a in g["abstract"] if isinstance(a, str)), None)
        allc = split_claims(claims)
        indep = independent_claims(claims)
        assignees = list(dict.fromkeys(a for lst in g["assignees"] for a in lst))
        rep_ass = list(rep["assignees"]) if len(rep["assignees"]) else assignees
        n_back = sum(len(x) for x in g["cited_publications"])
        out.append({
            "family_id": fid,
            "rep_publication_number": rep["publication_number"],
            "priority_date": g["priority_date"].min(),
            "earliest_filing_date": g["filing_date"].min(),
            "earliest_publication_date": g["publication_date"].min(),
            "title": title,
            "abstract": abstract,
            "claims": claims,
            "independent_claims": indep,
            "n_claims": len(allc),
            "n_independent_claims": len(indep),
            "assignees": assignees,
            "assignee_primary": rep_ass[0] if rep_ass else None,
            "inventors": list(dict.fromkeys(i for lst in g["inventors"] for i in lst)),
            "cpc_codes": list(dict.fromkeys(c for lst in g["cpc_codes"] for c in lst)),
            "cpc_main": rep["cpc_first"],
            "countries": sorted(set(g["country_code"])),
            "n_publications": len(g),
            "n_jurisdictions": g["country_code"].nunique(),
            "publication_numbers": list(g["publication_number"]),
            "n_backward_citations": int(len(set(c for lst in g["cited_publications"] for c in lst))) if n_back else 0,
        })
    fam = pd.DataFrame(out)
    fam["priority_year"] = fam["priority_date"].dt.year.astype("Int64")
    return fam.sort_values("priority_date").reset_index(drop=True)


def build_family_citations(pubs: pd.DataFrame, families: pd.DataFrame, pub2fam: dict | None = None,
                           keep: set | None = None) -> pd.DataFrame:
    """Publication-level citations -> family-level edges within the oncology subset.

    ``pub2fam``/``keep`` let a caller process citing publications one bucket at a time while resolving
    cited publications against the whole corpus.
    """
    if pub2fam is None:
        pub2fam = dict(zip(pubs["publication_number"], pubs["family_id"]))
    keep = set(families["family_id"]) if keep is None else keep
    rows = []
    for r in pubs[pubs["family_id"].isin(keep)].itertuples(index=False):
        for cited, cat in zip(r.cited_publications, r.cited_categories):
            cf = pub2fam.get(cited)
            if cf is None or cf not in keep or cf == r.family_id:
                continue
            rows.append((r.family_id, cf, r.publication_date, cat or None))
    e = pd.DataFrame(rows, columns=["citing_family_id", "cited_family_id", "citation_date", "category"])
    if e.empty:
        return e
    e = e.sort_values("citation_date").drop_duplicates(["citing_family_id", "cited_family_id"], keep="first")
    return e.reset_index(drop=True)
