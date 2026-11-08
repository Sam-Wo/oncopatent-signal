"""Oncology candidate filter (spec 4.1).

Candidate query = CPC prefix hit OR keyword hit on title/abstract.
Final decision refines that with negative phrases (e.g. "tumor necrosis factor"):

* CPC hit on A61P35 or C07K16/30*  -> oncology
* CPC hit only on A61K47/68* (conjugates; also used for anti-infective / autoimmune
  conjugates)                       -> oncology only if an oncology keyword is present
                                       that is not explained by a negative phrase
* keyword-only hit                  -> oncology if a keyword survives after removing
                                       negative phrases

The same functions build the BigQuery WHERE clause, so local filtering and the
server-side candidate query stay consistent.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

STRONG_CPC = ("A61P35", "C07K16/30", "C07K16/32")


def _norm_cpc(code: str) -> str:
    return code.replace(" ", "").upper()


def cpc_matches(codes: Iterable[str], prefixes: Iterable[str]) -> list[str]:
    """Return the configured prefixes that any CPC code falls under.

    "A61P35" matches main group A61P35/xx; "C07K16/30" matches subgroup 30 and its
    numerically-prefixed children (C07K16/3015). CPC hierarchy is by dot level, so
    children with other numbers (e.g. C07K16/32 under C07K16/30) must be listed
    explicitly in config.
    """
    codes = [_norm_cpc(c) for c in codes or []]
    hits = []
    for p in prefixes:
        p = _norm_cpc(p)
        stem = p if "/" in p else p + "/"
        if any(c.startswith(stem) for c in codes):
            hits.append(p)
    return hits


def _keyword_regex(keywords: Iterable[str]) -> re.Pattern:
    # word-start match; keywords are stems ("malignan", "metasta") so allow trailing letters
    alt = "|".join(re.escape(k.lower()) for k in keywords)
    return re.compile(rf"\b(?:{alt})", re.IGNORECASE)


class OncologyFilter:
    def __init__(self, cpc_prefixes: list[str], keywords: list[str], negative_phrases: list[str]):
        self.cpc_prefixes = cpc_prefixes
        self.kw_re = _keyword_regex(keywords)
        self.neg = [n.lower() for n in negative_phrases]

    @classmethod
    def from_config(cls, cfg) -> OncologyFilter:
        ic = cfg["ingest"]
        return cls(ic["cpc_prefixes"], ic["keywords"], ic.get("negative_phrases", []))

    def _strip_negatives(self, text: str) -> str:
        t = text.lower()
        for n in self.neg:
            t = t.replace(n, " ")
        return t

    def flags(self, cpc_codes: list[str], title: str | None, abstract: str | None) -> dict:
        text = f"{title or ''} {abstract or ''}"
        cpc_hits = cpc_matches(cpc_codes, self.cpc_prefixes)
        kw_hit = bool(self.kw_re.search(text))
        neg_hit = any(n in text.lower() for n in self.neg)
        kw_clean = bool(self.kw_re.search(self._strip_negatives(text)))
        strong = any(h.startswith(STRONG_CPC) for h in cpc_hits)
        if strong:
            decision = True
        elif cpc_hits:  # conjugate-only CPC
            decision = kw_clean
        else:
            decision = kw_clean
        return {"cpc_hit": bool(cpc_hits), "keyword_hit": kw_hit, "negative_hit": neg_hit, "is_oncology": decision}


def bigquery_where_clause(cpc_prefixes: list[str], keywords: list[str]) -> str:
    """Server-side candidate predicate (CPC OR keyword). Negative phrases are applied locally."""
    cpc_terms = " OR ".join(f"STARTS_WITH(c.code, '{p}')" for p in cpc_prefixes)
    kw = "|".join(re.escape(k.lower()) for k in keywords)
    return (
        f"(EXISTS (SELECT 1 FROM UNNEST(cpc) c WHERE {cpc_terms})"
        f" OR EXISTS (SELECT 1 FROM UNNEST(title_localized) t WHERE t.language = 'en' AND REGEXP_CONTAINS(LOWER(t.text), r'\\b({kw})'))"
        f" OR EXISTS (SELECT 1 FROM UNNEST(abstract_localized) a WHERE a.language = 'en' AND REGEXP_CONTAINS(LOWER(a.text), r'\\b({kw})')))"
    )
