"""Assignee / sponsor resolution: company-name normalisation, the alias table, fuzzy matching
and the affiliation graph (subsidiary, acquisition, licence).

Matching ladder for a raw name (first hit wins):

1. ``alias``  - normalised name equals an alias-table identity row (self / former_name)     score 1.0
2. ``core``   - core key (descriptors such as PHARMA/THERAPEUTICS stripped) equals the core
               key of exactly one alias-table entity                                        score 0.97
3. ``fuzzy``  - rapidfuzz token_sort_ratio of core keys >= ``link.fuzzy_threshold``         score ratio/100
4. ``new``    - a fresh entity ``E:<core key>``; names sharing a core key (or fuzzy-matching an
               earlier new entity) collapse into it                                         score 1.0 / ratio

Affiliations come only from alias-table rows with relation subsidiary / acquired / licensee.
Subsidiary and acquisition edges are walked in both directions (a parent sponsoring its
subsidiary's patents, or the reverse); a licence edge only from licensor to licensee.
Any edge with a ``since_year`` (acquisition, licence) is valid only for records dated in or after that year,
and one with an ``until_year`` (divestiture) only up to that year.

Several alias tables can be loaded (the hand table first, then generated ones such as the Wikidata
affiliations); for an alias string claimed by two tables the first wins.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

log = logging.getLogger(__name__)

IDENTITY_RELATIONS = {"self", "former_name"}
EDGE_RELATIONS = {"subsidiary", "acquired", "licensee"}
DEFAULT_RELATION_WEIGHTS = {
    "self": 1.0, "former_name": 1.0, "subsidiary": 0.95, "acquired": 0.95, "licensee": 0.9, "collaborator": 0.8,
}

# legal-form tokens, stripped from the end of a name (iteratively)
LEGAL_SUFFIXES = {
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "LLC", "LLP", "LP", "PLC",
    "AG", "GMBH", "MBH", "SA", "SAS", "SARL", "SPA", "SRL", "NV", "BV", "AB", "AS", "ASA", "OY", "OYJ", "KK",
    "SE", "KGAA", "PTY", "PVT", "CV", "SL", "SAU", "BHD", "SDN", "ULC", "PC", "AND", "KG", "PUBL",
}
# legal-form phrases stripped anywhere
LEGAL_PHRASES = ["KABUSHIKI KAISHA", "CO LTD", "AKTIENGESELLSCHAFT", "SOCIETE ANONYME", "YUGEN KAISHA"]
# leading boilerplate in institutional names
LEADING_PHRASES = ["BOARD OF REGENTS", "REGENTS OF", "REGENTS", "TRUSTEES OF", "PRESIDENT AND FELLOWS OF",
                   "BOARD OF TRUSTEES OF", "BOARD OF TRUSTEES"]
# abbreviations / plural variants -> canonical token (kept in the normalised key)
TOKEN_MAP = {
    "UNIV": "UNIVERSITY", "UNIVERSITAET": "UNIVERSITY", "UNIVERSITAT": "UNIVERSITY", "UNIVERSITE": "UNIVERSITY",
    "INST": "INSTITUTE", "CTR": "CENTER", "CENTRE": "CENTER", "HOSP": "HOSPITAL", "RES": "RESEARCH",
    "FOUND": "FOUNDATION", "LAB": "LABORATORY", "LABS": "LABORATORY", "LABORATORIES": "LABORATORY",
    "PHARMACEUTICALS": "PHARMACEUTICAL", "PHARMACEUTICA": "PHARMACEUTICAL", "PHARMS": "PHARMACEUTICAL",
    "PHARM": "PHARMACEUTICAL", "THERAPEUTICS": "THERAPEUTIC", "BIOSCIENCES": "BIOSCIENCE", "SCIENCES": "SCIENCE",
    "BIOTHERAPEUTICS": "BIOTHERAPEUTIC", "IMMUNOTHERAPEUTICS": "IMMUNOTHERAPEUTIC", "TECHNOLOGIES": "TECHNOLOGY",
    "HOLDINGS": "HOLDING", "INDUSTRIES": "INDUSTRY", "MEDICINES": "MEDICINE", "BIOPHARMACEUTICALS": "BIOPHARMACEUTICAL",
    "BIOLOGICALS": "BIOLOGIC", "BIOLOGICS": "BIOLOGIC", "ONCOLOGICS": "ONCOLOGY",
}
# descriptor tokens removed for the *core* key (applied after TOKEN_MAP, so singular forms suffice)
DESCRIPTORS = {
    "PHARMA", "PHARMACEUTICAL", "THERAPEUTIC", "BIO", "BIOPHARMA", "BIOPHARMACEUTICAL", "BIOSCIENCE", "BIOLOGIC",
    "BIOTECH", "BIOTECHNOLOGY", "BIOTHERAPEUTIC", "ONCOLOGY", "IMMUNOTHERAPEUTIC", "IMMUNOTHERAPY", "SCIENCE",
    "LIFE", "HEALTHCARE", "HEALTH", "LABORATORY", "RESEARCH", "HOLDING", "GROUP", "INTERNATIONAL", "GLOBAL",
    "USA", "MEDICINE", "DEVELOPMENT", "INDUSTRY", "TECHNOLOGY", "CHEMICAL",
}
# institutional words are never stripped (they distinguish "X University" from "X Hospital")
INSTITUTIONAL = {"UNIVERSITY", "INSTITUTE", "CENTER", "HOSPITAL", "FOUNDATION", "COLLEGE", "SCHOOL", "MEDICAL",
                 "CANCER", "CLINIC", "COUNCIL", "NATIONAL"}
_DROP_ANYWHERE = {"THE", "OF"}


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


# ownership tails: "Kite, A Gilead Company", "X Inc., a wholly owned subsidiary of Y", EDGAR "INC /WA/"
_TAILS = [re.compile(r",?\s+(?:A|AN)\s+(?:WHOLLY[- ]OWNED\s+)?SUBSIDIARY\s+OF\b.*$", re.I),
          re.compile(r",\s+(?:A|AN)\s+[A-Z][\w&.\- ]{1,40}\s+COMPANY\s*$", re.I),
          re.compile(r"\s*/[A-Z]{2,3}/?\s*$")]


def _tokens(name: str) -> list[str]:
    s = str(name)
    for pat in _TAILS:
        s = pat.sub("", s)
    s = _ascii(s).upper().replace("&", " AND ").replace("+", " AND ")
    s = re.sub(r"\([^)]*\)", " ", s)  # "(US)", "(TICKER)"
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    toks = s.split()
    # glue runs of single letters: "S A" -> "SA", "K K" -> "KK" (but keep a lone initial like "F")
    out: list[str] = []
    run: list[str] = []
    for t in toks + [""]:
        if len(t) == 1 and t.isalpha():
            run.append(t)
            continue
        if run:
            out.extend(["".join(run)] if len(run) > 1 else run)
            run = []
        if t:
            out.append(t)
    return out


@lru_cache(maxsize=200_000)
def normalize_name(name: str | None) -> str:
    """Canonical comparison key: upper-case ASCII, punctuation removed, legal suffixes removed,
    abbreviations expanded (UNIV -> UNIVERSITY), "UNIVERSITY OF X" -> "UNIVERSITY X"."""
    if not name or not str(name).strip():
        return ""
    toks = _tokens(name)
    s = " " + " ".join(toks) + " "
    for ph in LEGAL_PHRASES:
        s = s.replace(f" {ph} ", " ")
    toks = s.split()
    while toks and toks[0] == "THE":
        toks = toks[1:]
    for ph in LEADING_PHRASES:
        p = ph.split()
        if toks[: len(p)] == p and len(toks) > len(p):
            toks = toks[len(p):]
            break
    toks = [TOKEN_MAP.get(t, t) for t in toks if t not in _DROP_ANYWHERE]
    while len(toks) > 1 and toks[-1] in LEGAL_SUFFIXES:
        toks.pop()
    # a lone leading initial ("F HOFFMANN LA ROCHE") carries no information
    if len(toks) > 2 and len(toks[0]) == 1:
        toks = toks[1:]
    return " ".join(toks)


@lru_cache(maxsize=200_000)
def core_name(name: str | None) -> str:
    """normalize_name with business descriptors (PHARMA, THERAPEUTIC, BIO, ...) removed.
    Institutional words are kept; if nothing would remain, the normalised key is returned."""
    norm = normalize_name(name)
    toks = norm.split()
    if any(t in INSTITUTIONAL for t in toks):
        return norm
    core = [t for t in toks if t not in DESCRIPTORS and t != "AND"]
    return " ".join(core) if core else norm


@dataclass(frozen=True)
class Resolution:
    raw_name: str
    entity_id: str
    entity_name: str
    match_type: str  # alias | core | fuzzy | new
    match_score: float


@dataclass(frozen=True)
class Edge:
    other: str
    relation: str  # subsidiary | acquired | licensee
    since_year: int | None
    direction: str  # "up" = this entity is the child/acquiree/licensor, "down" = reverse
    until_year: int | None = None


ALIAS_COLUMNS = ["alias", "entity_id", "entity_name", "relation", "since_year", "until_year", "note"]


def load_alias_table(path: str | Path | None, extra: list | tuple = ()) -> pd.DataFrame:
    """The hand table at ``path`` plus any ``extra`` generated tables (missing extras are skipped).
    Identity rows of an extra table whose alias string the hand table already lists are dropped."""
    cols = ALIAS_COLUMNS
    frames = []
    for i, p in enumerate([path, *extra]):
        if p is None or not Path(p).exists():
            if p is not None and i == 0:
                log.warning("alias table %s not found - resolving by name similarity only", p)
            continue
        df = pd.read_csv(p, dtype={"entity_id": str})
        for c in cols:
            if c not in df.columns:
                df[c] = None
        df["relation"] = df["relation"].fillna("self").astype(str).str.strip().str.lower()
        for c in ("since_year", "until_year"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
        df = df.dropna(subset=["alias", "entity_id"])[cols]
        if frames:
            seen = set(pd.concat(frames)["alias"].astype(str).str.strip().str.casefold())
            df = df[~(df["relation"].isin(IDENTITY_RELATIONS) & df["alias"].astype(str).str.strip().str.casefold().isin(seen))]
            log.info("alias table %s: %d rows", Path(p).name, len(df))
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


class _SortedKeyIndex:
    """Exact, fast equivalent of ``process.extractOne(key, keys, scorer=fuzz.token_sort_ratio,
    score_cutoff=T)`` over a growing list of keys (insertion order kept for ties).

    token_sort_ratio is ``fuzz.ratio`` on the token-sorted strings, so each key is sorted once on
    insertion. ratio = 100 * (1 - d / (la + lb)) with Indel distance d >= |la - lb|, so a score >= T
    is only possible for |la - lb| <= e * (la + lb), e = 1 - T/100: only those length buckets are
    searched. With ~200k distinct assignee names this turns hours of re-sorting into seconds."""

    def __init__(self):
        self._buckets: dict[int, tuple[list[str], list[str], list[int]]] = {}
        self._n = 0

    @staticmethod
    def _sort(s: str) -> str:
        return " ".join(sorted(s.split()))

    def add(self, key: str) -> None:
        s = self._sort(key)
        keys, sorted_, order = self._buckets.setdefault(len(s), ([], [], []))
        keys.append(key)
        sorted_.append(s)
        order.append(self._n)
        self._n += 1

    def best(self, key: str, threshold: float) -> tuple[str, float] | None:
        s = self._sort(key)
        la = len(s)
        e = max(0.0, 1.0 - float(threshold) / 100.0)
        lo = int((la * (1 - e)) // (1 + e)) - 1 if e < 1 else 0
        hi = int(-(-la * (1 + e) // (1 - e))) + 1 if e < 1 else max(self._buckets, default=0)
        best: tuple[float, int, str] | None = None  # (score, -insertion index, key)
        for L in range(max(0, lo), hi + 1):
            b = self._buckets.get(L)
            if not b:
                continue
            hit = process.extractOne(s, b[1], scorer=fuzz.ratio, score_cutoff=threshold)
            if hit is None:
                continue
            _, score, i = hit
            cand = (float(score), -b[2][i], b[0][i])
            if best is None or cand[:2] > best[:2]:
                best = cand
        return (best[2], best[0]) if best else None


class EntityResolver:
    """Resolve raw company strings to entities and answer affiliation queries."""

    def __init__(self, aliases: pd.DataFrame | None = None, fuzzy_threshold: float = 92.0,
                 relation_weights: dict[str, float] | None = None, min_fuzzy_len: int = 5):
        self.threshold = float(fuzzy_threshold)
        self.min_fuzzy_len = int(min_fuzzy_len)
        self.weights = {**DEFAULT_RELATION_WEIGHTS, **(relation_weights or {})}
        self.aliases = aliases if aliases is not None else load_alias_table(None)
        self.names: dict[str, str] = {}  # entity_id -> display name
        self._exact: dict[str, str] = {}  # casefolded alias string -> entity_id (identity rows)
        self._norm: dict[str, str] = {}  # normalised alias -> entity_id
        self._ambiguous: set[str] = set()  # normalised keys claimed by two identity entities (MERCK)
        self._core: dict[str, set[str]] = {}  # core key -> entity ids (alias table)
        self._new_core: dict[str, str] = {}  # core key -> E:... entity (names outside the alias table)
        self._new_index = _SortedKeyIndex()  # the same keys, in insertion order, for fast fuzzy lookup
        self._edges: dict[str, list[Edge]] = {}
        self._cache: dict[str, Resolution] = {}
        self._build()

    # ------------------------------------------------------------------ construction
    def _add_identity(self, name: str, eid: str, overwrite: bool) -> None:
        n = normalize_name(name)
        if not n:
            return
        if overwrite:
            self._exact.setdefault(str(name).strip().casefold(), eid)
            if n in self._norm and self._norm[n] != eid and self._norm_src.get(n) == "identity":
                self._ambiguous.add(n)
            self._norm[n] = eid
            self._norm_src[n] = "identity"
        elif n not in self._norm:
            self._norm[n] = eid
            self._norm_src[n] = "entity_name"
        self._core.setdefault(core_name(name), set()).add(eid)

    def _build(self) -> None:
        a = self.aliases
        self._norm_src: dict[str, str] = {}
        ident = a[a["relation"].isin(IDENTITY_RELATIONS)]
        for r in ident.itertuples():
            self._add_identity(r.alias, r.entity_id, overwrite=True)
            if isinstance(r.entity_name, str):
                self.names.setdefault(r.entity_id, r.entity_name)
        # an edge row's entity_name names the parent/acquirer/licensee; lower priority than identity rows
        for r in a.itertuples():
            if isinstance(r.entity_name, str):
                self._add_identity(r.entity_name, r.entity_id, overwrite=False)
                self.names.setdefault(r.entity_id, r.entity_name)
        self._alias_keys = sorted(self._core)
        self._alias_index = _SortedKeyIndex()
        for k in self._alias_keys:
            if len(k) >= self.min_fuzzy_len:
                self._alias_index.add(k)
        edges = a[a["relation"].isin(EDGE_RELATIONS)]
        until_col = "until_year" in a.columns
        for r in edges.itertuples():
            child = self._resolve_identity(r.alias).entity_id
            parent = r.entity_id
            if child == parent:
                continue
            since = int(r.since_year) if pd.notna(r.since_year) else None
            until = int(r.until_year) if until_col and pd.notna(r.until_year) else None
            self._edges.setdefault(child, []).append(Edge(parent, r.relation, since, "up", until))
            if r.relation in ("subsidiary", "acquired"):
                self._edges.setdefault(parent, []).append(Edge(child, r.relation, since, "down", until))
        self._cache.clear()

    # ------------------------------------------------------------------ resolution
    def _resolve_identity(self, raw: str) -> Resolution:
        norm, core = normalize_name(raw), core_name(raw)
        if not norm:
            return Resolution(raw, "E:", "", "new", 0.0)
        exact = self._exact.get(str(raw).strip().casefold())
        if exact is not None:
            return Resolution(raw, exact, self.names.get(exact, raw), "alias", 1.0)
        if norm in self._ambiguous:  # e.g. "Merck" when both Merck & Co and Merck KGaA are listed
            return self._new(raw, norm, norm)
        if norm in self._norm:
            eid = self._norm[norm]
            return Resolution(raw, eid, self.names.get(eid, raw), "alias", 1.0)
        ents = self._core.get(core, set())
        if len(ents) == 1:
            eid = next(iter(ents))
            return Resolution(raw, eid, self.names.get(eid, raw), "core", 0.97)
        if len(ents) > 1:  # ambiguous core key (e.g. MERCK): never merge, keep a separate entity
            return self._new(raw, norm, norm)
        hit = self._alias_index.best(core, self.threshold) if len(core) >= self.min_fuzzy_len else None
        if hit:
            ents = self._core[hit[0]]
            if len(ents) == 1:
                eid = next(iter(ents))
                return Resolution(raw, eid, self.names.get(eid, raw), "fuzzy", hit[1] / 100.0)
        return self._new(raw, core, norm)

    def _new(self, raw: str, key: str, norm: str) -> Resolution:
        if key in self._new_core:
            eid = self._new_core[key]
            return Resolution(raw, eid, self.names.get(eid, raw), "new", 1.0)
        hit = None
        if len(key) >= self.min_fuzzy_len:
            hit = self._new_index.best(key, self.threshold)
            if hit is not None and len(hit[0]) < self.min_fuzzy_len:
                hit = None
        if hit:
            eid = self._new_core[hit[0]]
            self._new_core[key] = eid
            self._new_index.add(key)
            return Resolution(raw, eid, self.names.get(eid, raw), "fuzzy", hit[1] / 100.0)
        eid = f"E:{key}"
        self._new_core[key] = eid
        self._new_index.add(key)
        self.names.setdefault(eid, str(raw).strip())
        return Resolution(raw, eid, self.names[eid], "new", 1.0)

    def resolve(self, raw: str | None) -> Resolution | None:
        if raw is None or not str(raw).strip():
            return None
        raw = str(raw).strip()
        if raw not in self._cache:
            self._cache[raw] = self._resolve_identity(raw)
        return self._cache[raw]

    def resolve_all(self, names) -> dict[str, Resolution]:
        """Resolve many names deterministically (most frequent first, then alphabetical)."""
        s = pd.Series([str(n).strip() for n in names if n is not None and str(n).strip()])
        if s.empty:
            return {}
        order = s.value_counts().rename_axis("n").reset_index(name="c").sort_values(["c", "n"], ascending=[False, True])
        return {n: self.resolve(n) for n in order["n"]}

    # ------------------------------------------------------------------ affiliation
    def edges(self, eid: str) -> list[Edge]:
        return self._edges.get(eid, [])

    def _edge_valid(self, e: Edge, year: int | None) -> bool:
        # an acquisition / licence / subsidiary edge with a since_year only holds for records dated in or
        # after that year (the deal closes some time during the year, so same-year records are accepted)
        if year is None:
            return True
        if e.since_year is not None and year < e.since_year:
            return False
        return not (e.until_year is not None and year > e.until_year)

    def _walkable(self, e: Edge) -> bool:
        # licences flow licensor -> licensee only
        return not (e.relation == "licensee" and e.direction == "down")

    def closure(self, eid: str, year: int | None = None, max_hops: int = 2) -> dict[str, tuple[str, float]]:
        """Entities affiliated with ``eid`` (incl. itself) -> (relation of first hop, weight).
        ``year=None`` ignores acquisition dates (used for candidate blocking)."""
        best: dict[str, tuple[str, float]] = {eid: ("self", 1.0)}
        frontier = [(eid, "self", 1.0)]
        for hop in range(max_hops):
            nxt = []
            for cur, rel0, w0 in frontier:
                for e in self.edges(cur):
                    if not self._walkable(e) or not self._edge_valid(e, year):
                        continue
                    # second hop: go further up the ownership chain, or down only into a subsidiary;
                    # never down into another company the parent/licensee acquired (a sibling, not the developer)
                    if hop > 0 and e.direction == "down" and e.relation != "subsidiary":
                        continue
                    rel = e.relation if rel0 == "self" else rel0
                    w = w0 * self.weights.get(e.relation, 0.5) * (1.0 if hop == 0 else 0.9)
                    if e.other not in best or best[e.other][1] < w:
                        best[e.other] = (rel, w)
                        nxt.append((e.other, rel, w))
            frontier = nxt
        return best

    def affiliation(self, assignee_eid: str, sponsor_eid: str, year: int | None) -> tuple[str, float]:
        """(relation, weight) linking a patent assignee entity to a record sponsor entity at ``year``."""
        if assignee_eid == sponsor_eid:
            return "self", 1.0
        return self.closure(assignee_eid, year).get(sponsor_eid, ("none", 0.0))

    def alias_names(self, eid: str) -> list[str]:
        """All alias-table strings naming ``eid`` (for building live search queries)."""
        a = self.aliases
        rows = a[(a["entity_id"] == eid) & a["relation"].isin(IDENTITY_RELATIONS)]
        names = list(rows["alias"]) + list(a.loc[a["entity_id"] == eid, "entity_name"].dropna())
        if eid in self.names:
            names.append(self.names[eid])
        return list(dict.fromkeys(str(n) for n in names))

    def ciks(self, eid: str) -> list[str]:
        """SEC CIKs documented in the alias table's ``note`` ("... (CIK 318154)") for names of ``eid``."""
        out = []
        for r in self.aliases.itertuples():
            m = re.search(r"CIK\s*0*(\d{3,10})", str(r.note or ""))
            if m and self._resolve_identity(r.alias).entity_id == eid:
                out.append(m.group(1))
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ output table
    def entity_table(self, roles: dict[str, str] | None = None) -> pd.DataFrame:
        """company_entities contract: one identity row per raw name, plus one row per affiliation edge."""
        rows = []
        for raw, res in self._cache.items():
            rows.append(dict(raw_name=raw, entity_id=res.entity_id, entity_name=res.entity_name,
                             relation="fuzzy" if res.match_type == "fuzzy" else "self",
                             match_score=res.match_score, since_year=pd.NA, match_type=res.match_type,
                             role=(roles or {}).get(raw, "")))
            for e in self.edges(res.entity_id):
                if not self._walkable(e):
                    continue
                rows.append(dict(raw_name=raw, entity_id=e.other, entity_name=self.names.get(e.other, e.other),
                                 relation=e.relation, match_score=res.match_score * self.weights.get(e.relation, 0.5),
                                 since_year=e.since_year if e.since_year is not None else pd.NA,
                                 match_type=f"edge:{e.direction}", role=(roles or {}).get(raw, "")))
        df = pd.DataFrame(rows, columns=["raw_name", "entity_id", "entity_name", "relation", "match_score",
                                         "since_year", "match_type", "role"])
        df["since_year"] = df["since_year"].astype("Int64")
        return df.sort_values(["raw_name", "relation"]).reset_index(drop=True)
