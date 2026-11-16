"""Linking engine: patent families x development records -> scored candidate links.

Pipeline
--------
1. ``family_features``  - targets / modality / drug codes per family (``extractions.parquet`` when
   present, else ``oncopatent.textmatch``) and resolved assignee entities.
2. ``records_frame``    - trials + SEC filings in one frame, with sponsor-side parties resolved to
   entities and records grouped into *programs* (records sharing a development code or a distinctive
   intervention name, union-find). A program's first record date anchors time plausibility, so a
   Phase 3 trial nine years after priority still looks plausible when the program's Phase 1 started
   three years after priority.
3. ``generate_candidates`` - blocking through three inverted indexes, never a cross join:
   affiliated entity -> families, development code -> families, (target, modality) -> families;
   then the time gate ``0 < record_date - priority_date <= link.max_trial_lag_years``.
4. ``score_candidates`` - five component scores in [0, 1] and a logistic confidence
   ``sigmoid(bias + sum_i w_i * s_i)``.

Component scores (0.5 = unknown, i.e. one side has no extracted value)
----------------------------------------------------------------------
* assignee  - best path between any family assignee and any record party: relation weight
              (``link.relation_weights``: self 1, subsidiary/acquired .95, licensee .9; edges with a
              since_year only on/after that year) x name-match score (alias 1, core .97, fuzzy ratio)
              x collaborator discount (``relation_weights.collaborator`` when
              the party is a collaborator / deal counterparty rather than the lead sponsor).
* target    - 1 if the family's primary target is among the record's targets, .7 any overlap, 0 none.
* modality  - 1 equal, partial credit for related modalities (ADC~mAb, CAR-T~cell therapy, ...), 0 else.
* drug_code - 1 shared development code (the "drug-code bridge": counts even when sponsors differ),
              .5 when a distinctive intervention name (INN) occurs in the family text, else 0.
* time      - lag prior on the program lag (program first record - priority): a log-normal kernel
              (median ``time_prior.median_years``) plus a follow-on component around 0 for patents
              filed while the program is already running.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from oncopatent.link.entities import EntityResolver
from oncopatent.link.sources import code_key
from oncopatent.textmatch import find_drug_codes, find_modality, find_targets

log = logging.getLogger(__name__)

COMPONENTS = ["assignee", "target", "modality", "drug_code", "time"]
SCORE_COLS = [f"{c}_score" for c in COMPONENTS]
CANDIDATE_COLUMNS = ["family_id", "source", "record_id", "record_date", "sponsor", "assignee_score", "target_score",
                     "modality_score", "drug_code_score", "time_score", "confidence", "lag_years", "is_interventional",
                     "phase"]
EXTRA_COLUMNS = ["relation", "via", "program_key", "program_lag_years", "assignee_entity", "sponsor_entity"]

MODALITY_SIMILARITY = {
    frozenset({"adc", "mab"}): 0.3, frozenset({"bispecific", "mab"}): 0.4, frozenset({"car_t", "cell_therapy"}): 0.6,
    frozenset({"radioligand", "small_molecule"}): 0.2, frozenset({"rna", "other"}): 0.2,
    frozenset({"vaccine", "cell_therapy"}): 0.2, frozenset({"adc", "bispecific"}): 0.2,
}
EFFECTOR_TARGETS = {"CD3E"}
GENERIC_NAME_PARTS = ("product", "placebo", "drug", "standard", "control", "vehicle", "matching", "therapy",
                      "regimen", "treatment", "chemotherap", "procedure", "analysis", "questionnaire", "sample")
# intervention names that are comparators / generic and must not act as a drug-name bridge or program key
NAME_STOPLIST = {
    "placebo", "chemotherapy", "standard", "standardofcare", "physicianschoice", "bestsupportivecare", "saline",
    "docetaxel", "paclitaxel", "carboplatin", "cisplatin", "oxaliplatin", "gemcitabine", "pemetrexed", "capecitabine",
    "fluorouracil", "irinotecan", "doxorubicin", "cyclophosphamide", "dexamethasone", "prednisone", "lenalidomide",
    "bortezomib", "rituximab", "trastuzumab", "pertuzumab", "bevacizumab", "cetuximab", "pembrolizumab", "nivolumab",
    "atezolizumab", "durvalumab", "ipilimumab", "eribulin", "vinorelbine", "etoposide", "temozolomide", "letrozole",
    "fulvestrant", "anastrozole", "tamoxifen", "enzalutamide", "abiraterone", "leucovorin", "radiotherapy",
    "radiation", "surgery", "observation", "investigationalproduct", "studydrug", "biopsy", "imaging",
}


# ----------------------------------------------------------------------------- helpers
def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple, np.ndarray)):
        return [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return [v]


def name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def distinctive_names(names) -> list[str]:
    """Intervention names usable as a bridge / program key: INN-like (letters, >= 7 chars), no codes,
    not a generic comparator."""
    out = []
    for n in _as_list(names):
        n = re.sub(r"\(.*?\)", "", str(n)).strip()
        if find_drug_codes(n.upper()) or re.search(r"\d", n):
            continue
        k = name_key(n)
        first = name_key(n.split()[0]) if n.split() else ""
        if len(k) < 7 or k in NAME_STOPLIST or first in NAME_STOPLIST or any(g in k for g in GENERIC_NAME_PARTS):
            continue
        out.append(k)
    return list(dict.fromkeys(out))


def time_prior(lag_years: np.ndarray, median_years: float = 2.5, sigma: float = 0.7, followon_weight: float = 0.6,
               followon_scale_years: float = 3.0) -> np.ndarray:
    """Plausibility of a program lag (years from priority date to the program's first record).
    Log-normal kernel (=1 at the median) for programs starting after priority, plus a follow-on
    component peaking at 0 for patents filed while the program already runs."""
    lag = np.asarray(lag_years, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        main = np.where(lag > 0, np.exp(-np.log(np.clip(lag, 1e-6, None) / median_years) ** 2 / (2 * sigma ** 2)), 0.0)
    follow = followon_weight * np.exp(-np.abs(lag) / followon_scale_years)
    return np.clip(np.maximum(main, follow), 0.0, 1.0)


def time_prior_from_cfg(lag_years, tp: dict | None) -> np.ndarray:
    """Hand-set parametric prior, or a learned piecewise-constant prior when ``tp`` carries
    ``bins`` (edges, years) and ``values`` (one per bin, in [0, 1])."""
    tp = tp or {}
    lag = np.asarray(lag_years, dtype=float)
    if tp.get("bins") is not None and tp.get("values") is not None:
        edges = np.asarray(tp["bins"], dtype=float)
        vals = np.asarray(tp["values"], dtype=float)
        idx = np.clip(np.searchsorted(edges, lag, side="right") - 1, 0, len(vals) - 1)
        return vals[idx]
    return time_prior(lag, median_years=float(tp.get("median_years", 2.5)), sigma=float(tp.get("sigma", 0.7)),
                      followon_weight=float(tp.get("followon_weight", 0.6)),
                      followon_scale_years=float(tp.get("followon_scale_years", 3.0)))


def fit_lag_prior(program_lag: np.ndarray, y: np.ndarray, edges=None, pseudo: float = 2.0) -> dict:
    """Empirical P(true link | program-lag bin), smoothed towards the global rate and scaled to max 1."""
    edges = np.asarray(edges if edges is not None else [-12, -4, -2, -1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 12],
                       dtype=float)
    lag = np.asarray(program_lag, dtype=float)
    y = np.asarray(y, dtype=float)
    base = y.mean() if len(y) else 0.0
    idx = np.clip(np.searchsorted(edges, lag, side="right") - 1, 0, len(edges) - 2)
    vals = []
    for b in range(len(edges) - 1):
        m = idx == b
        vals.append((y[m].sum() + pseudo * base) / (m.sum() + pseudo))
    vals = np.asarray(vals)
    vals = vals / vals.max() if vals.max() > 0 else vals
    return {"bins": [float(e) for e in edges[:-1]], "values": [round(float(v), 4) for v in vals]}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def confidence(scores: pd.DataFrame, weights: dict) -> np.ndarray:
    z = float(weights.get("bias", 0.0)) + sum(float(weights.get(c, 0.0)) * scores[f"{c}_score"].to_numpy(float)
                                              for c in COMPONENTS)
    return sigmoid(z)


class _UnionFind:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


# ----------------------------------------------------------------------------- families
def _tokens(texts: pd.Series, vocab: set | None, chunk: int = 20_000) -> list[frozenset]:
    """Token sets for the intervention-name bridge, ``chunk`` texts at a time. With ``vocab`` only tokens
    in it are kept (the record names), which keeps memory flat on large corpora."""
    out: list[frozenset] = []
    for a in range(0, len(texts), chunk):
        words = texts.iloc[a:a + chunk].str.lower().str.findall(r"[a-z][a-z0-9\-]{5,}")
        if vocab is None:
            out.extend(frozenset(name_key(w) for w in ws) for ws in words)
        else:
            out.extend(frozenset(k for k in (name_key(w) for w in set(ws)) if k in vocab) for ws in words)
    return out


def family_features(fams: pd.DataFrame, extractions: pd.DataFrame | None, resolver: EntityResolver,
                    token_vocab: set | None = None, reassignments: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per family: priority_date, assignee entities (+ match scores), later owners from recorded
    transfers (entity, match score, since year), targets, primary target, modality, development-code keys,
    and a token set of the text for the intervention-name bridge (restricted to ``token_vocab`` when
    given: tokens are only ever compared with record names)."""
    f = fams[["family_id", "priority_date", "assignees", "title", "abstract", "claims"]].copy()
    f["assignees"] = f["assignees"].apply(_as_list)
    texts = (f["title"].fillna("") + " . " + f["abstract"].fillna("") + " . " + f["claims"].fillna(""))
    f = f.drop(columns=["abstract", "claims"]).assign(abstract=None, claims=None)
    if extractions is not None and len(extractions):
        ex = extractions.set_index("family_id")
        f["targets"] = f["family_id"].map(ex["targets"]).apply(_as_list)
        f["modality"] = f["family_id"].map(ex["modality"])
        codes = f["family_id"].map(ex["drug_codes"]).apply(_as_list)
        f["feature_source"] = "extractions"
    else:
        f["targets"] = texts.apply(find_targets)
        f["modality"] = texts.apply(lambda t: find_modality(t)[0])
        codes = texts.apply(find_drug_codes)
        f["feature_source"] = "textmatch"
    # primary target: first target named in the title, else the first target overall; effector arms
    # (CD3 of a T-cell engager, the CD3-zeta domain of a CAR) are never the tumour target if another exists
    title_t = f["title"].fillna("").apply(find_targets)

    def primary(tt, ts):
        ts = [t for t in ts if t not in EFFECTOR_TARGETS] or list(ts)
        return next((t for t in tt if t in ts), ts[0] if ts else None)

    f["primary_target"] = [primary(tt, ts) for tt, ts in zip(title_t, f["targets"])]
    f["targets"] = [list(dict.fromkeys(([p] if p else []) + list(ts))) for p, ts in zip(f["primary_target"], f["targets"])]
    f["modality"] = f["modality"].where(f["modality"].notna() & (f["modality"] != ""), None)
    f["code_keys"] = codes.apply(lambda cs: list(dict.fromkeys(code_key(c) for c in cs if code_key(c))))
    f["tokens"] = _tokens(texts, token_vocab)
    del texts
    res = resolver.resolve_all([a for lst in f["assignees"] for a in lst])
    f["assignee_entities"] = f["assignees"].apply(
        lambda lst: tuple(dict.fromkeys((res[a].entity_id, res[a].match_score) for a in lst if a in res)))
    f["later_owners"] = later_owners(f, reassignments, resolver)
    return f.drop(columns=["title", "abstract", "claims"])


def later_owners(f: pd.DataFrame, reassignments: pd.DataFrame | None, resolver: EntityResolver) -> list[tuple]:
    """Per family: ((entity, match score, since year), ...) for recorded transfers to an owner that is
    not already a front-page assignee (earliest transfer year per entity)."""
    empty = [()] * len(f)
    if reassignments is None or not len(reassignments):
        return empty
    ra = reassignments[reassignments["family_id"].isin(set(f["family_id"]))]
    if ra.empty:
        return empty
    res = resolver.resolve_all(ra["new_owner"])
    by_fam: dict = defaultdict(dict)
    for fid, name, y in zip(ra["family_id"], ra["new_owner"], ra["since_year"]):
        r = res.get(str(name).strip())
        if r is None or pd.isna(y):
            continue
        cur = by_fam[fid].get(r.entity_id)
        if cur is None or int(y) < cur[1]:
            by_fam[fid][r.entity_id] = (r.match_score, int(y))
    out = []
    for fid, ents in zip(f["family_id"], f["assignee_entities"]):
        own = {e for e, _ in ents}
        lo = by_fam.get(fid, {})
        out.append(tuple(sorted((e, ms, y) for e, (ms, y) in lo.items() if e not in own)))
    return out


def party_entities(row_assignees, row_later=()) -> list[tuple]:
    """Front-page assignees (always parties) + later owners (parties from their transfer year on)."""
    return [(e, ms, None) for e, ms in row_assignees] + [tuple(x) for x in (row_later or ())]


# ----------------------------------------------------------------------------- records
def records_frame(trials: pd.DataFrame | None, sec: pd.DataFrame | None, resolver: EntityResolver,
                  max_program_key_df: int = 60) -> pd.DataFrame:
    """Trials + SEC filings as one frame with resolved parties and program grouping."""
    parts = []
    if trials is not None and len(trials):
        t = trials
        rec_date = t["start_date"].fillna(t["first_post_date"])
        parts.append(pd.DataFrame({
            "source": "ctgov", "record_id": t["nct_id"], "record_date": rec_date, "sponsor": t["sponsor"],
            "others": t["collaborators"].apply(_as_list), "targets": t["targets"].apply(_as_list),
            "modality": t["modality"], "codes": t["drug_codes"].apply(_as_list),
            "names": (t["intervention_names"] if "intervention_names" in t else t["interventions"]).apply(distinctive_names),
            "lead_codes": (t["lead_codes"] if "lead_codes" in t else t["drug_codes"]).apply(_as_list),
            "lead_names": (t["lead_names"] if "lead_names" in t else t["interventions"]).apply(distinctive_names),
            "is_interventional": t["study_type"].fillna("").str.upper().eq("INTERVENTIONAL"),
            "phase": t["phases"].apply(lambda p: "/".join(_as_list(p)) or None),
        }))
    if sec is not None and len(sec):
        s = sec
        parts.append(pd.DataFrame({
            "source": "sec", "record_id": s["accession_no"], "record_date": s["filed_date"], "sponsor": s["company_name"],
            "others": (s["counterparties"] if "counterparties" in s else pd.Series([[]] * len(s), index=s.index)).apply(_as_list),
            "targets": s["targets"].apply(_as_list), "modality": s["modality"], "codes": s["drug_codes"].apply(_as_list),
            "names": [[] for _ in range(len(s))], "lead_codes": s["drug_codes"].apply(_as_list),
            "lead_names": [[] for _ in range(len(s))], "is_interventional": False, "phase": None,
        }))
    if not parts:
        return pd.DataFrame(columns=["source", "record_id", "record_date"])
    r = pd.concat(parts, ignore_index=True)
    r["record_date"] = pd.to_datetime(r["record_date"])
    r = r[r["record_date"].notna() & r["record_id"].notna()].reset_index(drop=True)
    for col in ("codes", "lead_codes"):
        r[col] = r[col].apply(lambda cs: list(dict.fromkeys(code_key(c) for c in cs if code_key(c))))
    res = resolver.resolve_all(list(r["sponsor"].dropna()) + [o for lst in r["others"] for o in lst])

    def parties(row) -> tuple:
        out = []
        if row.sponsor and row.sponsor in res:
            out.append((res[row.sponsor].entity_id, res[row.sponsor].match_score, True))
        for o in row.others:
            if o in res:
                out.append((res[o].entity_id, res[o].match_score, False))
        return tuple(dict.fromkeys(out))

    r["parties"] = [parties(row) for row in r.itertuples()]
    r["sponsor_entity"] = [p[0][0] if p and p[0][2] else None for p in r["parties"]]
    # ---- program grouping: union records sharing a development code of their *lead* intervention
    # (globally: a licensee keeps the licensor's code) or a distinctive lead-intervention name within the
    # same sponsor entity (INNs can collide across companies in noisy text). Only the lead intervention's
    # own aliases (name, otherNames, study-id code) are keys - combination partners never union, which
    # would chain unrelated programs together. Very frequent keys (comparators) are skipped.
    def keys(cs, ns, se):
        return list(cs) + [f"n:{se}:{n}" for n in ns]

    key_df: dict[str, int] = defaultdict(int)
    for cs, ns, se in zip(r["lead_codes"], r["lead_names"], r["sponsor_entity"]):
        for k in set(keys(cs, ns, se)):
            key_df[k] += 1
    uf = _UnionFind()
    for i, (cs, ns, se) in enumerate(zip(r["lead_codes"], r["lead_names"], r["sponsor_entity"])):
        uf.find(("r", i))
        for k in keys(cs, ns, se):
            if key_df[k] <= max_program_key_df:
                uf.union(("r", i), ("k", k))
    roots = [uf.find(("r", i)) for i in range(len(r))]
    # readable key: the most frequent code/name in the component
    comp_label: dict = {}
    for root, cs, ns in zip(roots, r["lead_codes"], r["lead_names"]):
        for k in list(cs) + list(ns):
            comp_label.setdefault(root, defaultdict(int))[k] += 1
    r["program_key"] = [max(comp_label[x], key=comp_label[x].get) if x in comp_label else f"rec:{rid}"
                        for x, rid in zip(roots, r["record_id"])]
    r["_root"] = [str(x) for x in roots]
    r["program_first_date"] = r.groupby("_root")["record_date"].transform("min")
    return r.drop(columns=["_root"])


# ----------------------------------------------------------------------------- candidates
def _explode_index(df: pd.DataFrame, id_col: str, list_col: str, key_name: str) -> pd.DataFrame:
    x = df[[id_col, list_col]].explode(list_col).dropna()
    return x.rename(columns={list_col: key_name})


def generate_candidates(fam: pd.DataFrame, rec: pd.DataFrame, resolver: EntityResolver, max_lag_years: float,
                        use_target_modality: bool = True) -> pd.DataFrame:
    """Blocked candidate pairs (family_id, record row index) with the blocking reason(s)."""
    # 1) affiliation: every entity reachable from the family's assignees (dates ignored here)
    closure_cache: dict[str, list[str]] = {}

    def aff(eids) -> list[str]:
        out = set()
        for eid, *_ in eids:
            if eid not in closure_cache:
                closure_cache[eid] = list(resolver.closure(eid, None))
            out.update(closure_cache[eid])
        return list(out)

    lo = fam["later_owners"] if "later_owners" in fam else pd.Series([()] * len(fam), index=fam.index)
    fe = pd.DataFrame({"family_id": fam["family_id"],
                       "ent": [aff(tuple(a) + tuple(b)) for a, b in zip(fam["assignee_entities"], lo)]})
    fe = _explode_index(fe, "family_id", "ent", "ent")
    re_ = pd.DataFrame({"rix": rec.index, "ent": rec["parties"].apply(lambda ps: [p[0] for p in ps])})
    re_ = _explode_index(re_, "rix", "ent", "ent")
    by_ent = fe.merge(re_, on="ent")[["family_id", "rix"]].assign(via="sponsor")
    # 2) drug-code bridge
    fc = _explode_index(fam, "family_id", "code_keys", "code")
    rc = _explode_index(rec.assign(rix=rec.index), "rix", "codes", "code")
    by_code = fc.merge(rc, on="code")[["family_id", "rix"]].assign(via="code")
    # 2b) intervention-name bridge (INN in the family text) - token lookup, no cross join
    tok_index: dict[str, list[str]] = defaultdict(list)
    names_needed = {n for ns in rec["names"] for n in ns}
    if names_needed:
        for fid, toks in zip(fam["family_id"], fam["tokens"]):
            for t in toks & names_needed:
                tok_index[t].append(fid)
    by_name = pd.DataFrame([(fid, rix) for rix, ns in zip(rec.index, rec["names"]) for n in ns for fid in tok_index.get(n, [])],
                           columns=["family_id", "rix"]).assign(via="name")
    parts = [by_ent, by_code, by_name]
    # 3) target + modality
    if use_target_modality:
        ft = fam[fam["modality"].notna()][["family_id", "targets", "modality"]].explode("targets").dropna()
        ft["tm"] = ft["targets"] + "|" + ft["modality"]
        rt = rec[rec["modality"].notna()].assign(rix=lambda d: d.index)[["rix", "targets", "modality"]].explode("targets").dropna()
        rt["tm"] = rt["targets"] + "|" + rt["modality"]
        parts.append(ft[["family_id", "tm"]].merge(rt[["rix", "tm"]], on="tm")[["family_id", "rix"]].assign(via="target_modality"))
    n_blocked = {"sponsor": len(by_ent), "code": len(by_code), "name": len(by_name),
                 "target_modality": len(parts[3]) if use_target_modality else 0}
    # time gate per block before aggregation (large corpora: most blocked pairs fail it)
    prio_of = fam.set_index("family_id")["priority_date"]
    rdate = rec["record_date"]
    gated = []
    for p in parts:
        if p.empty:
            continue
        lag = (rdate.loc[p["rix"]].to_numpy() - p["family_id"].map(prio_of).to_numpy()) / np.timedelta64(1, "D") / 365.25
        ok = (lag > 0) & (lag <= max_lag_years)
        gated.append(p.loc[ok].assign(lag_years=lag[ok]))
    if not gated or all(g.empty for g in gated):
        return pd.DataFrame(columns=["family_id", "rix", "via", "lag_years"])
    pairs = pd.concat(gated, ignore_index=True)
    # via = "+".join(sorted(set(reasons))), via a bitmask (fast on tens of millions of pairs)
    names = sorted(pairs["via"].unique())
    bit = {v: 1 << i for i, v in enumerate(names)}
    pairs["_b"] = pairs["via"].map(bit).astype("int64")
    pairs = pairs.drop_duplicates(["family_id", "rix", "_b"])
    agg = pairs.groupby(["family_id", "rix"], sort=False).agg(_b=("_b", "sum"), lag_years=("lag_years", "first")).reset_index()
    label = {m: "+".join(v for v in names if m & bit[v]) for m in agg["_b"].unique()}
    agg["via"] = agg["_b"].map(label)
    log.info("candidates: %s blocked pairs -> %d after time gate", n_blocked, len(agg))
    return agg[["family_id", "rix", "via", "lag_years"]]


# ----------------------------------------------------------------------------- scoring
def _target_score(fam_t: list, primary, rec_t: list) -> float:
    if not fam_t or not rec_t:
        return 0.5
    if primary is not None and primary in rec_t:
        return 1.0
    return 0.7 if set(fam_t) & set(rec_t) else 0.0


def _modality_score(fm, rm) -> float:
    if not fm or not rm:
        return 0.5
    if fm == rm:
        return 1.0
    return MODALITY_SIMILARITY.get(frozenset({fm, rm}), 0.0)


def score_candidates(pairs: pd.DataFrame, fam: pd.DataFrame, rec: pd.DataFrame, resolver: EntityResolver,
                     link_cfg: dict, weights: dict | None = None) -> pd.DataFrame:
    """Component scores + confidence for every candidate pair (link_candidates contract + extras)."""
    rw = link_cfg.get("relation_weights", {}) or {}
    collab_w = float(rw.get("collaborator", 0.7))
    tp = link_cfg.get("time_prior", {}) or {}
    fam_i = fam.set_index("family_id")
    F = fam_i.loc[pairs["family_id"]]
    R = rec.loc[pairs["rix"]]
    years = R["record_date"].dt.year.to_numpy()
    # CT.gov shows the *current* lead sponsor (an acquirer appears on trials run before the deal).
    # Optionally evaluate affiliations of CT.gov sponsors at this year instead of the record year.
    cur = link_cfg.get("ctgov_sponsor_current_year")
    if cur:
        years = np.where(R["source"].to_numpy() == "ctgov", int(cur), years)

    assigned_w = float(rw.get("assigned", 0.95))
    lo = F["later_owners"].to_numpy() if "later_owners" in F else [()] * len(F)
    memo: dict = {}
    a_scores, relations, a_ents, s_ents = [], [], [], []
    for fe, fl, parties, y in zip(F["assignee_entities"].to_numpy(), lo, R["parties"].to_numpy(), years):
        key = (fe, fl, parties, int(y))
        if key not in memo:
            best = (0.0, "none", None, None)
            for eid, ms, since in party_entities(fe, fl):
                if since is not None and int(y) < since:
                    continue  # transferred after the record: not yet this owner's program
                for pid, ps, is_lead in parties:
                    rel, w = resolver.affiliation(eid, pid, int(y))
                    if w <= 0:
                        continue
                    if since is not None:
                        w *= assigned_w
                        rel = "assigned" if rel == "self" else f"assigned+{rel}"
                    s = w * ms * ps * (1.0 if is_lead else collab_w)
                    r_lbl = rel if is_lead else ("collaborator" if rel == "self" else f"collaborator+{rel}")
                    if s > best[0]:
                        best = (s, r_lbl, eid, pid)
            memo[key] = best
        s, rel, ae, se = memo[key]
        a_scores.append(s)
        relations.append(rel)
        a_ents.append(ae)
        s_ents.append(se)

    t_scores = [_target_score(ft, pt, rt) for ft, pt, rt in zip(F["targets"], F["primary_target"], R["targets"])]
    m_scores = [_modality_score(fm, rm) for fm, rm in zip(F["modality"], R["modality"])]
    d_scores = []
    for fc, toks, rc, rn in zip(F["code_keys"], F["tokens"], R["codes"], R["names"]):
        if set(fc) & set(rc):
            d_scores.append(1.0)
        elif rn and any(n in toks for n in rn):
            d_scores.append(0.5)
        else:
            d_scores.append(0.0)
    prog_lag = ((R["program_first_date"].to_numpy() - F["priority_date"].to_numpy()) / np.timedelta64(1, "D") / 365.25)
    t_time = time_prior_from_cfg(prog_lag, tp)
    out = pd.DataFrame({
        "family_id": pairs["family_id"].to_numpy(), "source": R["source"].to_numpy(), "record_id": R["record_id"].to_numpy(),
        "record_date": R["record_date"].to_numpy(), "sponsor": R["sponsor"].to_numpy(),
        "assignee_score": np.round(a_scores, 4), "target_score": t_scores, "modality_score": m_scores,
        "drug_code_score": d_scores, "time_score": np.round(t_time, 4),
        "lag_years": np.round(pairs["lag_years"].to_numpy(float), 3),
        "is_interventional": R["is_interventional"].astype(bool).to_numpy(), "phase": R["phase"].to_numpy(),
        "relation": relations, "via": pairs["via"].to_numpy(), "program_key": R["program_key"].to_numpy(),
        "program_lag_years": np.round(prog_lag.astype(float), 3), "assignee_entity": a_ents, "sponsor_entity": s_ents,
    })
    out["confidence"] = np.round(confidence(out, weights or link_cfg["weights"]), 5)
    return out[CANDIDATE_COLUMNS + EXTRA_COLUMNS]


def rescore(cands: pd.DataFrame, weights: dict) -> pd.DataFrame:
    out = cands.copy()
    out["confidence"] = np.round(confidence(out, weights), 5)
    return out


def drop_common_names(fam: pd.DataFrame, rec: pd.DataFrame, max_families: int | None) -> tuple[pd.DataFrame, dict]:
    """Intervention-name bridge: drop record names found in the text of more than ``max_families``
    families. At corpus scale a name that common is a comparator, combination partner, standard of
    care or procedure ("cytarabine", "biopsy"), not the patent's own program. Applied to ``rec["names"]``
    before blocking, so blocking and scoring see the same names. Returns (records, {name: family count})."""
    if not max_families or "tokens" not in fam or rec.empty:
        return rec, {}
    df: dict[str, int] = defaultdict(int)
    for toks in fam["tokens"]:
        for t in toks:
            df[t] += 1
    common = {n: c for n, c in df.items() if c > int(max_families)}
    if common:
        rec = rec.copy()
        rec["names"] = rec["names"].apply(lambda ns: [n for n in ns if n not in common])
    return rec, common


def party_evidence(cands: pd.DataFrame) -> pd.Series:
    """A link needs a party: the record's sponsor/collaborator is affiliated with an assignee, or the
    record names the family's own development code (the drug-code bridge, which holds across sponsors).
    Without it, target + modality + timing alone link a patent to every same-target trial in the world."""
    return (cands["assignee_score"].astype(float) > 0) | (cands["drug_code_score"].astype(float) >= 1.0)


def program_evidence(cands: pd.DataFrame) -> pd.Series:
    """A link names the program, not just the company: party match plus a target match (any overlap of
    known targets, score >= 0.7) or a code / intervention-name match - or an exact development-code
    match on its own. Same sponsor with an unknown target is not enough: a sponsor running hundreds of
    trials would otherwise link every one of its patents to every one of its trials."""
    a = cands["assignee_score"].astype(float) > 0
    t = cands["target_score"].astype(float) >= 0.7
    d = cands["drug_code_score"].astype(float)
    return (a & (t | (d > 0))) | (d >= 1.0)


def evidence_mask(cands: pd.DataFrame, link_cfg: dict) -> pd.Series:
    """``require_party_match`` / ``require_program_evidence`` gates (all True when both are off)."""
    keep = pd.Series(True, index=cands.index)
    if link_cfg.get("require_party_match"):
        keep &= party_evidence(cands)
    if link_cfg.get("require_program_evidence"):
        keep &= program_evidence(cands)
    return keep


def link_mask(cands: pd.DataFrame, link_cfg: dict) -> pd.Series:
    """Candidates that become links: confidence >= ``min_confidence``, the per-program cap and the
    evidence gates."""
    keep = (cands["confidence"].astype(float) >= float(link_cfg.get("min_confidence", 0.5))) & \
        cap_per_program(cands, link_cfg.get("max_families_per_program"))
    return keep & evidence_mask(cands, link_cfg)


def cap_per_program(cands: pd.DataFrame, k: int | None) -> pd.Series:
    """Boolean mask keeping, per (record program, source), the top-k families by confidence (code matches always kept)."""
    if not k:
        return pd.Series(True, index=cands.index)
    rank = cands.groupby(["program_key", "source", "record_id"])["confidence"].rank(method="min", ascending=False)
    return (rank <= k) | (cands["drug_code_score"] >= 1.0)


# ----------------------------------------------------------------------------- learned weights
def fit_weights(cands: pd.DataFrame, y: np.ndarray, C: float = 1.0) -> dict:
    """Logistic regression of the truth label on the five component scores -> weights dict."""
    from sklearn.linear_model import LogisticRegression

    X = cands[SCORE_COLS].to_numpy(float)
    lr = LogisticRegression(C=C, max_iter=2000)
    lr.fit(X, y)
    w = {c: round(float(b), 4) for c, b in zip(COMPONENTS, lr.coef_[0])}
    w["bias"] = round(float(lr.intercept_[0]), 4)
    return w


def link_records(fams: pd.DataFrame, extractions: pd.DataFrame | None, trials: pd.DataFrame | None,
                 sec: pd.DataFrame | None, resolver: EntityResolver, link_cfg: dict,
                 weights: dict | None = None, reassignments: pd.DataFrame | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """End-to-end: returns (scored candidates, family features, records)."""
    fam = family_features(fams, extractions, resolver, reassignments=reassignments)
    rec = records_frame(trials, sec, resolver)
    rec, _ = drop_common_names(fam, rec, link_cfg.get("name_bridge_max_families"))
    pairs = generate_candidates(fam, rec, resolver, float(link_cfg.get("max_trial_lag_years", 12)),
                                bool(link_cfg.get("use_target_modality_block", True)))
    cands = score_candidates(pairs, fam, rec, resolver, link_cfg, weights)
    return cands, fam, rec
