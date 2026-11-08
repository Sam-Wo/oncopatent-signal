"""Held-out citation-retrieval split and leakage-free training pairs.

Split by *query family*: a fixed-seed sample of later-priority citing families is held out.
Their outgoing citations are the relevance judgements; the retrieval corpus for a query is every
family with an earlier priority date. No training pair may touch a held-out query (neither as the
citing nor the cited side), so the model never sees a query's text paired with anything.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def build_texts(fams: pd.DataFrame, fields: list[str]) -> list[str]:
    """Concatenate text fields ('. '-joined, nulls skipped), in family row order."""
    cols = [fams[f].fillna("").astype(str).str.strip() for f in fields]
    out = []
    for parts in zip(*cols, strict=True):
        out.append(". ".join(p.rstrip(".") for p in parts if p) or "(no text)")
    return out


def retrieval_split(
    fams: pd.DataFrame,
    cites: pd.DataFrame,
    holdout_fraction: float,
    pool_fraction: float,
    seed: int,
) -> list[str]:
    """Pick held-out query families.

    Eligible queries are citing families with at least one citation to an earlier-priority family
    (otherwise nothing is retrievable). The pool is the latest `pool_fraction` of them by priority
    date; `holdout_fraction` of all eligible citing families is sampled from that pool.
    """
    prio = fams.set_index("family_id")["priority_date"]
    c = cites.assign(p_citing=prio.reindex(cites.citing_family_id).values,
                     p_cited=prio.reindex(cites.cited_family_id).values)
    ok = c[c.p_cited < c.p_citing]
    eligible = (ok.drop_duplicates("citing_family_id")[["citing_family_id", "p_citing"]]
                .sort_values(["p_citing", "citing_family_id"]))
    n_elig = len(eligible)
    n_q = max(1, round(holdout_fraction * n_elig))
    n_pool = min(n_elig, max(n_q, math.ceil(pool_fraction * n_elig)))
    pool = eligible.citing_family_id.to_numpy()[n_elig - n_pool:]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=n_q, replace=False).tolist())


def relevant_sets(fams: pd.DataFrame, cites: pd.DataFrame, queries: list[str]) -> dict[str, list[str]]:
    """Outgoing citations of each query restricted to its corpus (earlier priority date)."""
    prio = fams.set_index("family_id")["priority_date"]
    q = cites[cites.citing_family_id.isin(set(queries))]
    q = q[prio.reindex(q.cited_family_id).values < prio.reindex(q.citing_family_id).values]
    return {k: sorted(v) for k, v in q.groupby("citing_family_id")["cited_family_id"]}


def training_pairs(
    cites: pd.DataFrame,
    exclude: list[str] | set[str],
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """(citing, cited) positives with no held-out query on either side and, if `cutoff` is set,
    only citations made strictly before it (leakage-safe for temporal downstream tasks)."""
    ex = set(exclude)
    p = cites[~cites.citing_family_id.isin(ex) & ~cites.cited_family_id.isin(ex)]
    if cutoff is not None:
        p = p[p.citation_date < cutoff]
    return p[["citing_family_id", "cited_family_id", "citation_date"]].reset_index(drop=True)


def assert_no_leakage(pairs: pd.DataFrame, queries: list[str] | set[str], cutoff: pd.Timestamp | None = None) -> None:
    q = set(queries)
    bad = pairs.citing_family_id.isin(q) | pairs.cited_family_id.isin(q)
    if bad.any():
        raise AssertionError(f"{int(bad.sum())} training pairs touch held-out query families")
    if cutoff is not None and (pairs.citation_date >= cutoff).any():
        raise AssertionError("training pairs contain citations on/after the cutoff")


def sample_citing(pairs: pd.DataFrame, n_families: int | None, seed: int) -> pd.DataFrame:
    """CPU dev runs: keep all pairs of a random sample of `n_families` citing families."""
    if not n_families:
        return pairs
    citing = np.sort(pairs.citing_family_id.unique())
    if len(citing) <= n_families:
        return pairs
    keep = set(np.random.default_rng(seed).choice(citing, size=n_families, replace=False).tolist())
    return pairs[pairs.citing_family_id.isin(keep)].reset_index(drop=True)


def cpc_group(code: str | None, level: str = "main_group") -> str:
    """'C07K16/2803' -> 'C07K16' (main group) or the full code (subgroup)."""
    if not code:
        return ""
    return code.split("/")[0] if level == "main_group" else code


def mine_hard_negatives(
    pairs: pd.DataFrame,
    fams: pd.DataFrame,
    cites: pd.DataFrame,
    exclude: set[str],
    seed: int,
    level: str = "main_group",
    visible_before: pd.Timestamp | None = None,
) -> list[str | None]:
    """One hard negative per pair: same CPC group as the cited family, earlier priority than the
    citing family, no citation link (either direction) with the citing family, not a held-out
    query, and (for cutoff models) published before the cutoff. Falls back to any unlinked
    earlier family when the group has no candidate; None if nothing qualifies."""
    rng = np.random.default_rng(seed)
    f = fams.set_index("family_id")
    groups = f["cpc_main"].map(lambda c: cpc_group(c, level))
    prio = pd.Series(f["priority_date"].to_numpy().astype("datetime64[ns]").astype(np.int64), index=f.index)
    allowed = np.asarray(~f.index.isin(list(exclude)))
    if visible_before is not None:
        allowed &= (f["earliest_publication_date"] < visible_before).to_numpy()
    by_group: dict[str, np.ndarray] = {}
    order = np.argsort(prio.to_numpy(), kind="stable")
    ids_sorted = f.index.to_numpy()[order]
    prio_sorted = prio.to_numpy()[order]
    allowed_sorted = allowed[order]
    grp_sorted = groups.to_numpy()[order]
    for g in np.unique(grp_sorted):
        by_group[g] = np.flatnonzero((grp_sorted == g) & allowed_sorted)
    all_idx = np.flatnonzero(allowed_sorted)
    linked: dict[str, set[str]] = {}
    for a, b in zip(cites.citing_family_id, cites.cited_family_id, strict=True):
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)

    out: list[str | None] = []
    for a, p in zip(pairs.citing_family_id, pairs.cited_family_id, strict=True):
        n_before = np.searchsorted(prio_sorted, prio[a], side="left")
        bad = linked.get(a, set()) | {a, p}
        choice = None
        for pool in (by_group.get(groups[p], np.array([], int)), all_idx):
            pool = pool[pool < n_before]
            if not len(pool):
                continue
            for _ in range(8):
                cand = ids_sorted[pool[rng.integers(len(pool))]]
                if cand not in bad:
                    choice = cand
                    break
            if choice is not None:
                break
        out.append(choice)
    return out
