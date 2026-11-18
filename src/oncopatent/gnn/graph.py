"""Temporal citation graph: split at T, test-edge settings, negative sampling, heuristic baselines.

Setup (see docs/gnn.md):
- A family is *known at T* once its earliest publication date is < T (unpublished filings are invisible).
- Training graph = citation edges with citation_date < T (both endpoints are known by construction:
  a citation is dated by the citing publication, and cited families are always already published).
- Test edges = citation_date >= T, split into
    `existing`   both endpoints known at T (classic transductive temporal link prediction)
    `new_citing` the citing family is not yet known at T, the cited family is (inductive: forecast which
                 existing families future filings will cite). Most future citations are of this type.
  Edges whose cited family is unknown at T are out of scope (both endpoints new).
- Negatives for a positive (u, v): `random` = a family known at T with earlier priority than u and no
  citation link to u (at any time); `hard` = the same but in the same CPC main group as v. One fixed set,
  shared by every method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from oncopatent.embed.split import cpc_group


@dataclass
class TemporalGraph:
    ids: np.ndarray            # family ids, node order
    prio: np.ndarray           # priority date as int64 ns
    prio_year: np.ndarray      # float years
    group: np.ndarray          # CPC main group per node
    known: np.ndarray          # bool, known at T
    train: np.ndarray          # [2, E] (citing, cited) node indices, citation_date < T
    train_recent: np.ndarray   # [E] bool, training citation dated in the `recent_years` before T
    test: dict[str, np.ndarray]  # setting -> [2, E]
    all_keys: np.ndarray       # sorted int64 keys u*N+v of every citation (any date), both directions
    cutoff: pd.Timestamp

    @property
    def n(self) -> int:
        return len(self.ids)


def build_temporal_graph(fams: pd.DataFrame, cites: pd.DataFrame, cutoff: pd.Timestamp,
                         horizon_end: pd.Timestamp | None = None, recent_years: float = 3.0) -> TemporalGraph:
    ids = fams.family_id.astype(str).to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    u = pos.reindex(cites.citing_family_id.astype(str)).to_numpy()
    v = pos.reindex(cites.cited_family_id.astype(str)).to_numpy()
    ok = ~(np.isnan(u.astype(float)) | np.isnan(v.astype(float)))
    c = cites[ok]
    u, v = u[ok].astype(np.int64), v[ok].astype(np.int64)
    d = c.citation_date.to_numpy()
    known = (fams.earliest_publication_date < cutoff).to_numpy()
    tr = d < np.datetime64(cutoff)
    te = ~tr if horizon_end is None else (~tr & (d < np.datetime64(horizon_end)))
    test = {"existing": np.vstack([u[te & known[u] & known[v]], v[te & known[u] & known[v]]]),
            "new_citing": np.vstack([u[te & ~known[u] & known[v]], v[te & ~known[u] & known[v]]])}
    n = len(ids)
    keys = np.unique(np.concatenate([u * n + v, v * n + u]))
    prio = fams.priority_date.to_numpy().astype("datetime64[ns]")
    return TemporalGraph(
        ids=ids, prio=prio.astype(np.int64),
        prio_year=fams.priority_date.dt.year.to_numpy(float) + (fams.priority_date.dt.dayofyear.to_numpy(float) / 366),
        group=fams.cpc_main.map(lambda x: cpc_group(x, "main_group")).fillna("").to_numpy(),
        known=known, train=np.vstack([u[tr], v[tr]]),
        train_recent=d[tr] >= np.datetime64(cutoff - pd.Timedelta(days=int(recent_years * 365.25))),
        test=test, all_keys=keys, cutoff=cutoff)


# ---------------------------------------------------------------------------- negatives
def _split_by(keys: np.ndarray, values: np.ndarray):
    """Yield (key, values[keys == key]) for each unique key in sorted order, values kept in their
    original order. One stable sort instead of a full comparison per key."""
    if not len(keys):
        return
    uniq, inv = np.unique(keys, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    for j, k in enumerate(uniq):
        yield k, values[order[bounds[j]:bounds[j + 1]]]


class NegativeSampler:
    """Draw time-plausible negatives among `allowed` nodes: priority earlier than the citing node,
    no citation link with it (per `forbid_keys`), optionally from the same CPC group as the positive."""

    def __init__(self, g: TemporalGraph, allowed: np.ndarray, forbid_keys: np.ndarray):
        self.g = g
        self.forbid = np.sort(np.asarray(forbid_keys, np.int64))  # sorted once: membership via searchsorted
        self.pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        idx = np.flatnonzero(allowed)
        o = idx[np.argsort(g.prio[idx], kind="stable")]
        self.pools[""] = (o, g.prio[o])
        for grp, sel in _split_by(g.group[o], o):
            self.pools["g:" + grp] = (sel, g.prio[sel])

    def _forbidden(self, keys: np.ndarray) -> np.ndarray:
        f = self.forbid
        if not len(f):
            return np.zeros(len(keys), bool)
        i = np.searchsorted(f, keys)
        return f[np.minimum(i, len(f) - 1)] == keys

    def _draw_from(self, u: np.ndarray, pos: np.ndarray, pool, rng) -> np.ndarray:
        nodes, prios = pool
        n_before = np.searchsorted(prios, self.g.prio[u], side="left")
        out = np.full(len(u), -1, dtype=np.int64)
        todo = np.flatnonzero(n_before > 0)
        n = self.g.n
        for _ in range(10):
            if not len(todo):
                break
            cand = nodes[(rng.random(len(todo)) * n_before[todo]).astype(np.int64)]
            bad = (cand == pos[todo]) | (cand == u[todo]) | self._forbidden(u[todo] * n + cand)
            out[todo[~bad]] = cand[~bad]
            todo = todo[bad]
        return out

    def sample(self, u: np.ndarray, v: np.ndarray, rng, hard: bool) -> np.ndarray:
        """One negative per (u, v); -1 where none exists. Hard: same CPC group as v (fallback random)."""
        u, v = np.asarray(u, np.int64), np.asarray(v, np.int64)
        if not hard:
            return self._draw_from(u, v, self.pools[""], rng)
        out = np.full(len(u), -1, dtype=np.int64)
        for grp, m in _split_by(self.g.group[v], np.arange(len(v))):
            pool = self.pools.get("g:" + grp)
            if pool is not None:
                out[m] = self._draw_from(u[m], v[m], pool, rng)
        miss = out < 0
        if miss.any():
            out[miss] = self._draw_from(u[miss], v[miss], self.pools[""], rng)
        return out


@dataclass
class EvalSet:
    """Pairs to score: positives [P] and their negatives [P, K], plus per-negative kind."""
    pos: np.ndarray        # [2, P]
    neg: np.ndarray        # [P, K] node index of negative v'
    neg_hard: np.ndarray   # [K] bool

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """All (u, v) pairs: P positives first, then P*K negatives (row-major)."""
        u, v = self.pos
        k = self.neg.shape[1]
        return np.concatenate([u, np.repeat(u, k)]), np.concatenate([v, self.neg.reshape(-1)])


def make_eval_set(g: TemporalGraph, edges: np.ndarray, n_random: int, n_hard: int, seed: int) -> EvalSet:
    rng = np.random.default_rng(seed)
    samp = NegativeSampler(g, g.known, g.all_keys)
    u, v = edges
    cols, kinds = [], []
    for i in range(n_random + n_hard):
        hard = i >= n_random
        cols.append(samp.sample(u, v, rng, hard))
        kinds.append(hard)
    neg = np.stack(cols, axis=1) if cols else np.zeros((len(u), 0), np.int64)
    keep = (neg >= 0).all(axis=1)
    return EvalSet(pos=edges[:, keep], neg=neg[keep], neg_hard=np.array(kinds, bool))


# ---------------------------------------------------------------------------- heuristics
def undirected_adjacency(n: int, edges: np.ndarray) -> sp.csr_matrix:
    u, v = edges
    a = sp.coo_matrix((np.ones(2 * len(u)), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n)).tocsr()
    a.data[:] = 1.0  # collapse duplicates
    return a


PAIR_CHUNK = 500_000  # pairs per block for the pairwise baselines (10M eval pairs x 384 dims would need ~30 GB)


def _chunked(fn, u: np.ndarray, v: np.ndarray, chunk: int = PAIR_CHUNK) -> np.ndarray:
    if len(u) <= chunk:
        return fn(u, v)
    return np.concatenate([fn(u[i:i + chunk], v[i:i + chunk]) for i in range(0, len(u), chunk)])


def common_neighbours(a: sp.csr_matrix, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _chunked(lambda uu, vv: np.asarray(a[uu].multiply(a[vv]).sum(axis=1)).ravel(), u, v)


def adamic_adar(a: sp.csr_matrix, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    deg = np.asarray(a.sum(axis=1)).ravel()
    w = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
    return _chunked(lambda uu, vv: np.asarray(a[uu].multiply(a[vv]).multiply(w[None, :]).sum(axis=1)).ravel(), u, v)


def preferential_attachment(a: sp.csr_matrix, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(deg_u + 1)(deg_v + 1): +1 smoothing so a brand-new citing node still ranks by the cited node's degree."""
    deg = np.asarray(a.sum(axis=1)).ravel()
    return (deg[u] + 1.0) * (deg[v] + 1.0)


def cosine(x: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _chunked(lambda uu, vv: np.einsum("ij,ij->i", x[uu], x[vv]), u, v)
