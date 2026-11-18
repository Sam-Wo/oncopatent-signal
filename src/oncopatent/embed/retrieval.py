"""Citation-retrieval metrics: recall@k and MRR over a time-respecting corpus."""

from __future__ import annotations

import numpy as np


def masked_scores(sim: np.ndarray, query_idx: np.ndarray, prio: np.ndarray) -> np.ndarray:
    """Mask every corpus item whose priority date is not strictly earlier than the query's
    (this also removes the query itself). `sim` is [n_queries, n_families]."""
    s = np.asarray(sim, dtype=np.float64).copy()
    valid = prio[None, :] < prio[query_idx][:, None]
    s[~valid] = -np.inf
    return s


def relevant_ranks(scores: np.ndarray, relevant: list[np.ndarray]) -> list[np.ndarray]:
    """1-based rank of each relevant item (ties broken pessimistically)."""
    out = []
    for row, rel in zip(scores, relevant, strict=True):
        rel = np.asarray(rel, dtype=int)
        if not len(rel):
            out.append(np.array([], dtype=int))
            continue
        out.append((row[None, :] >= row[rel][:, None]).sum(axis=1))
    return out


def retrieval_metrics(scores: np.ndarray, relevant: list[np.ndarray], ks: list[int]) -> dict:
    """Mean recall@k (|relevant in top-k| / |relevant|) and MRR (1 / rank of first relevant)."""
    return metrics_from_ranks(relevant_ranks(scores, relevant), ks)


def metrics_from_ranks(ranks: list[np.ndarray], ks: list[int]) -> dict:
    """`retrieval_metrics` from per-query relevant ranks (lets callers score queries in chunks)."""
    keep = [r for r in ranks if len(r)]
    out: dict = {f"recall@{k}": float(np.mean([(r <= k).mean() for r in keep])) for k in ks}
    out["mrr"] = float(np.mean([1.0 / r.min() for r in keep]))
    out["n_queries"] = len(keep)
    out["n_relevant"] = int(sum(len(r) for r in keep))
    return out


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)
