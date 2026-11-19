"""Map layout, clustering and nearest neighbours.

The 2D UMAP is for display only. Clusters come from HDBSCAN on a separate ~10D cosine UMAP
(min_dist=0): clustering a 2D layout inherits its tearing/compression artefacts.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def umap_embed(X: np.ndarray, n_components: int, n_neighbors: int, min_dist: float, metric: str,
               seed: int, spread: float = 1.0) -> np.ndarray:
    import umap

    n = len(X)
    nn = int(max(2, min(n_neighbors, n - 1)))
    n_components = int(min(n_components, max(2, n - 2)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "n_jobs overridden by random_state" etc.
        reducer = umap.UMAP(n_components=n_components, n_neighbors=nn, min_dist=float(min_dist), spread=float(spread),
                            metric=metric, random_state=seed, init="spectral" if n > n_components + 2 else "random")
        return reducer.fit_transform(X).astype(np.float32)


def hdbscan_labels(Z: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    mcs = int(max(2, min(min_cluster_size, len(Z) // 2)))
    ms = int(max(1, min(min_samples, mcs)))
    return HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean", copy=True).fit_predict(Z).astype(int)


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """Deterministic cluster ids: 0 = largest cluster; -1 stays noise."""
    vals, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = vals[np.lexsort((vals, -counts))]
    m = {int(o): i for i, o in enumerate(order)}
    return np.array([m.get(int(v), -1) for v in labels], dtype=int)


def top_k_neighbors(V: np.ndarray, ids: list[str], k: int = 10, chunk: int = 512) -> pd.DataFrame:
    """Top-k cosine neighbours (V must be L2-normalised), self excluded."""
    n = len(V)
    k = int(min(k, n - 1))
    fam, nb, rank, sim = [], [], [], []
    ids_arr = np.asarray(ids, dtype=object)
    for s in range(0, n, chunk):
        S = V[s:s + chunk] @ V.T
        rows = np.arange(S.shape[0])
        S[rows, s + rows] = -np.inf
        part = np.argpartition(-S, kth=k - 1, axis=1)[:, :k]
        ps = np.take_along_axis(S, part, axis=1)
        o = np.argsort(-ps, axis=1, kind="stable")
        part, ps = np.take_along_axis(part, o, axis=1), np.take_along_axis(ps, o, axis=1)
        for i in range(S.shape[0]):
            fam.extend([ids[s + i]] * k)
            nb.extend(ids_arr[part[i]].tolist())
            rank.extend(range(1, k + 1))
            sim.extend(ps[i].astype(float).tolist())
    return pd.DataFrame({"family_id": fam, "neighbor_family_id": nb, "rank": np.asarray(rank, dtype=int),
                         "similarity": np.asarray(sim, dtype=float)})


def representatives(V: np.ndarray, labels: np.ndarray, ids: list[str], n: int = 8) -> dict[int, list[str]]:
    """Families closest (cosine) to each cluster's mean direction in the full embedding space."""
    out: dict[int, list[str]] = {}
    for c in sorted(set(labels[labels >= 0].tolist())):
        idx = np.where(labels == c)[0]
        cen = V[idx].mean(axis=0)
        cen /= max(np.linalg.norm(cen), 1e-12)
        sims = V[idx] @ cen
        out[int(c)] = [ids[i] for i in idx[np.argsort(-sims, kind="stable")[:n]]]
    return out


def build_map(cfg, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(xy [n,2], cluster labels [n], info)."""
    seed = cfg.seed
    u2 = cfg.get("landscape.umap", {}) or {}
    uc = cfg.get("landscape.cluster_umap", {}) or {}
    hd = (cfg.get("landscape.hdbscan", {}) if cfg.is_synthetic else
          cfg.get("landscape.hdbscan_real") or cfg.get("landscape.hdbscan", {})) or {}
    log.info("UMAP 2D (display) on %s ...", X.shape)
    xy = umap_embed(X, 2, u2.get("n_neighbors", 30), u2.get("min_dist", 0.1), u2.get("metric", "cosine"), seed,
                    spread=u2.get("spread", 1.0))
    nc = int(uc.get("n_components", 10))
    log.info("UMAP %dD (clustering) ...", nc)
    Z = umap_embed(X, nc, uc.get("n_neighbors", 30), uc.get("min_dist", 0.0), uc.get("metric", "cosine"), seed)
    labels = relabel_by_size(hdbscan_labels(Z, hd.get("min_cluster_size", 40), hd.get("min_samples", 10)))
    info = {"cluster_space_dim": int(Z.shape[1]), "n_clusters": int(labels.max() + 1) if (labels >= 0).any() else 0,
            "noise_fraction": float((labels < 0).mean())}
    return xy, labels, info
