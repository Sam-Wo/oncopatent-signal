"""Link-prediction and forecast metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def expected_hits(pos: np.ndarray, neg: np.ndarray, ks: list[int]) -> dict:
    """Per-positive ranking against its own K negatives. Ties are broken uniformly at random, and the
    *expected* hit rate is reported (so constant scores give k/(K+1), not 0 or 1)."""
    pos = pos[:, None]
    greater = (neg > pos).sum(axis=1)
    ties = (neg == pos).sum(axis=1)
    out = {}
    for k in ks:
        out[f"hits@{k}"] = float(np.mean(np.clip(k - greater, 0, ties + 1) / (ties + 1)))
    rank = 1 + greater + ties / 2.0
    out["mrr"] = float(np.mean(1.0 / rank))
    return out


def link_metrics(scores: np.ndarray, n_pos: int, k_neg: int, neg_hard: np.ndarray, ks: list[int]) -> dict:
    """`scores` ordered as EvalSet.pairs(): P positive scores then P*K negative scores (row-major)."""
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-1e9)
    pos, neg = s[:n_pos], s[n_pos:].reshape(n_pos, k_neg)
    y = np.r_[np.ones(n_pos), np.zeros(n_pos * k_neg)]
    out = {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s))}
    for name, m in (("random", ~neg_hard), ("hard", neg_hard)):
        if m.any():
            sub = np.r_[pos, neg[:, m].ravel()]
            yy = np.r_[np.ones(n_pos), np.zeros(n_pos * int(m.sum()))]
            out[f"auc_{name}_neg"] = float(roc_auc_score(yy, sub))
    out.update(expected_hits(pos, neg, ks))
    out["n_pos"], out["neg_per_pos"] = int(n_pos), int(k_neg)
    return out


def forecast_metrics(pred: np.ndarray, realised: np.ndarray, top_frac: float = 0.1) -> dict:
    pred, realised = np.asarray(pred, float), np.asarray(realised, float)
    k = max(1, int(round(top_frac * len(pred))))
    top = np.argsort(-pred, kind="stable")[:k]
    tot = realised.sum()
    return {
        "spearman": float(spearmanr(pred, realised).statistic),
        "pearson_log1p": float(pearsonr(np.log1p(np.maximum(pred, 0)), np.log1p(realised)).statistic),
        f"top{int(top_frac * 100)}pct_capture": float(realised[top].sum() / tot) if tot else float("nan"),
        f"top{int(top_frac * 100)}pct_mean_realised": float(realised[top].mean()),
        "mean_realised": float(realised.mean()),
        "n_families": len(pred),
    }
