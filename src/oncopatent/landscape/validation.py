"""Evaluation against the synthetic world's planted truth (never used by production logic).

- Emergence: each cluster's dominant *true* topic (true_targets[0], true_modality) from
  ``truth_families.parquet``; its true growth is the same estimator applied to the generating
  intensity in ``topic_intensity.parquet`` over the same analysis years. We report the Spearman
  correlation of estimated vs true growth, precision@10 against the planted BREAKOUTS, and where
  the planted DECLINES land.
- White space: ranks of the planted LIT_BOOMS targets in the white-space table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _auc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    pos, neg = scores[positive], scores[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def true_topic_growth(intensity: pd.DataFrame, years: list[int], n_recent: int, method: str) -> pd.Series:
    """Growth of the generating intensity per (target, modality) over the analysis years."""
    sub = intensity[intensity["year"].isin(years)]
    out = {}
    for (t, m), g in sub.groupby(["target", "modality"]):
        g = g.sort_values("year")
        y = np.log(np.maximum(g["intensity"].to_numpy(dtype=float), 1e-12))
        x = g["year"].to_numpy(dtype=float)
        if method == "window_ratio":
            last = max(years)
            r = g.loc[g["year"] > last - n_recent, "intensity"].sum()
            p = g.loc[g["year"] <= last - n_recent, "intensity"].sum()
            out[(t, m)] = float(np.log(r / p) / n_recent) if p > 0 and r > 0 else np.nan
        else:
            out[(t, m)] = float(np.polyfit(x - x.mean(), y, 1)[0]) if len(x) > 1 else np.nan
    return pd.Series(out)


def dominant_true_topics(cluster_ids: pd.Series, truth: pd.DataFrame) -> pd.DataFrame:
    """cluster_id, true_target, true_modality, purity (share of members with that topic)."""
    t = truth[["family_id", "true_targets", "true_modality"]].copy()
    t["true_target"] = t["true_targets"].map(lambda v: (list(v) or [None])[0] if v is not None else None)
    df = pd.DataFrame({"family_id": cluster_ids.index.astype(str), "cluster_id": cluster_ids.to_numpy()})
    df = df.merge(t[["family_id", "true_target", "true_modality"]], on="family_id", how="left")
    df = df[df["cluster_id"] >= 0]
    rows = []
    for c, g in df.groupby("cluster_id"):
        vc = g.groupby(["true_target", "true_modality"]).size().sort_values(ascending=False)
        if not len(vc):
            continue
        (tt, tm), n = vc.index[0], int(vc.iloc[0])
        rows.append({"cluster_id": int(c), "true_target": tt, "true_modality": tm, "purity": n / len(g)})
    return pd.DataFrame(rows)


def validate_emergence(clusters: pd.DataFrame, fam_clusters: pd.Series, truth: pd.DataFrame,
                       intensity: pd.DataFrame, years: list[int], n_recent: int, method: str,
                       breakouts: dict, declines: dict, k: int = 10) -> tuple[dict, pd.DataFrame]:
    dom = dominant_true_topics(fam_clusters, truth)
    tg = true_topic_growth(intensity, years, n_recent, method)
    c = clusters[clusters["cluster_id"] >= 0].merge(dom, on="cluster_id", how="left")
    c["true_growth"] = [tg.get((a, b), np.nan) for a, b in zip(c["true_target"], c["true_modality"])]
    c["is_breakout"] = [(a, b) in breakouts and (a, b) not in declines for a, b in zip(c["true_target"], c["true_modality"])]
    c["is_decline"] = [(a, b) in declines for a, b in zip(c["true_target"], c["true_modality"])]
    first_year = min(years)
    c["is_recent_breakout"] = [bool(x) and breakouts.get((a, b), 0) >= first_year - 2
                               for x, a, b in zip(c["is_breakout"], c["true_target"], c["true_modality"])]
    ok = c["true_growth"].notna()
    rho_score = spearmanr(c.loc[ok, "emergence_score"], c.loc[ok, "true_growth"]).statistic if ok.sum() > 2 else np.nan
    rho_raw = spearmanr(c.loc[ok, "growth_rate"], c.loc[ok, "true_growth"]).statistic if ok.sum() > 2 else np.nan
    c = c.sort_values("emergence_rank")
    top = c.head(k)
    n = len(c)
    pct = 1 - (c["emergence_rank"] - 1) / max(n - 1, 1)  # 1 = most emergent, 0 = least
    dec = c[c["is_decline"]]
    dec_pct = pct[c["is_decline"]]
    # oracle: top-k clusters by true growth, how many are breakouts (ceiling for precision@k)
    oracle = c.sort_values("true_growth", ascending=False).head(k)
    m = {
        "n_clusters_evaluated": int(n),
        "mean_purity": float(c["purity"].mean()),
        "spearman_emergence_vs_true_growth": float(rho_score),
        "spearman_raw_growth_vs_true_growth": float(rho_raw),
        f"precision_at_{k}_breakouts": float(top["is_breakout"].mean()),
        f"precision_at_{k}_recent_breakouts": float(top["is_recent_breakout"].mean()),
        "breakout_base_rate": float(c["is_breakout"].mean()),
        f"oracle_precision_at_{k}_breakouts": float(oracle["is_breakout"].mean()),
        "auc_breakout_vs_rest": _auc(c["emergence_score"].to_numpy(), c["is_breakout"].to_numpy()),
        "n_decline_clusters": int(len(dec)),
        "decline_mean_percentile": float(dec_pct.mean()) if len(dec) else None,
        "decline_share_bottom_half": float((dec_pct < 0.5).mean()) if len(dec) else None,
        "decline_share_bottom_quartile": float((dec_pct < 0.25).mean()) if len(dec) else None,
        "auc_decline_low": (1 - _auc(c["emergence_score"].to_numpy(), c["is_decline"].to_numpy()))
        if len(dec) else None,
    }
    cols = ["cluster_id", "label", "size", "emergence_rank", "emergence_score", "growth_rate", "true_target",
            "true_modality", "purity", "true_growth", "is_breakout", "is_recent_breakout", "is_decline"]
    return m, c[cols]


def validate_whitespace(ws: pd.DataFrame, lit_booms: dict, k: int = 10) -> tuple[dict, pd.DataFrame]:
    t = ws[ws["modality"].isna()].sort_values("whitespace_score", ascending=False).reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    t["is_lit_boom"] = t["topic"].isin(set(lit_booms))
    nb = int(t["is_lit_boom"].sum())
    m = {
        "n_targets": int(len(t)),
        "n_lit_booms_present": nb,
        f"precision_at_{nb}_lit_booms": float(t.head(nb)["is_lit_boom"].mean()) if nb else None,
        f"precision_at_{k}_lit_booms": float(t.head(k)["is_lit_boom"].mean()),
        f"recall_at_{k}_lit_booms": float(t.head(k)["is_lit_boom"].sum() / max(nb, 1)),
        "lit_boom_ranks": t.loc[t["is_lit_boom"], ["topic", "rank"]].set_index("topic")["rank"].astype(int).to_dict(),
        "auc_lit_boom_vs_rest": _auc(t["whitespace_score"].to_numpy(), t["is_lit_boom"].to_numpy()),
    }
    return m, t
