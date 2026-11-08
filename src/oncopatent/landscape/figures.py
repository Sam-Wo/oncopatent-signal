"""Static landscape figures (PNG): map by cluster, map by modality, emergence charts.

Colour follows the reference categorical palette in fixed slot order. A scatter can only carry a
few distinguishable hues, so the cluster map colours the 8 most emergent clusters (direct-labelled)
and folds every other cluster into neutral grey; noise is a lighter grey.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
OTHER = "#b9b8b2"
NOISE = "#dddcd7"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    })
    return plt


def _short(s: str, n: int = 38) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def map_by_cluster(points: pd.DataFrame, clusters: pd.DataFrame, out: Path, n_highlight: int = 8) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    top = clusters[clusters["cluster_id"] >= 0].sort_values("emergence_rank").head(n_highlight)
    slot = {int(c): SERIES[i] for i, c in enumerate(top["cluster_id"])}
    noise = points["cluster_id"] < 0
    rest = ~noise & ~points["cluster_id"].isin(slot)
    ax.scatter(points.loc[noise, "x"], points.loc[noise, "y"], s=3, c=NOISE, linewidths=0, label="Noise (unclustered)")
    ax.scatter(points.loc[rest, "x"], points.loc[rest, "y"], s=4, c=OTHER, linewidths=0, label="Other clusters")
    for _, r in top.iterrows():
        cid = int(r["cluster_id"])
        p = points[points["cluster_id"] == cid]
        ax.scatter(p["x"], p["y"], s=12, c=slot[cid], linewidths=0.3, edgecolors=SURFACE, zorder=3,
                   label=f"#{int(r['emergence_rank'])} {_short(str(r['label']))}")
        k = len(slot) and list(slot).index(cid)
        dx, dy = [(18, 14), (-18, 14), (18, -14), (-18, -14)][k % 4]
        ax.annotate(f"#{int(r['emergence_rank'])}", (p["x"].median(), p["y"].median()), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8, fontweight="bold", color=TEXT, ha="center", va="center",
                    zorder=4, bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": slot[cid], "lw": 1.2},
                    arrowprops={"arrowstyle": "-", "color": slot[cid], "lw": 1})
    # light labels for the largest non-highlighted clusters
    big = clusters[(clusters["cluster_id"] >= 0) & ~clusters["cluster_id"].isin(slot)].nlargest(6, "size")
    for _, r in big.iterrows():
        p = points[points["cluster_id"] == r["cluster_id"]]
        ax.annotate(_short(str(r["label"]), 26), (p["x"].median(), p["y"].median()), fontsize=7, color=TEXT2,
                    ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("Oncology patent landscape — the 8 most emergent clusters highlighted")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, markerscale=3)
    fig.text(0.01, 0.01, "UMAP 2D layout for display; clusters from HDBSCAN on a 10D UMAP. Numbers = emergence rank.",
             fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def map_by_modality(points: pd.DataFrame, modality: pd.Series, out: Path, labels: dict | None = None) -> Path:
    plt = _plt()
    labels = labels or {}
    fig, ax = plt.subplots(figsize=(10, 8.5))
    mods = modality.fillna("other").to_numpy()
    order = pd.Series(mods)[pd.Series(mods) != "other"].value_counts().index.tolist()[:7]
    shown = np.isin(mods, order)
    ax.scatter(points.loc[~shown, "x"], points.loc[~shown, "y"], s=4, c=OTHER, linewidths=0, label="Other modalities")
    for i, m in enumerate(order):
        sel = mods == m
        ax.scatter(points.loc[sel, "x"], points.loc[sel, "y"], s=5, c=SERIES[i], linewidths=0,
                   label=f"{labels.get(m, m)} ({int(sel.sum()):,})")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("Oncology patent landscape by modality")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9, markerscale=3)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def emergence_chart(clusters: pd.DataFrame, field_counts: pd.Series, years: list[int], recent_start: int,
                    out: Path, n_top: int = 12, n_lines: int = 5) -> Path:
    """Left: emergence score (excess annual log growth, shrunk) of the top clusters.
    Right: yearly filings of the top clusters indexed to their previous-window mean (=100), with the field."""
    import json

    plt = _plt()
    c = clusters[clusters["cluster_id"] >= 0].sort_values("emergence_rank")
    top = c.head(n_top).iloc[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.1, 1]})
    a1.barh(range(len(top)), top["emergence_score"], color=SERIES[0], height=0.62)
    a1.set_yticks(range(len(top)))
    a1.set_yticklabels([f"#{int(r)}  {_short(str(lab), 44)}" for r, lab in zip(top["emergence_rank"], top["label"])],
                       fontsize=8.5)
    a1.axvline(0, color=TEXT2, lw=0.8)
    a1.grid(axis="x", color=GRID, lw=0.6)
    a1.set_axisbelow(True)
    a1.set_xlabel("Emergence score: annual log growth above the field (shrunk)")
    for i, (v, n) in enumerate(zip(top["emergence_score"], top["size"])):
        a1.text(v, i, f"  {v:+.2f}  (n={int(n)})", va="center", fontsize=7.5, color=TEXT2)
    a1.set_title(f"Most emergent clusters ({years[0]}–{years[-1]}, complete priority years)")

    prev_years = [y for y in years if y < recent_start]

    def idx(series: pd.Series) -> pd.Series:
        base = series.reindex(prev_years).mean()
        return series.reindex(years) / max(base, 1e-9) * 100

    f = idx(field_counts.astype(float))
    a2.plot(years, f.to_numpy(), color=TEXT2, lw=2, ls="--")
    a2.annotate("All families", (years[-1], f.iloc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                color=TEXT2, va="center")
    for i, (_, r) in enumerate(c.head(n_lines).iterrows()):
        yc = {int(k): v for k, v in json.loads(r["yearly_counts"]).items()}
        s = idx(pd.Series(yc, dtype=float).reindex(years, fill_value=0))
        a2.plot(years, s.to_numpy(), color=SERIES[i], lw=2, marker="o", ms=4)
        a2.annotate(f"#{int(r['emergence_rank'])}", (years[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=TEXT, va="center")
    a2.axvspan(recent_start - 0.5, years[-1] + 0.5, color=GRID, alpha=0.5, lw=0)
    a2.text(recent_start - 0.4, a2.get_ylim()[1] * 0.97, "recent window", fontsize=8, color=TEXT2, va="top")
    a2.grid(axis="y", color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    a2.set_ylabel("Filings indexed to previous-window mean (=100)")
    a2.set_title(f"Top {n_lines} clusters vs the field")
    a2.set_xticks(years)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def whitespace_chart(ws: pd.DataFrame, out: Path, n: int = 15) -> Path:
    plt = _plt()
    t = ws[ws["modality"].isna()].sort_values("whitespace_score", ascending=False).head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(range(len(t)), t["whitespace_score"], color=SERIES[0], height=0.62)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["topic"], fontsize=9)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for i, r in enumerate(t.itertuples(index=False)):
        ax.text(max(r.whitespace_score, 0), i, f"  pubs {r.n_pubs_prev:,}→{r.n_pubs_recent:,} · patents "
                f"{r.n_patents_prev}→{r.n_patents_recent}", va="center", fontsize=7.5, color=TEXT2)
    ax.set_xlabel("White-space score (literature growth not matched by patents)")
    ax.set_title(f"White space: top {n} targets ({t['source'].iloc[0] if len(t) else ''} literature)")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
