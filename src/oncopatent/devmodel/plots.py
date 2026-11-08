"""Static PNG figures for the dev-model report (matplotlib, Agg backend).

Palette: fixed-order categorical slots (blue, orange, aqua, yellow) on a light surface, thin 2px lines,
recessive grid, text in neutral inks. Reference lines (prevalence, perfect calibration) are gray.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# colour follows the model across every figure (fixed slot order)
MODEL_COLORS = {"xgb_binary_weighted": SERIES[0], "xgb_multiclass": SERIES[1], "logreg": SERIES[2],
                "track_record_only": SERIES[3]}


def _color(name: str, i: int) -> str:
    return MODEL_COLORS.get(name, SERIES[(len(MODEL_COLORS) + i) % len(SERIES)])


SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#cfe0f6", "#2a78d6", "#0d3a73"])


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(ax, loc="best") -> None:
    leg = ax.legend(loc=loc, frameon=False, fontsize=8)
    for t in leg.get_texts():
        t.set_color(INK2)


def calibration_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, n_bins: int = 10) -> Path:
    """curves: name -> (y_true, score). Quantile-binned reliability curve on the test split."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    _style(ax, "Calibration on the temporal test split, P(tier ≥ 1)", "mean predicted probability",
           "observed positive rate")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="perfect calibration")
    hi = 0.0
    for i, (name, (y, s)) in enumerate(curves.items()):
        y, s = np.asarray(y).astype(float), np.asarray(s, dtype=float)
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
        px = np.array([s[b == k].mean() for k in range(len(edges) - 1) if (b == k).any()])
        py = np.array([y[b == k].mean() for k in range(len(edges) - 1) if (b == k).any()])
        hi = max(hi, px.max(initial=0), py.max(initial=0))
        ax.plot(px, py, color=_color(name, i), linewidth=2, marker="o", markersize=4,
                markeredgecolor=SURFACE, markeredgewidth=1, label=name)
    lim = min(1.0, hi * 1.08 + 0.02)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    _legend(ax, "upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def pr_curve_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], prevalence: float, path: Path,
                  title: str = "Precision-recall on the temporal test split, tier ≥ 1") -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    _style(ax, title, "recall", "precision")
    for i, (name, (y, s)) in enumerate(curves.items()):
        p, r, _ = precision_recall_curve(np.asarray(y).astype(int), np.asarray(s, dtype=float))
        ax.plot(r, p, color=_color(name, i), linewidth=2, label=name, drawstyle="steps-post")
    ax.axhline(prevalence, color=MUTED, linewidth=1, linestyle="--", label=f"prevalence ({prevalence:.2f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _legend(ax, "upper right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def rolling_plot(rows: list[dict], series: list[str], path: Path, metric: str = "pr_auc") -> Path:
    """rows: [{origin, model, pr_auc, prevalence}] -> PR-AUC by test origin, one line per model."""
    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=150)
    _style(ax, "Rolling-origin evaluation, PR-AUC (tier ≥ 1)", "first test priority year", "PR-AUC")
    origins = sorted({r["origin"] for r in rows})
    for i, name in enumerate(series):
        ys = [next((r[metric] for r in rows if r["origin"] == o and r["model"] == name), np.nan) for o in origins]
        ax.plot(origins, ys, color=_color(name, i), linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                markeredgewidth=1, label=name)
    prev = [next((r["prevalence"] for r in rows if r["origin"] == o), np.nan) for o in origins]
    ax.plot(origins, prev, color=MUTED, linewidth=1, linestyle="--", label="prevalence")
    ax.set_xticks(origins)
    ax.set_ylim(0, 1)
    _legend(ax, "upper left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def beeswarm_plot(shap_values: np.ndarray, X, base_value: float, path: Path, max_display: int = 15) -> Path:
    import shap

    exp = shap.Explanation(values=shap_values, base_values=np.full(len(X), base_value),
                           data=X.to_numpy(dtype=float), feature_names=list(X.columns))
    plt.figure(figsize=(7.5, 6.0), dpi=150)
    shap.plots.beeswarm(exp, max_display=max_display, show=False, color=SEQ_BLUE, plot_size=None)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_facecolor(SURFACE)
    fig.set_facecolor(SURFACE)
    fig.suptitle("SHAP per family, log-odds of tier ≥ 1", color=INK, fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def importance_plot(imp: list[tuple[str, float]], path: Path, top: int = 15) -> Path:
    imp = imp[:top][::-1]
    fig, ax = plt.subplots(figsize=(6.2, 0.32 * len(imp) + 1.2), dpi=150)
    _style(ax, "Global importance: mean |SHAP| (log-odds)", "mean |SHAP|", "")
    ax.barh([n for n, _ in imp], [v for _, v in imp], color=SERIES[0], height=0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path
