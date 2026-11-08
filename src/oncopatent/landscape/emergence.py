"""Cluster emergence: growth of the filing rate relative to cluster size, with honest lag handling.

Publication lag
---------------
A family only becomes visible when its first publication appears (~18 months after priority).
As of ``as_of`` the latest priority years are therefore under-counted, which a naive growth
estimate reads as a "decline". We estimate, per priority year Y, the *completeness*

    c(Y) = mean over priority days d in Y of  F(as_of - d)

where F is the empirical CDF of (earliest publication date - priority date) measured on mature
families (priority at least ``mature_years`` before as_of, so F itself is not truncated).
If too few mature families exist we fall back to a step function at ``publication_lag_months``.

- ``lag_handling: exclude`` (default): only years with c(Y) >= ``min_completeness`` are used.
- ``lag_handling: nowcast``: years with c(Y) >= ``nowcast_min_completeness`` are used and c(Y)
  enters the model as an exposure (Poisson offset log c(Y)), i.e. expected observed counts are
  rate x completeness. Years after the last priority year present in the data are never used.

Growth estimators (per cluster, over the last 2N analysed years, N = ``emergence_recent_years``)
---------------------------------------------------------------------------------------------
- ``poisson_slope``: log-linear Poisson regression  log E[n_y] = a + b (y - ybar) + log c(y);
  b is the annual log growth, SE from the Fisher information.
- ``window_ratio``: log of the exposure-adjusted rate in the recent N years vs the previous N
  years (0.5 pseudo-counts), divided by N (the distance between window centres).

``growth_rate`` is the cluster's own annual log growth. ``emergence_score`` is the empirical-Bayes
(DerSimonian-Laird) posterior of the *excess* growth over the whole field: small clusters with
noisy estimates are shrunk towards the field, so a cluster going 2 -> 6 filings does not top the list.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- completeness
def lag_days(fams: pd.DataFrame, as_of: dt.date, mature_years: int = 6) -> np.ndarray:
    """Publication lags (days) of mature families (not right-truncated by as_of)."""
    cut = pd.Timestamp(as_of) - pd.DateOffset(years=mature_years)
    f = fams[fams["priority_date"].notna() & fams["earliest_publication_date"].notna()]
    f = f[f["priority_date"] <= cut]
    lag = (f["earliest_publication_date"] - f["priority_date"]).dt.days.to_numpy()
    return np.sort(lag[lag >= 0])


def year_completeness(years, as_of: dt.date, lags: np.ndarray | None = None, lag_months: float = 18,
                      min_lag_obs: int = 50) -> dict[int, float]:
    """c(Y): expected fraction of priority-year-Y families already published by ``as_of``."""
    as_of_ts = pd.Timestamp(as_of)
    use_emp = lags is not None and len(lags) >= min_lag_obs
    step = lag_months * 30.4375
    out: dict[int, float] = {}
    for y in years:
        y = int(y)
        days = pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D")
        avail = (as_of_ts - days).days.to_numpy().astype(float)
        if use_emp:
            frac = np.searchsorted(lags, avail, side="right") / len(lags)
        else:
            frac = (avail >= step).astype(float)
        out[y] = float(np.clip(frac, 0, 1).mean())
    return out


@dataclass
class YearPlan:
    years: list[int]  # analysed years (ascending, contiguous)
    exposure: dict[int, float]  # completeness used as exposure (1.0 in exclude mode)
    completeness: dict[int, float]  # estimated completeness for every year considered
    last_year: int
    mode: str
    dropped_incomplete: list[int]


def plan_years(observed_years, completeness: dict[int, float], n_recent: int, mode: str = "exclude",
               min_completeness: float = 0.95, nowcast_min_completeness: float = 0.5) -> YearPlan:
    """Choose the 2N analysis years ending at the last usable priority year."""
    observed = sorted({int(y) for y in observed_years})
    if not observed:
        raise ValueError("no priority years")
    max_obs = observed[-1]
    thr = min_completeness if mode == "exclude" else nowcast_min_completeness
    usable = [y for y in range(observed[0], max_obs + 1) if completeness.get(y, 0.0) >= thr]
    if not usable:
        raise ValueError("no priority year passes the completeness threshold")
    last = max(usable)
    dropped = [y for y in sorted(completeness) if last < y and completeness[y] < thr]
    first = max(observed[0], last - 2 * n_recent + 1)
    years = list(range(first, last + 1))
    if mode == "exclude":
        expo = {y: 1.0 for y in years}
    elif mode == "nowcast":
        expo = {y: float(max(completeness.get(y, 1.0), 1e-6)) for y in years}
    else:
        raise ValueError(f"lag_handling must be exclude|nowcast, got {mode!r}")
    return YearPlan(years, expo, completeness, last, mode, dropped)


# ----------------------------------------------------------------------------- estimators
def poisson_slope(counts, years, exposure=None, offset=None, n_iter: int = 50) -> tuple[float, float]:
    """MLE annual log-growth b and its SE for log E[n_y] = a + b*(y - ybar) + log(exposure_y) + offset_y."""
    y = np.asarray(counts, dtype=float)
    t = np.asarray(years, dtype=float)
    t = t - t.mean()
    off = np.zeros_like(y)
    if exposure is not None:
        off += np.log(np.asarray(exposure, dtype=float))
    if offset is not None:
        off += np.asarray(offset, dtype=float)
    if y.sum() <= 0 or len(y) < 2:
        return 0.0, float("inf")
    X = np.column_stack([np.ones_like(t), t])
    beta = np.array([np.log(y.sum() / np.exp(off).sum()), 0.0])
    for _ in range(n_iter):
        eta = np.clip(X @ beta + off, -50, 50)
        mu = np.exp(eta)
        grad = X.T @ (y - mu)
        H = X.T @ (X * mu[:, None])
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            break
        # damped Newton keeps all-zero-tail series (b -> -inf) finite
        step = np.clip(step, -2.0, 2.0)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    beta[1] = float(np.clip(beta[1], -3.0, 3.0))
    mu = np.exp(np.clip(X @ beta + off, -50, 50))
    H = X.T @ (X * mu[:, None])
    try:
        se = float(np.sqrt(np.linalg.inv(H)[1, 1]))
    except np.linalg.LinAlgError:
        se = float("inf")
    return float(beta[1]), se


def window_ratio(counts, years, n_recent: int, exposure=None, pseudo: float = 0.5) -> tuple[float, float]:
    """Annualised log ratio of recent-N vs previous-N exposure-adjusted rates, and its delta-method SE."""
    c = np.asarray(counts, dtype=float)
    yrs = np.asarray(years)
    e = np.ones_like(c) if exposure is None else np.asarray(exposure, dtype=float)
    last = yrs.max()
    rec = yrs > last - n_recent
    prev = (yrs <= last - n_recent) & (yrs > last - 2 * n_recent)
    R, P = c[rec].sum() + pseudo, c[prev].sum() + pseudo
    ER, EP = max(e[rec].sum(), 1e-9), max(e[prev].sum(), 1e-9)
    if not prev.any():
        return 0.0, float("inf")
    g = float(np.log((R / ER) / (P / EP)) / n_recent)
    se = float(np.sqrt(1.0 / R + 1.0 / P) / n_recent)
    return g, se


def eb_shrink(est, se, prior_mean: float | None = None) -> tuple[np.ndarray, float, float]:
    """DerSimonian-Laird random-effects shrinkage. Returns (posterior means, tau^2, prior mean)."""
    g = np.asarray(est, dtype=float)
    s2 = np.asarray(se, dtype=float) ** 2
    finite = np.isfinite(s2) & np.isfinite(g) & (s2 > 0)
    if finite.sum() < 2:
        return np.where(finite, g, prior_mean or 0.0), 0.0, float(prior_mean or 0.0)
    w = 1.0 / s2[finite]
    gw = float((w * g[finite]).sum() / w.sum())
    m = gw if prior_mean is None else float(prior_mean)
    Q = float((w * (g[finite] - gw) ** 2).sum())
    k = int(finite.sum())
    denom = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max(0.0, (Q - (k - 1)) / denom) if denom > 0 else 0.0
    if tau2 == 0.0:  # no detectable heterogeneity: everything collapses onto the prior
        post = np.full_like(g, m)
    else:
        B = np.where(finite, tau2 / (tau2 + np.where(finite, s2, np.inf)), 0.0)
        post = m + B * (np.where(finite, g, m) - m)
    return post, float(tau2), m


# ----------------------------------------------------------------------------- per-cluster table
def yearly_count_matrix(df: pd.DataFrame, group: str = "cluster_id", year: str = "priority_year") -> pd.DataFrame:
    return df.groupby([group, year]).size().unstack(fill_value=0).sort_index(axis=1)


def emergence_table(counts: pd.DataFrame, plan: YearPlan, field_counts: pd.Series, n_recent: int,
                    method: str = "poisson_slope") -> tuple[pd.DataFrame, dict]:
    """counts: rows = cluster_id, columns = priority year (observed counts)."""
    yrs = plan.years
    C = counts.reindex(columns=yrs, fill_value=0)
    e = np.array([plan.exposure[y] for y in yrs])
    F = field_counts.reindex(yrs, fill_value=0).to_numpy(dtype=float)
    fit = (lambda c: poisson_slope(c, yrs, e)) if method == "poisson_slope" else \
        (lambda c: window_ratio(c, yrs, n_recent, e))
    if method not in ("poisson_slope", "window_ratio"):
        raise ValueError(f"emergence_method must be poisson_slope|window_ratio, got {method!r}")
    field_g, field_se = fit(F)
    rows = []
    for cid, c in C.iterrows():
        g, se = fit(c.to_numpy(dtype=float))
        rec = c[[y for y in yrs if y > plan.last_year - n_recent]].sum()
        prev = c[[y for y in yrs if y <= plan.last_year - n_recent]].sum()
        rows.append({"cluster_id": cid, "growth_rate": g, "growth_se": se, "n_recent": int(rec), "n_prev": int(prev)})
    t = pd.DataFrame(rows)
    excess = t["growth_rate"] - field_g
    post, tau2, m = eb_shrink(excess.to_numpy(), t["growth_se"].to_numpy(), prior_mean=0.0)
    t["excess_growth"] = excess
    t["emergence_score"] = post
    t["emergence_rank"] = t["emergence_score"].rank(ascending=False, method="first").astype(int)
    info = {"method": method, "field_growth": field_g, "field_growth_se": field_se, "tau2": tau2,
            "analysis_years": [int(yrs[0]), int(yrs[-1])], "last_complete_year": int(plan.last_year),
            "recent_window": [int(plan.last_year - n_recent + 1), int(plan.last_year)],
            "previous_window": [int(max(yrs[0], plan.last_year - 2 * n_recent + 1)), int(plan.last_year - n_recent)],
            "lag_handling": plan.mode, "excluded_incomplete_years": plan.dropped_incomplete}
    return t, info


def naive_growth(counts: pd.DataFrame, last_year: int, n_recent: int, method: str = "poisson_slope") -> pd.Series:
    """Diagnostic only: growth using the latest calendar years as observed (no lag handling)."""
    yrs = list(range(last_year - 2 * n_recent + 1, last_year + 1))
    C = counts.reindex(columns=yrs, fill_value=0)
    out = {}
    for cid, c in C.iterrows():
        v = c.to_numpy(dtype=float)
        out[cid] = poisson_slope(v, yrs)[0] if method == "poisson_slope" else window_ratio(v, yrs, n_recent)[0]
    return pd.Series(out)
