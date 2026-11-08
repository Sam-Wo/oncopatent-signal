"""Models, temporal splits and metrics for the development-likelihood model (spec 6c).

* Splits are strictly temporal: train = priority_year < T, test = labelled years >= T. Validation for
  early stopping / tuning is the last ``val_years`` of the training years (time-ordered, never random).
* Variants: ``binary_weighted`` (y = tier >= 1, sample weights from devmodel.tier_weights) and
  ``multiclass`` (softprob over tiers 0/1/2). Both are evaluated on P(tier >= 1) and P(tier = 2).
* Baselines: prevalence, assignee track record only, logistic regression on the same features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

TRACK_RECORD_FEATURES = ["assignee_trial_rate", "assignee_prior_trial_families", "assignee_prior_signal_families",
                         "assignee_prior_families_log"]


# ----------------------------------------------------------------------------- splits
def temporal_split(years: pd.Series, labeled: pd.Series, test_from_year: int,
                   test_to_year: int | None = None, train_before_year: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, test). Train: labelled & year < train_before_year (default T).
    Test: labelled & T <= year (<= test_to_year)."""
    y = years.to_numpy()
    lab = labeled.to_numpy().astype(bool)
    tb = test_from_year if train_before_year is None else train_before_year
    train = lab & (y < tb)
    test = lab & (y >= test_from_year)
    if test_to_year is not None:
        test &= y <= test_to_year
    assert not (train & test).any()
    return train, test


def time_val_split(years: np.ndarray, val_years: int) -> tuple[np.ndarray, np.ndarray]:
    """Inside the training rows: fit on the older years, validate on the last ``val_years`` years."""
    last = int(years.max())
    val = years > last - val_years
    if val.all() or not val.any():  # degenerate (one year): fall back to the latest 20% by year order
        cut = np.quantile(years, 0.8)
        val = years >= cut
    return ~val, val


# ----------------------------------------------------------------------------- metrics
def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    k = int(min(max(k, 1), len(y)))
    order = np.argsort(-s, kind="stable")[:k]
    return float(y[order].mean())


def binary_metrics(y: np.ndarray, s: np.ndarray, calibrated: bool = True) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    prev = float(y.mean()) if len(y) else float("nan")
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": prev}
    if len(np.unique(y)) < 2:
        return {**out, "pr_auc": float("nan"), "roc_auc": float("nan")}
    k10 = max(1, int(round(0.10 * len(y))))
    p10 = precision_at_k(y, s, k10)
    out.update({
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)) if np.ptp(s) > 0 else 0.5,
        "precision_at_50": precision_at_k(y, s, 50),
        "precision_at_100": precision_at_k(y, s, 100),
        "precision_at_10pct": p10,
        "lift_at_10pct": p10 / prev if prev > 0 else float("nan"),
    })
    if calibrated:
        out["brier"] = float(brier_score_loss(y, np.clip(s, 0, 1)))
    return out


def bootstrap_pr_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(average_precision_score(y[i], s[i]))
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if vals else (float("nan"),) * 2


def evaluate_scores(tier: np.ndarray, s_pos: np.ndarray, s_t2: np.ndarray, calibrated_pos: bool = True,
                    calibrated_t2: bool = True, ci: bool = False, seed: int = 0) -> dict:
    tier = np.asarray(tier).astype(int)
    pos = binary_metrics(tier >= 1, s_pos, calibrated_pos)
    t2 = binary_metrics(tier == 2, s_t2, calibrated_t2)
    if ci:
        pos["pr_auc_ci95"] = bootstrap_pr_auc(tier >= 1, s_pos, seed=seed)
        t2["pr_auc_ci95"] = bootstrap_pr_auc(tier == 2, s_t2, seed=seed)
    return {"tier_ge1": pos, "tier2": t2}


# ----------------------------------------------------------------------------- models
@dataclass
class Fitted:
    name: str
    model: object
    features: list[str]
    kind: str  # binary | multiclass | constant
    params: dict = field(default_factory=dict)
    best_iteration: int | None = None
    val_pr_auc: float | None = None

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(P(tier>=1), P(tier=2) or the same binary score)."""
        if self.kind == "constant":
            s = np.full(len(X), float(self.model))
            return s, s
        Xf = X[self.features]
        if self.kind == "multiclass":
            p = self.model.predict_proba(Xf)
            return p[:, 1] + p[:, 2], p[:, 2]
        s = self.model.predict_proba(Xf)[:, 1]
        return s, s


def tier_sample_weights(tier: np.ndarray, tier_weights: dict) -> np.ndarray:
    tw = {int(k): float(v) for k, v in tier_weights.items()}
    return np.array([tw.get(int(t), 1.0) for t in tier], dtype=float)


def _xgb(objective: str, params: dict, seed: int, n_estimators: int | None = None, early: int | None = None):
    import xgboost as xgb

    p = dict(params)
    n = int(n_estimators or p.pop("n_estimators", 400))
    p.pop("n_estimators", None)
    kw = dict(n_estimators=n, tree_method="hist", random_state=seed, n_jobs=int(p.pop("n_jobs", 4)), **p)
    if objective == "multiclass":
        kw.update(objective="multi:softprob", num_class=3, eval_metric="mlogloss")
    else:
        kw.update(objective="binary:logistic", eval_metric="aucpr")
    if early:
        kw["early_stopping_rounds"] = early
    return xgb.XGBClassifier(**kw)


def fit_xgb(X: pd.DataFrame, tier: np.ndarray, years: np.ndarray, features: list[str], objective: str,
            base_params: dict, grid: dict | None, tier_weights: dict, val_years: int, seed: int,
            early_stopping_rounds: int = 50) -> Fitted:
    """Tune on a time-ordered validation fold (early stopping + small grid), then refit on all of train."""
    fit_m, val_m = time_val_split(years, val_years)
    y_all = (tier >= 1).astype(int) if objective != "multiclass" else tier.astype(int)
    w_all = tier_sample_weights(tier, tier_weights) if objective == "binary_weighted" else np.ones(len(tier))
    combos = [{}]
    for k, vals in (grid or {}).items():
        combos = [{**c, k: v} for c in combos for v in vals]
    best = None
    for combo in combos:
        params = {**base_params, **combo}
        m = _xgb(objective, params, seed, early=early_stopping_rounds)
        Xf = X.loc[fit_m, features]
        if objective == "multiclass" and len(np.unique(y_all[fit_m])) < 3:
            log.warning("multiclass fold lacks a class; skipping combo %s", combo)
            continue
        m.fit(Xf, y_all[fit_m], sample_weight=w_all[fit_m],
              eval_set=[(X.loc[val_m, features], y_all[val_m])], sample_weight_eval_set=[w_all[val_m]], verbose=False)
        bi = getattr(m, "best_iteration", None)
        bi = int(bi) if bi is not None else int(params.get("n_estimators", 400)) - 1
        p = m.predict_proba(X.loc[val_m, features])  # uses best_iteration after early stopping
        sv = p[:, 1] + p[:, 2] if objective == "multiclass" else p[:, 1]
        yv = (tier[val_m] >= 1).astype(int)
        ap = float(average_precision_score(yv, sv)) if 0 < yv.sum() < len(yv) else float("nan")
        if best is None or (np.nan_to_num(ap, nan=-1) > np.nan_to_num(best[0], nan=-1)):
            best = (ap, params, bi)
    ap, params, bi = best
    final = _xgb(objective, params, seed, n_estimators=max(bi + 1, 10))
    final.fit(X[features], y_all, sample_weight=w_all, verbose=False)
    tuned = {k: v for k, v in params.items() if k in (grid or {})}
    return Fitted(objective, final, features, "multiclass" if objective == "multiclass" else "binary",
                  params={**tuned, "n_estimators": max(bi + 1, 10)}, best_iteration=bi, val_pr_auc=ap)


def fit_logreg(X: pd.DataFrame, tier: np.ndarray, features: list[str], tier_weights: dict, seed: int,
               name: str = "logreg") -> Fitted:
    y = (tier >= 1).astype(int)
    w = tier_sample_weights(tier, tier_weights)
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=0.5, max_iter=2000, random_state=seed))
    Xf = X[features].astype(float)
    pipe.fit(Xf, y, logisticregression__sample_weight=w)
    return Fitted(name, pipe, features, "binary")


def fit_prevalence(tier: np.ndarray) -> Fitted:
    return Fitted("prevalence", float((tier >= 1).mean()), [], "constant")


def fit_track_record(X: pd.DataFrame, tier: np.ndarray, tier_weights: dict, seed: int) -> Fitted:
    feats = [c for c in TRACK_RECORD_FEATURES if c in X.columns]
    return fit_logreg(X, tier, feats, tier_weights, seed, name="track_record_only")


def fit_all(X: pd.DataFrame, tier: np.ndarray, years: np.ndarray, features: list[str], dcfg: dict, seed: int,
            variants: list[str] | None = None, baselines: bool = True) -> dict[str, Fitted]:
    tw = dcfg.get("tier_weights", {0: 1.0, 1: 1.0, 2: 2.0})
    base = dict(dcfg.get("xgb", {}))
    grid = dcfg.get("tune_grid") or {}
    val_years = int(dcfg.get("val_years", 2))
    out: dict[str, Fitted] = {}
    if baselines:
        out["prevalence"] = fit_prevalence(tier)
        out["track_record_only"] = fit_track_record(X, tier, tw, seed)
        out["logreg"] = fit_logreg(X, tier, features, tw, seed)
    for v in variants or dcfg.get("objective_variants", ["binary_weighted", "multiclass"]):
        out[f"xgb_{v}"] = fit_xgb(X, tier, years, features, v, base, grid, tw, val_years, seed)
    return out


def evaluate_models(models: dict[str, Fitted], X: pd.DataFrame, tier: np.ndarray, ci: bool = False,
                    seed: int = 0) -> dict[str, dict]:
    res = {}
    for name, m in models.items():
        sp, s2 = m.predict(X)
        # binary models' P(tier>=1) is not a calibrated P(tier=2); don't report a Brier score for that
        res[name] = evaluate_scores(tier, sp, s2, calibrated_pos=True, calibrated_t2=(m.kind == "multiclass"),
                                    ci=ci, seed=seed)
    return res
