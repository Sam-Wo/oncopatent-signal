"""Linkability check for the development model.

A family can only get a positive label if the linking engine can tie it to a trial or deal, and the strict
link rule needs program evidence: an extracted target that matches the trial's, or a drug code. Families with
neither are therefore almost never positive, whatever their real fate. That makes "has a target" an easy
shortcut, and it inflates headline metrics through easy negatives.

This check re-scores the test split within the *linkable* families (target or drug code) only. The
model's lift there is the part of its performance that is not explained by linkability alone.

    python -m oncopatent.devmodel.linkability --set project.dataset=real
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from oncopatent.io import df_to_markdown, read_parquet, write_json, write_report

log = logging.getLogger(__name__)


def _has_items(v) -> bool:
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and len(v) > 0


def subset_metrics(y: np.ndarray, score: np.ndarray, baseline: np.ndarray | None = None, n_boot: int = 200,
                   seed: int = 0) -> dict:
    """PR-AUC (with a bootstrap 95% CI), ROC-AUC and lift over prevalence; optional single-feature baseline."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    out = {"n": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()) if len(y) else np.nan}
    if len(y) == 0 or y.min() == y.max():
        return {**out, "pr_auc": np.nan, "pr_auc_ci95": [np.nan, np.nan], "roc_auc": np.nan, "lift": np.nan}
    pr = float(average_precision_score(y, score))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            boots.append(average_precision_score(y[i], score[i]))
    out.update(pr_auc=pr, pr_auc_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               roc_auc=float(roc_auc_score(y, score)), lift=pr / out["prevalence"])
    if baseline is not None:
        out["baseline_pr_auc"] = float(average_precision_score(y, np.nan_to_num(np.asarray(baseline, float), nan=-1.0)))
    return out


def linkability_table(cfg) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    paths = cfg.paths
    s = read_parquet(paths.dev_scores())
    s = s[s["split"] == "test"]
    f = read_parquet(paths.features(), columns=["family_id", "n_targets", "target_prior_families"])
    import pyarrow.parquet as pq

    has_codes = "drug_codes" in pq.read_schema(paths.extractions).names  # synthetic extractions have none
    e = read_parquet(paths.extractions, columns=["family_id", "drug_codes"] if has_codes else ["family_id"])
    e["has_code"] = e["drug_codes"].map(_has_items) if has_codes else False
    t = s.merge(f, on="family_id", how="left").merge(e[["family_id", "has_code"]], on="family_id", how="left")
    t["y"] = (t["tier"] >= 1).astype(int)
    t["has_target"] = t["n_targets"].fillna(0) > 0
    t["has_code"] = t["has_code"].fillna(False).astype(bool)
    t["linkable"] = t["has_target"] | t["has_code"]

    groups = (t.assign(group=np.select([t.has_target & t.has_code, t.has_target, t.has_code],
                                       ["target + drug code", "target only", "drug code only"], "neither"))
              .groupby("group").agg(families=("y", "size"), positives=("y", "sum"), positive_rate=("y", "mean")))
    groups["share_of_positives"] = groups["positives"] / max(int(t["y"].sum()), 1)
    groups = groups.reset_index()

    rows, out = [], {}
    for name, m in [("all test families", np.ones(len(t), bool)), ("linkable (target or drug code)", t["linkable"]),
                    ("has a target", t["has_target"])]:
        x = t[np.asarray(m)]
        r = subset_metrics(x["y"], x["score"], x["target_prior_families"], seed=cfg.seed)
        out[name] = r
        rows.append({"subset": name, "families": r["n"], "prevalence": r["prevalence"], "model_pr_auc": r["pr_auc"],
                     "pr_auc_ci95": f"{r['pr_auc_ci95'][0]:.3f}–{r['pr_auc_ci95'][1]:.3f}", "lift": r["lift"],
                     "model_roc_auc": r["roc_auc"], "target_prior_families_alone_pr_auc": r.get("baseline_pr_auc")})
    flag = t["linkable"].astype(float)
    out["linkable_flag_as_score"] = {"pr_auc": float(average_precision_score(t["y"], flag)),
                                     "roc_auc": float(roc_auc_score(t["y"], flag))}
    out["groups"] = groups.to_dict(orient="records")
    return pd.DataFrame(rows), groups, out


def run(cfg) -> dict:
    table, groups, out = linkability_table(cfg)
    write_json(out, cfg.paths.stage_artifacts("devmodel") / "linkability.json")
    a, lk = out["all test families"], out["linkable (target or drug code)"]
    fl = out["linkable_flag_as_score"]
    body = f"""Dataset **{cfg.dataset}**, test split of `06_devmodel.md`, positive = tier ≥ 1.

A family can only be labelled positive if the linking engine ties it to a trial or deal, and the strict link
rule needs program evidence: an extracted target that matches, or a drug code. This note checks how much of the
model's performance is just "this family is linkable".

## Positive rate by linkability

{df_to_markdown(groups)}

The *linkable* flag alone (target or drug code, as a 0/1 score) reaches ROC-AUC {fl['roc_auc']:.3f} and PR-AUC
{fl['pr_auc']:.3f}: much of the headline ROC comes from easy negatives without a target.

## Model performance within linkable families

{df_to_markdown(table)}

**Reading:** on all test families the model has PR-AUC {a['pr_auc']:.3f} at {a['prevalence']:.1%} prevalence
({a['lift']:.1f}× lift, ROC {a['roc_auc']:.3f}). Within linkable families it keeps PR-AUC {lk['pr_auc']:.3f} at
{lk['prevalence']:.1%} prevalence ({lk['lift']:.1f}× lift, ROC {lk['roc_auc']:.3f}), far above target crowding
alone ({lk.get('baseline_pr_auc', float('nan')):.3f}). The within-linkable numbers are the honest headline; a large
part of the all-family ROC reflects linkability.

**Remaining confound:** the link rule also needs a party match (the assignee must be the trial sponsor or a
known affiliate), so assignee track-record features (e.g. `assignee_trial_rate`) mix real development
capacity with linkability. This check does not separate the two.
"""
    write_report(cfg.paths.report("06b_linkability.md"), "Milestone 6b — Linkability check (development model)", body)
    log.info("linkability: all PR-AUC %.3f (prev %.3f); linkable PR-AUC %.3f (prev %.3f)",
             a["pr_auc"], a["prevalence"], lk["pr_auc"], lk["prevalence"])
    return out


def main(argv: list[str] | None = None) -> int:
    from oncopatent.config import load_config

    p = argparse.ArgumentParser(prog="python -m oncopatent.devmodel.linkability")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    run(load_config(overrides=args.overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
