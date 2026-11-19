"""Stage 4 - tiered development labels (spec section 5).

For every family with priority date p and window N years (``labels.window_years``):

* tier 2 - a linked *interventional* trial starting in [p, p + N years]
* tier 1 - a linked SEC filing (or press mention) in the window, but no trial in the window
* tier 0 - no linked signal in the window, and the window has fully elapsed (p + N <= as_of)
* excluded - the window has not elapsed by ``project.as_of_date`` (tier is null)

Only links with ``confidence >= labels.min_link_confidence`` count. Observational studies are
not development evidence on their own (a biomarker study can follow any approved drug), so an
observational-only family is tier 0 unless it also has an SEC signal.

On synthetic data the same builder runs on the true links, which gives the label noise that
the linking engine introduces (confusion matrix in the report). Truth-derived labels are written
under ``artifacts/{ds}/labels/`` for evaluation only; they never feed features or the model's
training labels.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from oncopatent.io import df_to_markdown, read_parquet, write_json, write_parquet, write_report

log = logging.getLogger(__name__)

TRIAL_SOURCES = ("ctgov",)
WEAK_SOURCES = ("sec", "press")  # tier-1 evidence
LABEL_COLUMNS = ["family_id", "priority_date", "window_years", "window_end", "status", "tier",
                 "first_trial_date", "first_sec_date", "max_link_confidence", "n_linked_trials",
                 "n_linked_filings"]


def window_end(priority: pd.Series, years: int) -> pd.Series:
    """priority + N calendar years (29 Feb -> 28 Feb)."""
    idx = pd.DatetimeIndex(pd.to_datetime(priority))
    return pd.Series(idx + pd.DateOffset(years=int(years)), index=priority.index)


def build_labels(families: pd.DataFrame, links: pd.DataFrame, as_of, window_years: int,
                 min_link_confidence: float = 0.5) -> pd.DataFrame:
    """Tiered labels for every family. Pure function of (families, links, as_of, N)."""
    as_of = pd.Timestamp(as_of)
    fam = families[["family_id", "priority_date"]].copy()
    fam["priority_date"] = pd.to_datetime(fam["priority_date"])
    fam["window_years"] = int(window_years)
    fam["window_end"] = window_end(fam["priority_date"], window_years)

    lk = links.loc[links["confidence"].astype(float) >= float(min_link_confidence),
                   ["family_id", "source", "record_id", "record_date", "confidence", "is_interventional"]].copy()
    lk["record_date"] = pd.to_datetime(lk["record_date"])
    lk = lk.merge(fam[["family_id", "priority_date", "window_end"]], on="family_id", how="inner")
    inwin = lk[(lk["record_date"] >= lk["priority_date"]) & (lk["record_date"] <= lk["window_end"])
               & (lk["record_date"] <= as_of)]
    is_trial = inwin["source"].isin(TRIAL_SOURCES) & inwin["is_interventional"].astype(bool)
    trials = inwin[is_trial].groupby("family_id").agg(first_trial_date=("record_date", "min"),
                                                      n_linked_trials=("record_id", "nunique"))
    sec = inwin[inwin["source"].isin(WEAK_SOURCES)].groupby("family_id").agg(
        first_sec_date=("record_date", "min"), n_linked_filings=("record_id", "nunique"))
    conf = inwin.groupby("family_id")["confidence"].max().rename("max_link_confidence")

    out = fam.set_index("family_id").join(trials).join(sec).join(conf).reset_index()
    for c in ("n_linked_trials", "n_linked_filings"):
        out[c] = out[c].fillna(0).astype("int64")
    out["max_link_confidence"] = out["max_link_confidence"].fillna(0.0).astype(float)
    for c in ("first_trial_date", "first_sec_date"):
        out[c] = pd.to_datetime(out[c])
    elapsed = out["window_end"] <= as_of
    tier = np.where(out["n_linked_trials"] > 0, 2, np.where(out["n_linked_filings"] > 0, 1, 0))
    out["status"] = np.where(elapsed, "labeled", "excluded")
    out["tier"] = pd.array(np.where(elapsed, tier, -1), dtype="Int64")
    out.loc[~elapsed, "tier"] = pd.NA
    return out[LABEL_COLUMNS].sort_values(["priority_date", "family_id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- reporting helpers
def md_table(df: pd.DataFrame, floatfmt: str = ".3f", max_rows: int = 60) -> str:
    """df_to_markdown that keeps integer columns as integers (iterrows would upcast them to float)."""
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_integer_dtype(d[c]) or pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(object).map(lambda v: "" if pd.isna(v) else str(v))
        elif pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].astype(object).map(lambda v: "" if pd.isna(v) else format(float(v), floatfmt))
    return df_to_markdown(d, floatfmt=floatfmt, max_rows=max_rows)


def class_balance_by_year(lab: pd.DataFrame) -> pd.DataFrame:
    y = lab["priority_date"].dt.year.rename("priority_year")
    g = pd.DataFrame({
        "families": lab.groupby(y).size(),
        "excluded": lab[lab["status"] == "excluded"].groupby(y).size(),
        "tier0": lab[lab["tier"] == 0].groupby(y).size(),
        "tier1": lab[lab["tier"] == 1].groupby(y).size(),
        "tier2": lab[lab["tier"] == 2].groupby(y).size(),
    }).fillna(0).astype(int)
    labeled = g[["tier0", "tier1", "tier2"]].sum(axis=1)
    g["pos_rate"] = ((g["tier1"] + g["tier2"]) / labeled.replace(0, np.nan)).round(3)
    return g.reset_index()


def balance_summary(lab: pd.DataFrame) -> dict:
    labd = lab[lab["status"] == "labeled"]
    n = len(labd)
    c = labd["tier"].value_counts().reindex([0, 1, 2], fill_value=0)
    return {
        "window_years": int(lab["window_years"].iloc[0]) if len(lab) else None,
        "n_families": int(len(lab)), "n_labeled": int(n), "n_excluded": int((lab["status"] == "excluded").sum()),
        "tier0": int(c[0]), "tier1": int(c[1]), "tier2": int(c[2]),
        "pos_rate": float((c[1] + c[2]) / n) if n else float("nan"),
        "tier2_rate": float(c[2] / n) if n else float("nan"),
        "last_labeled_priority_year": int(labd["priority_date"].dt.year.max()) if n else None,
    }


def compare_to_truth(lab: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Confusion matrix of link-derived vs truth-derived tiers (labeled families only)."""
    j = lab[["family_id", "tier"]].merge(truth[["family_id", "tier"]], on="family_id", suffixes=("_link", "_truth"))
    j = j[j["tier_link"].notna() & j["tier_truth"].notna()]
    a, b = j["tier_link"].astype(int), j["tier_truth"].astype(int)
    cm = pd.crosstab(a.rename("link"), b.rename("truth")).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
    n = len(j)
    po = float((a == b).mean()) if n else float("nan")
    pe = float(sum((a == k).mean() * (b == k).mean() for k in (0, 1, 2))) if n else float("nan")
    pos_l, pos_t = a >= 1, b >= 1
    t2_l, t2_t = a == 2, b == 2
    return {
        "n": int(n), "agreement": po, "cohen_kappa": (po - pe) / (1 - pe) if n and pe < 1 else float("nan"),
        "pos_precision": float((pos_l & pos_t).sum() / max(pos_l.sum(), 1)),
        "pos_recall": float((pos_l & pos_t).sum() / max(pos_t.sum(), 1)),
        "tier2_precision": float((t2_l & t2_t).sum() / max(t2_l.sum(), 1)),
        "tier2_recall": float((t2_l & t2_t).sum() / max(t2_t.sum(), 1)),
        "pos_rate_link": float(pos_l.mean()) if n else float("nan"),
        "pos_rate_truth": float(pos_t.mean()) if n else float("nan"),
        "confusion": {f"link{i}": {f"truth{k}": int(cm.loc[i, k]) for k in (0, 1, 2)} for i in (0, 1, 2)},
        "_cm": cm,
    }


def truth_labels_path(paths, window: int):
    return paths.stage_artifacts("labels") / f"truth_labels_w{window}.parquet"


# ----------------------------------------------------------------------------- stage
def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    N = int(cfg["labels"]["window_years"])
    min_conf = float(cfg["labels"]["min_link_confidence"])
    as_of = pd.Timestamp(cfg.as_of)
    fams = read_parquet(paths.families, columns=["family_id", "priority_date"])
    links = read_parquet(paths.links)
    log.info("labels: %d families, %d links (min confidence %.2f), window %d y, as_of %s",
             len(fams), len(links), min_conf, N, as_of.date())

    lab = build_labels(fams, links, as_of, N, min_conf)
    write_parquet(lab, paths.labels(N))
    summary = balance_summary(lab)
    by_year = class_balance_by_year(lab)

    # class balance for the comparison windows (cheap: labels are recomputed in memory)
    windows = sorted({N, *[int(w) for w in cfg.get("labels.compare_windows", [5, 7, 10])]})
    built = {w: (lab if w == N else build_labels(fams, links, as_of, w, min_conf)) for w in windows}
    # common cohort = families labelled under every window (isolates the window effect from composition)
    common = set.intersection(*[set(b.loc[b["status"] == "labeled", "family_id"]) for b in built.values()])
    per_window = []
    for w in windows:
        s = balance_summary(built[w])
        c = built[w][built[w]["family_id"].isin(common)]
        s["common_cohort_n"] = int(len(c))
        s["common_cohort_pos_rate"] = float((c["tier"] >= 1).mean()) if len(c) else float("nan")
        s["common_cohort_tier2_rate"] = float((c["tier"] == 2).mean()) if len(c) else float("nan")
        per_window.append(s)
    pw = pd.DataFrame(per_window)[["window_years", "n_labeled", "n_excluded", "tier0", "tier1", "tier2",
                                   "pos_rate", "tier2_rate", "last_labeled_priority_year",
                                   "common_cohort_pos_rate", "common_cohort_tier2_rate"]]

    # synthetic only: label noise introduced by linking
    from oncopatent.labels.truth import truth_links

    truth_cmp = None
    tl = truth_links(paths.synthetic_dir) if cfg.is_synthetic else None
    if tl is not None:
        truth_lab = build_labels(fams, tl, as_of, N, 0.0)
        write_parquet(truth_lab, truth_labels_path(paths, N))
        truth_cmp = compare_to_truth(lab, truth_lab)
        truth_cmp["truth_balance"] = balance_summary(truth_lab)
        if len(links) and (links["confidence"] >= 1.0).all() and truth_cmp["agreement"] == 1.0:
            truth_cmp["note"] = "links look like truth stand-ins (all confidence 1.0): label noise is zero by construction"

    metrics = {**summary, "min_link_confidence": min_conf, "as_of": str(as_of.date()),
               "n_links_used": int((links["confidence"] >= min_conf).sum()), "n_links_total": int(len(links)),
               "per_window": per_window}
    if truth_cmp is not None:
        metrics["vs_truth"] = {k: v for k, v in truth_cmp.items() if not k.startswith("_")}
    write_json(metrics, paths.stage_artifacts("labels") / f"metrics_w{N}.json")
    _write_report(cfg, paths, N, min_conf, summary, by_year, pw, truth_cmp, links, len(common))
    return {k: v for k, v in metrics.items() if k != "per_window"}


def _write_report(cfg, paths, N, min_conf, summary, by_year, pw, truth_cmp, links, n_common) -> None:
    sources = links.loc[links["confidence"] >= min_conf, "source"].value_counts().to_dict()
    body = f"""Dataset **{cfg.dataset}**, window **N = {N} years**, as-of {cfg.as_of}, links with confidence ≥ {min_conf}
({sum(sources.values()):,} of {len(links):,} links used: {sources}).

| tier | rule |
|---|---|
| 2 | linked interventional trial with start date in [priority, priority + N y] |
| 1 | linked SEC filing / press mention in the window, no trial in the window |
| 0 | no linked signal in the window and priority + N ≤ as-of |
| excluded | window not yet elapsed (tier null) |

Observational-only trials do not count as development evidence (tier 0 unless an SEC signal exists).
Excluded families still get a development score from the model (split `unlabeled`), they are just not
used for training or evaluation.

## Overall (N = {N})
{summary['n_labeled']:,} labelled families, {summary['n_excluded']:,} excluded.
Tier 0 / 1 / 2 = {summary['tier0']:,} / {summary['tier1']:,} / {summary['tier2']:,}
→ positive rate (tier ≥ 1) **{summary['pos_rate']:.1%}**, tier-2 rate {summary['tier2_rate']:.1%}.
This is a heavily imbalanced problem, so the model report leads with PR-AUC.

## Class balance per window
Longer windows label fewer (older) families. For a given family a longer window can only move it up
(0 → 1 → 2); the `common_cohort_*` columns isolate that effect by using only the {n_common:,} families
labelled under every window. The headline `pos_rate` also moves with cohort composition.

{md_table(pw)}

## Class balance by priority year (N = {N})
{md_table(by_year)}
"""
    if truth_cmp is not None:
        cm = truth_cmp["_cm"].copy()
        cm.index = [f"link tier {i}" for i in cm.index]
        cm.columns = [f"truth tier {k}" for k in cm.columns]
        tb = truth_cmp["truth_balance"]
        body += f"""
## Label noise from linking (synthetic ground truth)
The same rules applied to the *true* family→record links give the noise-free labels. Rows are the
production (link-derived) tiers, columns the truth-derived tiers, labelled families only.

{md_table(cm.reset_index().rename(columns={'index': ''}))}

Agreement {truth_cmp['agreement']:.3f}, Cohen's κ {truth_cmp['cohen_kappa']:.3f}.
Positive (tier ≥ 1) precision {truth_cmp['pos_precision']:.3f} / recall {truth_cmp['pos_recall']:.3f};
tier-2 precision {truth_cmp['tier2_precision']:.3f} / recall {truth_cmp['tier2_recall']:.3f}.
Positive rate: link labels {truth_cmp['pos_rate_link']:.1%} vs truth {truth_cmp['pos_rate_truth']:.1%}
(truth tiers 0/1/2 = {tb['tier0']}/{tb['tier1']}/{tb['tier2']}).
{('**Note:** ' + truth_cmp['note']) if truth_cmp.get('note') else ''}
"""
    body += f"""
## Caveats
- Labels are only as good as the links: missed links become false tier-0s, spurious links false positives.
- Tier 1 depends on whether the developer is a public SEC filer; private biotechs only show up via trials.
{"- Synthetic data validates the pipeline mechanics; absolute rates on real data will differ." if cfg.is_synthetic else
   "- Linkability: the strict link rule needs program evidence (a target or drug code), so families without one are"
   " almost never positive; see `06b_linkability.md`."}
"""
    write_report(paths.report("04_labels.md"), "Milestone 4 — Labels", body)
