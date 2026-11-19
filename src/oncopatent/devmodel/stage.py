"""Stage 6c - development-likelihood model (XGBoost + SHAP) with a strict temporal evaluation.

Reads (contract paths only): families, publications, family_citations, extractions, links,
labels_w{N}, and optionally leakage-safe embeddings. Writes features_w{N}, dev_scores_w{N},
shap_w{N} and artifacts/{ds}/devmodel/{metrics.json, feature_importance.json, *.png}.

Synthetic ground truth is read only inside ``_synthetic_evaluation`` (scores vs latent quality,
truth-label upper bound); it never touches features or training labels.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from oncopatent.devmodel import linkability, plots
from oncopatent.devmodel.features import (
    _embedding_features,
    choose_embedding_tag,
    compute_features,
    feature_columns,
    leaky_features,
    load_embeddings,
    read_publications_light,
    rep_publication_after_tstar,
    t_star,
)
from oncopatent.devmodel.train import (
    evaluate_models,
    evaluate_scores,
    fit_all,
    fit_xgb,
    temporal_split,
)
from oncopatent.io import read_parquet, write_json, write_parquet, write_report
from oncopatent.labels.stage import md_table

log = logging.getLogger(__name__)

PUB_COLUMNS = ["publication_number", "family_id", "country_code", "publication_date", "claims", "assignees",
               "cited_publications"]
# families.parquet also holds the full claims text (GBs on real data); the model needs none of it
FAM_COLUMNS = ["family_id", "priority_date", "n_jurisdictions", "rep_publication_number"]
EMB_COLUMNS = ("emb_max_sim_prior", "emb_mean_sim_prior", "emb_top10_sim_prior")
MAIN = "xgb_binary_weighted"


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _shap(model, X: pd.DataFrame) -> tuple[np.ndarray, float, str]:
    """TreeSHAP values in log-odds space (TreeExplainer; xgboost pred_contribs as a fallback)."""
    try:
        import shap

        expl = shap.TreeExplainer(model)
        sv = np.asarray(expl.shap_values(X))
        base = float(np.ravel(expl.expected_value)[0])
        return sv, base, "shap.TreeExplainer"
    except Exception as e:  # pragma: no cover - version-compat guard
        log.warning("shap.TreeExplainer failed (%s); using xgboost pred_contribs (exact TreeSHAP)", e)
        import xgboost as xgb

        c = model.get_booster().predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)
        return c[:, :-1], float(c[0, -1]), "xgboost.pred_contribs"


def _row(name: str, r: dict) -> dict:
    a, b = r["tier_ge1"], r["tier2"]
    ci = a.get("pr_auc_ci95")
    return {"model": name, "pr_auc": a["pr_auc"],
            "pr_auc_ci95": f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "",
            "roc_auc": a["roc_auc"], "p_at_10pct": a.get("precision_at_10pct", float("nan")),
            "lift_at_10pct": a.get("lift_at_10pct", float("nan")), "brier": a.get("brier", float("nan")),
            "pr_auc_tier2": b["pr_auc"], "roc_auc_tier2": b["roc_auc"]}


def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    d = dict(cfg["devmodel"])
    N = int(cfg["labels"]["window_years"])
    H = int(d["feature_horizon_months"])
    T = int(d["test_from_year"])
    seed = cfg.seed
    min_conf = float(cfg["labels"]["min_link_confidence"])
    art = paths.stage_artifacts("devmodel")

    fams = read_parquet(paths.families, columns=FAM_COLUMNS)
    # claims text stays on disk: a has_claims flag here, statistics streamed per row group in compute_features
    if not paths.publications.exists():
        raise FileNotFoundError(f"{paths.publications} not found - run the upstream stage first (ingest)")
    pubs = read_publications_light(paths.publications, PUB_COLUMNS)
    log.info("publications: %d rows, %d with claims (claims text streamed)", len(pubs), int(pubs["has_claims"].sum()))
    cites = read_parquet(paths.family_citations)
    ex = read_parquet(paths.extractions)
    links = read_parquet(paths.links)
    lab_path = paths.labels(N)
    if not lab_path.exists():
        raise FileNotFoundError(f"{lab_path} missing - run `python -m oncopatent run labels` with window {N}")
    labels = read_parquet(lab_path)

    # ---------------------------------------------------------------- features
    tag, cutoff, tag_reason = choose_embedding_tag(cfg, paths)
    emb = load_embeddings(paths, tag) if tag else None
    log.info("embeddings for novelty features: %s (%s)", tag, tag_reason) if tag else log.info(
        "embedding novelty skipped: %s", tag_reason)
    feats = compute_features(fams, pubs, cites, ex, links, H, min_conf, emb, claims_path=paths.publications)
    write_parquet(feats, paths.features(N))
    F = feature_columns(feats)
    df = feats.merge(labels[["family_id", "status", "tier"]], on="family_id", how="left")
    df["status"] = df["status"].fillna("excluded")
    labeled = df["status"].eq("labeled") & df["tier"].notna()
    tier_all = df["tier"].fillna(-1).astype(int).to_numpy()
    years = df["priority_year"]
    tr, te = temporal_split(years, labeled, T)
    if te.sum() == 0 or tr.sum() == 0:
        raise ValueError(f"empty temporal split (train {tr.sum()}, test {te.sum()}); check devmodel.test_from_year={T}")
    Xtr, Xte = df.loc[tr], df.loc[te]
    ytr, yte = tier_all[tr], tier_all[te]
    log.info("temporal split: train %d (%d-%d), test %d (%d-%d), unlabeled %d", tr.sum(), years[tr].min(),
             years[tr].max(), te.sum(), years[te].min(), years[te].max(), (~labeled).sum())

    # ---------------------------------------------------------------- models + baselines
    models = fit_all(Xtr, ytr, years[tr].to_numpy(), F, d, seed)
    res = evaluate_models(models, Xte, yte, ci=True, seed=seed)
    table = [_row(n, r) for n, r in res.items()]

    # deployment-realistic embargo: at t* of the first test family only windows ending by then are known
    gap = max(0, math.ceil(N - H / 12))
    emb_tb = T - gap
    tr_e, _ = temporal_split(years, labeled, T, train_before_year=emb_tb)
    embargo = None
    if tr_e.sum() > 50 and gap > 0:
        m_e = fit_xgb(df.loc[tr_e], tier_all[tr_e], years[tr_e].to_numpy(), F, "binary_weighted", d.get("xgb", {}),
                      d.get("tune_grid"), d["tier_weights"], int(d.get("val_years", 2)), seed)
        sp, s2 = m_e.predict(Xte)
        embargo = evaluate_scores(yte, sp, s2, ci=True, seed=seed)
        table.append(_row(f"{MAIN} (embargo: train < {emb_tb})", embargo))

    # ---------------------------------------------------------------- leakage demonstration
    leak = _leakage_demo(cfg, paths, d, df, fams, cites, F, tr, te, tier_all, years, seed, res[MAIN], tag, H)

    # ---------------------------------------------------------------- rolling origin
    rolling = _rolling(d, df, F, labeled, tier_all, years, seed, cutoff)

    # ---------------------------------------------------------------- scores + SHAP for all families
    main = models[MAIN]
    s_all, _ = main.predict(df)
    _, t2_all = models["xgb_multiclass"].predict(df) if "xgb_multiclass" in models else (None, None)
    split = np.where(tr, "train", np.where(te, "test", "unlabeled"))
    # labelled families outside train/test cannot exist with a single cutoff, but keep the contract explicit
    scores = pd.DataFrame({"family_id": df["family_id"], "score": s_all,
                           "score_multiclass_tier2": t2_all if t2_all is not None else np.nan,
                           "split": split, "tier": df["tier"].astype("Int64")})
    write_parquet(scores, paths.dev_scores(N))

    sv, base, shap_method = _shap(main.model, df[F])
    additivity = float(np.max(np.abs(base + sv.sum(1) - _logit(s_all))))
    long = pd.DataFrame({
        "family_id": np.repeat(df["family_id"].to_numpy(), len(F)),
        "feature": np.tile(np.array(F, dtype=object), len(df)),
        "value": df[F].to_numpy(dtype=float).ravel(),
        "shap": sv.astype(float).ravel(),
    })
    base_rows = pd.DataFrame({"family_id": df["family_id"], "feature": "__base__", "value": np.nan, "shap": base})
    write_parquet(pd.concat([long, base_rows], ignore_index=True), paths.shap_values(N))
    mean_abs = pd.Series(np.abs(sv).mean(0), index=F).sort_values(ascending=False)
    mean_abs_test = pd.Series(np.abs(sv[te]).mean(0), index=F).sort_values(ascending=False)
    gain = main.model.get_booster().get_score(importance_type="gain")
    importance = {"model": MAIN, "space": "log-odds", "base_value": base, "method": shap_method,
                  "mean_abs_shap_all": mean_abs.to_dict(), "mean_abs_shap_test": mean_abs_test.to_dict(),
                  "xgb_gain": {k: float(v) for k, v in sorted(gain.items(), key=lambda kv: -kv[1])},
                  "direction": _directions(df[F], sv)}
    write_json(importance, art / "feature_importance.json")

    # ---------------------------------------------------------------- figures
    figs = {}
    figs["beeswarm"] = plots.beeswarm_plot(sv, df[F], base, art / "shap_beeswarm.png").name
    figs["importance"] = plots.importance_plot(list(mean_abs.items()), art / "shap_importance.png").name
    curves = {n: (yte >= 1, models[n].predict(Xte)[0]) for n in (MAIN, "xgb_multiclass", "logreg", "track_record_only")
              if n in models}
    figs["pr_curve"] = plots.pr_curve_plot(curves, float((yte >= 1).mean()), art / "pr_curve_test.png").name
    figs["calibration"] = plots.calibration_plot({n: curves[n] for n in (MAIN, "xgb_multiclass", "logreg") if n in curves},
                                                 art / "calibration_test.png").name
    if rolling["rows"]:
        figs["rolling"] = plots.rolling_plot(rolling["rows"], [MAIN, "logreg", "track_record_only"],
                                             art / "rolling_origin.png").name

    # ---------------------------------------------------------------- synthetic-only evaluation
    synth = _synthetic_evaluation(cfg, paths, d, df, F, labels, scores, tr, te, years, seed, N, fams) \
        if cfg.is_synthetic else None

    metrics = {
        "dataset": cfg.dataset, "window_years": N, "feature_horizon_months": H, "test_from_year": T,
        "n_features": len(F), "features": F,
        "split": {"train": int(tr.sum()), "test": int(te.sum()), "unlabeled": int((~labeled).sum()),
                  "train_years": [int(years[tr].min()), int(years[tr].max())],
                  "test_years": [int(years[te].min()), int(years[te].max())],
                  "train_pos_rate": float((ytr >= 1).mean()), "test_pos_rate": float((yte >= 1).mean()),
                  "test_tier2_rate": float((yte == 2).mean())},
        "embeddings": {"tag": tag, "citation_cutoff": cutoff, "reason": tag_reason},
        "tuned": {n: {"params": m.params, "val_pr_auc": m.val_pr_auc} for n, m in models.items() if m.params},
        "test": res, "embargo": {"train_before_year": emb_tb, "result": embargo},
        "leakage_demo": leak, "rolling_origin": rolling,
        "shap": {"method": shap_method, "base_value": base, "additivity_max_abs_err": additivity,
                 "top": list(mean_abs.head(10).items())},
        "rep_publication_after_tstar_share": rep_publication_after_tstar(fams, pubs, H),
        "figures": figs, "synthetic": synth,
    }
    write_json(metrics, art / "metrics.json")
    _report(cfg, paths, metrics, table, mean_abs, importance, leak, rolling, synth, N, T, H)
    linkability.run(cfg)  # 06b: performance within linkable families (target or drug code)
    return {"test_pr_auc": res[MAIN]["tier_ge1"]["pr_auc"], "test_roc_auc": res[MAIN]["tier_ge1"]["roc_auc"],
            "test_prevalence": res[MAIN]["tier_ge1"]["prevalence"],
            "logreg_pr_auc": res["logreg"]["tier_ge1"]["pr_auc"],
            "multiclass_pr_auc": res.get("xgb_multiclass", {}).get("tier_ge1", {}).get("pr_auc"),
            "leak_inflation_pr_auc": leak.get("inflation_pr_auc"), "embedding_tag": tag,
            "top_shap": list(mean_abs.head(5).index)}


# ============================================================================== helpers
def _directions(X: pd.DataFrame, sv: np.ndarray) -> dict[str, float]:
    """Correlation between a feature's value and its SHAP value (sign = direction of effect)."""
    out = {}
    for i, f in enumerate(X.columns):
        x = X[f].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(sv[ok, i]) == 0:
            out[f] = 0.0
        else:
            out[f] = float(np.corrcoef(x[ok], sv[ok, i])[0, 1])
    return out


def _leakage_demo(cfg, paths, d, df, fams, cites, F, tr, te, tier_all, years, seed, clean_res, tag, H) -> dict:
    """Add deliberately leaky features and measure how much the test PR-AUC inflates (never shipped)."""
    lf = leaky_features(fams, cites)
    D = df.merge(lf, on="family_id", how="left")
    out = {"clean": {"pr_auc": clean_res["tier_ge1"]["pr_auc"], "roc_auc": clean_res["tier_ge1"]["roc_auc"],
                     "pr_auc_tier2": clean_res["tier2"]["pr_auc"]}, "variants": {}}
    variants = {"+ n_jurisdictions today": ["leak_n_jurisdictions_today"],
                "+ total forward citations": ["leak_fwd_citations_total"],
                "+ both": ["leak_n_jurisdictions_today", "leak_fwd_citations_total"]}
    # same feature set, but the jurisdiction/citation features replaced by their 'today' versions
    swap = [c for c in F if c not in ("n_jurisdictions_t", "fwd_citations_t")]
    variants["swap: as-of-t* versions replaced by 'today' versions"] = None
    for name, extra in variants.items():
        feats = (F + extra) if extra is not None else (swap + ["leak_n_jurisdictions_today", "leak_fwd_citations_total"])
        m = fit_xgb(D.loc[tr], tier_all[tr], years[tr].to_numpy(), feats, "binary_weighted", d.get("xgb", {}),
                    d.get("tune_grid"), d["tier_weights"], int(d.get("val_years", 2)), seed)
        sp, s2 = m.predict(D.loc[te])
        r = evaluate_scores(tier_all[te], sp, s2)
        out["variants"][name] = {"pr_auc": r["tier_ge1"]["pr_auc"], "roc_auc": r["tier_ge1"]["roc_auc"],
                                 "pr_auc_tier2": r["tier2"]["pr_auc"]}
    out["inflation_pr_auc"] = out["variants"]["+ both"]["pr_auc"] - out["clean"]["pr_auc"]
    # how different are the leaky versions from the as-of-t* versions?
    out["share_jurisdictions_changed_after_tstar"] = float((D["leak_n_jurisdictions_today"] != D["n_jurisdictions_t"]).mean())
    out["fwd_citations_tstar_vs_total_mean"] = [float(D["fwd_citations_t"].mean()), float(D["leak_fwd_citations_total"].mean())]

    # embeddings fine-tuned on ALL citations (the plain `finetuned` tag) - only if present, never used for real
    if paths.embedding_vectors("finetuned").exists() and paths.embedding_ids("finetuned").exists() and tag != "finetuned":
        try:
            ids, vec = load_embeddings(paths, "finetuned")
            fam = df[["family_id"]].merge(fams[["family_id", "priority_date"]], on="family_id")
            first_pub = pd.read_parquet(paths.publications, columns=["family_id", "publication_date"]).groupby(
                "family_id")["publication_date"].min()
            from oncopatent.devmodel.features import _days

            fam["_prio"] = _days(fam["priority_date"])
            fam["_tstar"] = _days(t_star(fam["priority_date"], H))
            fam["_fpub"] = _days(fam["family_id"].map(first_pub))
            ef = _embedding_features(fam, ids, vec)
            D2 = df.copy()
            for c in EMB_COLUMNS:
                if c in ef:
                    D2[c] = ef[c].to_numpy()
            feats = list(dict.fromkeys(F + [c for c in EMB_COLUMNS if c in ef]))
            m = fit_xgb(D2.loc[tr], tier_all[tr], years[tr].to_numpy(), feats, "binary_weighted", d.get("xgb", {}),
                        d.get("tune_grid"), d["tier_weights"], int(d.get("val_years", 2)), seed)
            sp, s2 = m.predict(D2.loc[te])
            r = evaluate_scores(tier_all[te], sp, s2)
            out["variants"]["embeddings fine-tuned on all citations"] = {
                "pr_auc": r["tier_ge1"]["pr_auc"], "roc_auc": r["tier_ge1"]["roc_auc"], "pr_auc_tier2": r["tier2"]["pr_auc"]}
        except Exception as e:  # pragma: no cover - optional demo
            log.warning("finetuned-embedding leakage demo skipped: %s", e)

    # random split (what the spec forbids) for contrast
    rng = np.random.default_rng(seed)
    lab_idx = np.where(tr | te)[0]
    rmask = np.zeros(len(df), bool)
    rmask[rng.choice(lab_idx, size=int(te.sum()), replace=False)] = True
    rtr = (tr | te) & ~rmask
    m = fit_xgb(df.loc[rtr], tier_all[rtr], years[rtr].to_numpy(), F, "binary_weighted", d.get("xgb", {}),
                d.get("tune_grid"), d["tier_weights"], int(d.get("val_years", 2)), seed)
    sp, s2 = m.predict(df.loc[rmask])
    r = evaluate_scores(tier_all[rmask], sp, s2)
    out["random_split"] = {"pr_auc": r["tier_ge1"]["pr_auc"], "roc_auc": r["tier_ge1"]["roc_auc"],
                           "prevalence": r["tier_ge1"]["prevalence"]}
    return out


def _rolling(d, df, F, labeled, tier_all, years, seed, emb_cutoff) -> dict:
    origins = [int(o) for o in d.get("rolling_origins", [])]
    width = int(d.get("rolling_test_years", 2))
    rows = []
    for o in origins:
        tr, te = temporal_split(years, labeled, o, test_to_year=o + width - 1)
        if tr.sum() < 100 or te.sum() < 30 or len(np.unique(tier_all[te] >= 1)) < 2:
            continue
        # embeddings fine-tuned on citations up to Y carry future signal for origins before Y: drop them there
        feats = [c for c in F if not (c.startswith("emb_") and emb_cutoff is not None and emb_cutoff > o)]
        ms = fit_all(df.loc[tr], tier_all[tr], years[tr].to_numpy(), feats, d, seed, variants=["binary_weighted"])
        ev = evaluate_models(ms, df.loc[te], tier_all[te])
        for name, r in ev.items():
            rows.append({"origin": o, "test_years": f"{o}-{o + width - 1}", "model": name, "n_train": int(tr.sum()),
                         "n_test": int(te.sum()), "prevalence": r["tier_ge1"]["prevalence"],
                         "pr_auc": r["tier_ge1"]["pr_auc"], "roc_auc": r["tier_ge1"]["roc_auc"]})
    summ = {}
    for name in {r["model"] for r in rows}:
        v = np.array([r["pr_auc"] for r in rows if r["model"] == name])
        lift = np.array([r["pr_auc"] / r["prevalence"] for r in rows if r["model"] == name])
        summ[name] = {"pr_auc_mean": float(v.mean()), "pr_auc_std": float(v.std()), "pr_auc_over_prev_mean": float(lift.mean())}
    return {"test_width_years": width, "rows": rows, "summary": summ}


def _synthetic_evaluation(cfg, paths, d, df, F, labels, scores, tr, te, years, seed, N, fams) -> dict | None:
    """EVALUATION ONLY: recovery of the latent program process and a truth-label upper bound."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    from oncopatent.labels.stage import build_labels, truth_labels_path
    from oncopatent.labels.truth import truth_links

    tf_path = paths.synthetic_dir / "truth_families.parquet"
    if not tf_path.exists():
        return None
    tf = pd.read_parquet(tf_path, columns=["family_id", "latent_quality", "is_program_seed", "program_id"])
    j = scores.merge(tf, on="family_id", how="inner")
    out = {"n": int(len(j))}
    for nm, sub in (("all", j), ("test", j[j["split"] == "test"]), ("unlabeled", j[j["split"] == "unlabeled"])):
        if len(sub) < 20:
            continue
        r = {"spearman_latent_quality": float(spearmanr(sub["score"], sub["latent_quality"]).statistic)}
        for col, key in (("is_program_seed", "auc_program_seed"), ("program_id", "auc_in_program")):
            yy = sub[col].notna() & (sub[col] != False) if col == "program_id" else sub[col].astype(bool)  # noqa: E712
            if 0 < yy.sum() < len(yy):
                r[key] = float(roc_auc_score(yy, sub["score"]))
        out[nm] = r

    # truth-label upper bound: same features, labels from the true links
    tl_path = truth_labels_path(paths, N)
    if tl_path.exists():
        truth = pd.read_parquet(tl_path)
    else:
        tl = truth_links(paths.synthetic_dir)
        if tl is None:
            return out
        truth = build_labels(fams, tl, cfg.as_of, N, 0.0)
    tt = df[["family_id"]].merge(truth[["family_id", "status", "tier"]], on="family_id", how="left")
    t_lab = tt["status"].eq("labeled") & tt["tier"].notna()
    t_tier = tt["tier"].fillna(-1).astype(int).to_numpy()
    ttr, tte = temporal_split(years, t_lab, int(d["test_from_year"]))
    m_truth = fit_xgb(df.loc[ttr], t_tier[ttr], years[ttr].to_numpy(), F, "binary_weighted", d.get("xgb", {}),
                      d.get("tune_grid"), d["tier_weights"], int(d.get("val_years", 2)), seed)
    sp_t, s2_t = m_truth.predict(df.loc[tte])
    s_link = scores["score"].to_numpy()[tte]
    out["upper_bound"] = {
        "train_truth_eval_truth": evaluate_scores(t_tier[tte], sp_t, s2_t)["tier_ge1"],
        "train_link_eval_truth": evaluate_scores(t_tier[tte], s_link, s_link)["tier_ge1"],
        "label_agreement_test": float((t_tier[tte] == scores["tier"].fillna(-1).astype(int).to_numpy()[tte]).mean()),
    }
    return out


def _leak_note(leak: dict) -> str:
    v = leak["variants"]
    lines = [f"Adding both leaky features changes test PR-AUC by **{leak['inflation_pr_auc']:+.3f}** "
             f"({leak['clean']['pr_auc']:.3f} → {v['+ both']['pr_auc']:.3f}); total forward citations alone "
             f"{v['+ total forward citations']['pr_auc'] - leak['clean']['pr_auc']:+.3f}. Forward citations keep arriving for years "
             "after t*, and program families attract them (follow-on filings cite their seed), so the all-time count "
             "partly encodes the outcome."
             + (" On this data they do not raise the score, so this leakage route does not drive the headline; "
                "they stay excluded." if leak["inflation_pr_auc"] < 0.005 else "")]
    if leak["share_jurisdictions_changed_after_tstar"] == 0:
        lines.append("Today's jurisdiction count equals the as-of-t* count for every family here (all national "
                     "publications land within the horizon), so the `+ n_jurisdictions today` row adds a duplicate "
                     f"column: its Δ ({v['+ n_jurisdictions today']['pr_auc'] - leak['clean']['pr_auc']:+.3f}) is the "
                     "run-to-run noise floor of these comparisons (column subsampling), not leakage. On real data, "
                     "national-phase entries and validations after 30–36 months make the gap real.")
    if "embeddings fine-tuned on all citations" in v:
        lines.append("The `embeddings fine-tuned on all citations` row swaps the leakage-safe embedding features for "
                     "ones computed with the plain `finetuned` encoder, whose contrastive training saw citations made "
                     "after t* (Δ PR-AUC "
                     f"{v['embeddings fine-tuned on all citations']['pr_auc'] - leak['clean']['pr_auc']:+.3f}).")
    lines.append(f"A random (non-temporal) split with the clean features gives PR-AUC {leak['random_split']['pr_auc']:.3f} "
                 f"on a test set with prevalence {leak['random_split']['prevalence']:.3f}: not comparable 1:1 (different "
                 "test families), shown only to illustrate why the spec forbids it.")
    return "\n".join(lines)


def _fmt(x, f=".3f") -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, f)


def _data_caveat(cfg) -> str:
    if cfg.is_synthetic:
        return ("- **Synthetic data:** the world is generated by a known process whose drivers overlap with our features,\n"
                "  so absolute numbers are optimistic relative to real patents. Use them to validate the pipeline and the\n"
                "  leakage controls, not as a claim about real-world predictability.\n")
    return ("- **Linkability:** a family is positive only if the linking engine ties it to a trial or deal, and the strict\n"
            "  link rule needs program evidence (usually a matching target). Target-crowding features such as\n"
            "  `target_prior_families` may therefore partly measure how *linkable* a family is, not only how likely it is\n"
            "  to be developed. `06b_linkability.md` quantifies this: within linkable families (target or drug code) the\n"
            "  model keeps most of its PR-AUC at a higher base rate, so the within-linkable numbers are the honest headline.\n")


def _report(cfg, paths, m, table, mean_abs, importance, leak, rolling, synth, N, T, H) -> None:
    sp = m["split"]
    tbl = pd.DataFrame(table)
    direction = importance["direction"]
    top = pd.DataFrame([{"feature": f, "mean_abs_shap": v,
                         "direction": "↑ raises score" if direction.get(f, 0) > 0.05 else (
                             "↓ lowers score" if direction.get(f, 0) < -0.05 else "mixed")}
                        for f, v in mean_abs.head(15).items()])
    lk = pd.DataFrame([{"variant": "clean (shipped)", **leak["clean"]}] +
                      [{"variant": k, **v} for k, v in leak["variants"].items()] +
                      [{"variant": "random split instead of temporal (clean features)",
                        "pr_auc": leak["random_split"]["pr_auc"], "roc_auc": leak["random_split"]["roc_auc"],
                        "pr_auc_tier2": float("nan")}])
    lk["Δ PR-AUC vs clean"] = lk["pr_auc"] - leak["clean"]["pr_auc"]
    roll = pd.DataFrame(rolling["rows"])
    if len(roll):
        roll = roll.rename(columns={"prevalence": "test_pos_rate"}).pivot_table(
            index=["test_years", "n_train", "n_test", "test_pos_rate"], columns="model", values="pr_auc").reset_index()
        roll.columns.name = None
    emb = m["embeddings"]
    t = m["test"]
    main, lr, mc = t[MAIN]["tier_ge1"], t["logreg"]["tier_ge1"], t["xgb_multiclass"]["tier_ge1"]
    body = f"""Dataset **{cfg.dataset}**, label window N = {N} y, features as of t* = priority + {H} months.

**Strict temporal split:** train = priority years {sp['train_years'][0]}–{sp['train_years'][1]} ({sp['train']:,} labelled
families, {sp['train_pos_rate']:.1%} positive), test = {sp['test_years'][0]}–{sp['test_years'][1]} ({sp['test']:,} families,
{sp['test_pos_rate']:.1%} tier ≥ 1, {sp['test_tier2_rate']:.1%} tier 2). Early stopping and the small depth grid use the last
{cfg.get('devmodel.val_years', 2)} training years as a time-ordered validation fold. {sp['unlabeled']:,} recent families (window not elapsed)
are scored as `unlabeled`.

Embedding novelty: **{emb['tag'] or 'skipped'}** ({emb['reason']}).

## Model comparison (test split)
PR-AUC is the primary metric (prevalence = the PR-AUC of a random ranking). `p_at_10pct` = precision in the
top-scored 10 % of test families, `lift_at_10pct` = that over prevalence. Tier-2 columns rank P(tier = 2)
(the binary models reuse their P(tier ≥ 1)). 95 % CIs are bootstrap over test families.

{md_table(tbl)}

**Headline:** XGBoost (binary, tier-weighted) PR-AUC {_fmt(main['pr_auc'])} vs {_fmt(main['prevalence'])} prevalence
(lift@10 % {_fmt(main.get('lift_at_10pct'), '.2f')}); multiclass {_fmt(mc['pr_auc'])}; logistic regression {_fmt(lr['pr_auc'])}.
The embargo row retrains only on families whose label window had closed by the first test family's t*
(what a model deployed at that time could actually have used).

Figures: `{m['figures'].get('pr_curve')}`, `{m['figures'].get('calibration')}`, `{m['figures'].get('beeswarm')}`,
`{m['figures'].get('importance')}`, `{m['figures'].get('rolling', '')}` in `artifacts/{cfg.dataset}/devmodel/`.
Note the tier-weighted binary objective upweights tier-2 families, so its probabilities run slightly high;
see the calibration plot before reading scores as probabilities.

## Rolling-origin evaluation (PR-AUC, tier ≥ 1, {rolling['test_width_years']}-year test windows)
{md_table(roll) if len(roll) else '_not enough labelled years_'}

## Leakage demonstration (not shipped)
Deliberately leaky features added to the same model and the same temporal split:
`leak_n_jurisdictions_today` = `families.n_jurisdictions` (as of today) and `leak_fwd_citations_total` = all forward
citations ever received. {leak['share_jurisdictions_changed_after_tstar']:.1%} of families gained jurisdictions after t*;
mean forward citations are {leak['fwd_citations_tstar_vs_total_mean'][0]:.2f} by t* vs {leak['fwd_citations_tstar_vs_total_mean'][1]:.2f} in total.

{md_table(lk)}

{_leak_note(leak)}

## Global feature importance (mean |SHAP|, log-odds, all families)
{md_table(top)}

Per-family SHAP values for every family (train, test and unlabelled) are in `shap_w{N}.parquet`
(long format; the `__base__` row carries the expected value, so base + Σ SHAP = logit(score);
max additivity error {m['shap']['additivity_max_abs_err']:.1e}).
"""
    if synth:
        def g(k, s="all"):
            return _fmt(synth.get(s, {}).get(k))
        ub = synth.get("upper_bound", {})
        body += f"""
## Synthetic ground truth (evaluation only)
The synthetic world draws each family's program probability from claim type, assignee size, latent quality,
jurisdictions, topic hotness, academic status and crowding. How much of that does the score recover?

| subset | Spearman(score, latent_quality) | ROC-AUC vs program seed | ROC-AUC vs any program member |
|---|---|---|---|
| all | {g('spearman_latent_quality')} | {g('auc_program_seed')} | {g('auc_in_program')} |
| test | {g('spearman_latent_quality', 'test')} | {g('auc_program_seed', 'test')} | {g('auc_in_program', 'test')} |
| unlabeled | {g('spearman_latent_quality', 'unlabeled')} | {g('auc_program_seed', 'unlabeled')} | {g('auc_in_program', 'unlabeled')} |

Truth-label upper bound (same features and split, labels built from the *true* links):
trained & evaluated on truth labels PR-AUC **{_fmt(ub.get('train_truth_eval_truth', {}).get('pr_auc'))}**
(prevalence {_fmt(ub.get('train_truth_eval_truth', {}).get('prevalence'))});
production model (trained on link labels) evaluated on truth labels PR-AUC {_fmt(ub.get('train_link_eval_truth', {}).get('pr_auc'))}.
Test-set agreement between link and truth tiers: {_fmt(ub.get('label_agreement_test'))}.
"""
    body += f"""
## Honest caveats
- **Class imbalance:** only ~{sp['test_pos_rate']:.0%} of test families are positive; read PR-AUC against that prevalence.
- **Label noise:** labels come from the linking engine; missed links look like tier 0 (see `04_labels.md`).
{_data_caveat(cfg)}- Extraction fields come from the representative publication's text; {m['rep_publication_after_tstar_share']:.1%} of
  representative publications postdate t* (see `docs/leakage_audit.md`).
- Scores for train families are in-sample; only `test` scores are out-of-sample.
"""
    write_report(paths.report("06_devmodel.md"), "Milestone 6 — Development-likelihood model", body)
