"""Evaluation of the linking engine against synthetic ground truth.

Everything here may read the ``truth_*`` tables; nothing in ``engine`` / ``entities`` / ``sources`` does.

* pair level   - precision / recall / F1 of (family_id, source, record_id) against ``truth_links``.
                 Recall is over *all* truth links (a link never retrieved as a candidate counts as missed).
* family level - "does the family get >= 1 correct trial link": precision over families with >= 1
                 predicted ctgov link, recall over families with >= 1 true ctgov link.
* splits       - weights are fitted on train companies and compared on held-out companies
                 (grouped by the primary assignee's core name, so a company never straddles the split);
                 a temporal split (priority year) is reported as a robustness check.
* breakdowns   - true relationship (self / subsidiary / acquired / licensee), source, modality,
                 predicted relation path; error analysis with FP / FN categories; ablation.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from oncopatent.link import engine
from oncopatent.link.entities import core_name

log = logging.getLogger(__name__)

THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


# ----------------------------------------------------------------------------- basics
def truth_key_set(truth_links: pd.DataFrame) -> set:
    return set(zip(truth_links["family_id"], truth_links["source"], truth_links["record_id"]))


def label(cands: pd.DataFrame, truth: set) -> np.ndarray:
    return np.fromiter((k in truth for k in zip(cands["family_id"], cands["source"], cands["record_id"])),
                       dtype=bool, count=len(cands))


def prf(tp: int, n_pred: int, n_true: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": int(tp),
            "n_pred": int(n_pred), "n_true": int(n_true)}


def pair_metrics(pred: np.ndarray, y: np.ndarray, n_true: int) -> dict:
    return prf(int((pred & y).sum()), int(pred.sum()), n_true)


def family_metrics(cands: pd.DataFrame, pred: np.ndarray, y: np.ndarray, truth_links: pd.DataFrame,
                   source: str | None = "ctgov", families: set | None = None) -> dict:
    tl = truth_links if source is None else truth_links[truth_links["source"] == source]
    m = pred if source is None else pred & (cands["source"].to_numpy() == source)
    true_f = set(tl["family_id"])
    pred_f = set(cands.loc[m, "family_id"])
    ok_f = set(cands.loc[m & y, "family_id"])
    if families is not None:
        true_f, pred_f, ok_f = true_f & families, pred_f & families, ok_f & families
    return prf(len(ok_f), len(pred_f), len(true_f))


def with_time_prior(cands: pd.DataFrame, tp: dict | None) -> pd.DataFrame:
    out = cands.copy()
    out["time_score"] = np.round(engine.time_prior_from_cfg(out["program_lag_years"].to_numpy(float), tp), 4)
    return out


def best_f1(conf: np.ndarray, y: np.ndarray, n_true: int) -> dict:
    best = {"f1": -1}
    for t in THRESHOLDS:
        m = pair_metrics(conf >= t, y, n_true)
        if m["f1"] > best["f1"]:
            best = {**m, "threshold": float(t)}
    return best


def summarize(cands: pd.DataFrame, conf: np.ndarray, y: np.ndarray, truth_links: pd.DataFrame, thr: float,
              families: set | None = None) -> dict:
    """Headline numbers for one scored candidate set restricted to ``families`` (None = all)."""
    tl = truth_links if families is None else truth_links[truth_links["family_id"].isin(families)]
    n_true = len(tl)
    pred = conf >= thr
    return {
        "average_precision": round(float(average_precision_score(y, conf)) * (y.sum() / max(n_true, 1)), 4)
        if y.any() else 0.0,  # AP scaled by candidate recall: area under the PR curve vs all truth links
        "pair": pair_metrics(pred, y, n_true),
        "pair_best": best_f1(conf, y, n_true),
        "family_trial": family_metrics(cands, pred, y, tl, "ctgov", families),
        "family_any": family_metrics(cands, pred, y, tl, None, families),
        "candidate_recall": round(float(y.sum() / max(n_true, 1)), 4),
    }


def pr_curve(cands: pd.DataFrame, conf: np.ndarray, y: np.ndarray, truth_links: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in THRESHOLDS:
        pred = conf >= t
        pm = pair_metrics(pred, y, len(truth_links))
        fm = family_metrics(cands, pred, y, truth_links, "ctgov")
        rows.append({"threshold": float(t), "pair_precision": pm["precision"], "pair_recall": pm["recall"],
                     "pair_f1": pm["f1"], "family_precision": fm["precision"], "family_recall": fm["recall"],
                     "family_f1": fm["f1"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- splits
def company_groups(fams: pd.DataFrame) -> pd.Series:
    """family_id -> group key (core name of the primary assignee)."""
    return fams.set_index("family_id")["assignee_primary"].fillna("").map(core_name)


def split_families(fams: pd.DataFrame, how: str = "company", test_frac: float = 0.3, seed: int = 42,
                   test_from_year: int = 2013) -> tuple[set, set]:
    if how == "year":
        test = set(fams.loc[fams["priority_year"] >= test_from_year, "family_id"])
    else:
        g = company_groups(fams)
        groups = np.array(sorted(g.unique()))
        rng = np.random.default_rng(seed)
        test_g = set(rng.choice(groups, size=int(round(test_frac * len(groups))), replace=False))
        test = set(g.index[g.isin(test_g)])
    return set(fams["family_id"]) - test, test


# ----------------------------------------------------------------------------- truth context
def truth_context(synthetic_dir) -> dict:
    tf = pd.read_parquet(synthetic_dir / "truth_families.parquet")
    tp = pd.read_parquet(synthetic_dir / "truth_programs.parquet")
    tl = pd.read_parquet(synthetic_dir / "truth_links.parquet")
    rel = tf[["family_id", "program_id", "true_modality", "is_program_seed"]].merge(
        tp[["program_id", "relationship", "developer_company_id", "company_id"]], on="program_id", how="left")
    return {"families": tf, "programs": tp, "links": tl, "fam_rel": rel.set_index("family_id")}


def classify_fp(row, rec_codes: dict, decoy_codes: dict, truth_records: set) -> str:
    """Why a predicted link is wrong."""
    rid = row.record_id
    if rid in truth_records:
        return "real program, wrong family (sibling patent)"
    for c in rec_codes.get(rid, []):
        if c in decoy_codes:
            return "decoy program of an in-set company (in-licensed, no patent)" if decoy_codes[c] == "in_set_company" \
                else "decoy program of an external sponsor"
    return "decoy program (record names no code)"


def classify_fn(row) -> str:
    if not row.retrieved:
        return "not retrieved (no affiliation / code / target+modality block)"
    return "retrieved but below threshold"


# ----------------------------------------------------------------------------- full synthetic evaluation
def evaluate_synthetic(cands: pd.DataFrame, fams: pd.DataFrame, rec: pd.DataFrame, link_cfg: dict, paths, seed: int,
                       out_dir) -> tuple[dict, dict]:
    """Returns (metrics dict, extras: tables / chosen weights / figures for the report)."""
    ctx = truth_context(paths.synthetic_dir)
    tl = ctx["links"]
    truth = truth_key_set(tl)
    thr = float(link_cfg.get("min_confidence", 0.5))
    hand_w = dict(link_cfg["weights"])
    hand_tp = dict(link_cfg.get("time_prior", {}) or {})
    y = label(cands, truth)
    fid = cands["family_id"].to_numpy()

    # ---- weight fitting on train companies; compare on held-out companies
    results, learned = {}, {}
    for how in ("company", "year"):
        tr_f, te_f = split_families(fams, how, seed=seed)
        tr = np.isin(fid, list(tr_f))
        te = np.isin(fid, list(te_f))
        lag_prior = engine.fit_lag_prior(cands.loc[tr, "program_lag_years"].to_numpy(float), y[tr])
        c_lp = with_time_prior(cands, lag_prior)
        w_l = engine.fit_weights(cands[tr], y[tr])
        w_lp = engine.fit_weights(c_lp[tr], y[tr])
        variants = {
            "hand_set": (cands, hand_w),
            "learned_weights": (cands, w_l),
            "learned_weights+lag_prior": (c_lp, w_lp),
        }
        res = {}
        te_c = cands[te].reset_index(drop=True)
        for name, (cc, w) in variants.items():
            conf = engine.confidence(cc[te], w)
            res[name] = {"weights": w, **summarize(te_c, conf, y[te], tl, thr, te_f)}
            k = link_cfg.get("max_families_per_program")
            capped = engine.cap_per_program(cc[te].assign(confidence=conf).reset_index(drop=True), k or 3).to_numpy()
            res[name]["cap3"] = summarize(te_c, np.where(capped, conf, 0.0), y[te], tl, thr, te_f)
        results[how] = {"n_train_families": len(tr_f), "n_test_families": len(te_f),
                        "n_test_truth_links": int(tl["family_id"].isin(te_f).sum()), "variants": res}
        learned[how] = {"weights": w_l, "weights_with_lag_prior": w_lp, "lag_prior": lag_prior}

    # ---- choose default: learned only if clearly better on held-out companies
    comp = results["company"]["variants"]
    f_hand, f_learn = comp["hand_set"]["pair"]["f1"], comp["learned_weights+lag_prior"]["pair"]["f1"]
    ap_hand, ap_learn = comp["hand_set"]["average_precision"], comp["learned_weights+lag_prior"]["average_precision"]
    fam_hand, fam_learn = comp["hand_set"]["family_trial"]["f1"], comp["learned_weights+lag_prior"]["family_trial"]["f1"]
    clearly_better = (f_learn - f_hand >= 0.05) and (ap_learn >= ap_hand - 0.01) and (fam_learn >= fam_hand - 0.01)
    source = str(link_cfg.get("weights_source", "auto"))
    use_learned = clearly_better if source == "auto" else source == "learned"
    # final learned model: refit on all synthetic families (the held-out numbers above are the estimate)
    lag_all = engine.fit_lag_prior(cands["program_lag_years"].to_numpy(float), y)
    c_all = with_time_prior(cands, lag_all)
    w_all = engine.fit_weights(c_all, y)
    chosen = {"weights": w_all, "time_prior": lag_all, "source": "learned"} if use_learned else \
        {"weights": hand_w, "time_prior": hand_tp, "source": "hand_set"}
    final = c_all if use_learned else cands
    conf = engine.confidence(final, chosen["weights"])
    final = final.assign(confidence=np.round(conf, 5))
    pred = conf >= thr

    # ---- full-data metrics of the chosen model (in-sample for learned: held-out numbers are above)
    full = summarize(final, conf, y, tl, thr)
    curve = pr_curve(final, conf, y, tl)
    # held-out curves for the figure (company split)
    tr_f, te_f = split_families(fams, "company", seed=seed)
    te = np.isin(fid, list(te_f))
    tl_te = tl[tl["family_id"].isin(te_f)]
    lp = learned["company"]["lag_prior"]
    curves_te = {
        "hand_set": pr_curve(cands[te], engine.confidence(cands[te], hand_w), y[te], tl_te),
        "learned_weights+lag_prior": pr_curve(cands[te], engine.confidence(with_time_prior(cands[te], lp),
                                                                           learned["company"]["weights_with_lag_prior"]),
                                              y[te], tl_te),
    }

    # ---- breakdowns (chosen model, all families)
    fr = ctx["fam_rel"]
    tl2 = tl.assign(relationship=tl["family_id"].map(fr["relationship"]).fillna("unknown"),
                    modality=tl["family_id"].map(fr["true_modality"]).fillna("unknown"))
    cand_keys = set(zip(final["family_id"], final["source"], final["record_id"]))
    pred_keys = set(zip(final.loc[pred, "family_id"], final.loc[pred, "source"], final.loc[pred, "record_id"]))
    tl2["retrieved"] = [k in cand_keys for k in zip(tl2.family_id, tl2.source, tl2.record_id)]
    tl2["predicted"] = [k in pred_keys for k in zip(tl2.family_id, tl2.source, tl2.record_id)]
    by_rel = tl2.groupby("relationship").agg(truth_links=("predicted", "size"), candidate_recall=("retrieved", "mean"),
                                             recall=("predicted", "mean"))
    fam_true = tl2[tl2.source == "ctgov"].groupby("family_id").agg(relationship=("relationship", "first"),
                                                                   ok=("predicted", "any"))
    by_rel["family_trial_recall"] = fam_true.groupby("relationship")["ok"].mean()
    by_rel = by_rel.reset_index()

    by_source = []
    for s in ("ctgov", "sec"):
        m = final["source"].to_numpy() == s
        by_source.append({"source": s, **pair_metrics(pred & m, y & m, int((tl["source"] == s).sum()))})
    by_source = pd.DataFrame(by_source)

    final_mod = final["family_id"].map(fr["true_modality"]).fillna("non-oncology").to_numpy()
    by_mod = []
    for mod in sorted(set(tl2["modality"])):
        m = final_mod == mod
        by_mod.append({"modality": mod, **pair_metrics(pred & m, y & m, int((tl2["modality"] == mod).sum()))})
    by_mod = pd.DataFrame(by_mod)

    by_pred_rel = (pd.DataFrame({"relation": final.loc[pred, "relation"], "correct": y[pred]})
                   .groupby("relation")["correct"].agg(n_links="size", precision="mean").reset_index()
                   .sort_values("n_links", ascending=False))
    by_via = (pd.DataFrame({"via": final["via"], "y": y, "pred": pred}).groupby("via")
              .agg(candidates=("y", "size"), true=("y", "sum"), predicted=("pred", "sum"))
              .reset_index().sort_values("candidates", ascending=False))

    # ---- error analysis
    tp_ = ctx["programs"]
    decoy_codes = {}
    for r in tp_[~tp_["in_set"].astype(bool)].itertuples():
        decoy_codes[engine.code_key(r.drug_code)] = "external" if str(r.company_id).startswith("X") else "in_set_company"
    rec_codes = dict(zip(rec["record_id"], rec["codes"]))
    truth_records = set(tl["record_id"])
    fps = final[pred & ~y].copy()
    fps["category"] = [classify_fp(r, rec_codes, decoy_codes, truth_records) for r in fps.itertuples()]
    fp_cats = fps["category"].value_counts().rename_axis("category").reset_index(name="n")
    fp_cats["share"] = (fp_cats["n"] / max(len(fps), 1)).round(3)
    fns = tl2[~tl2["predicted"]].copy()
    fns["category"] = [classify_fn(r) for r in fns.itertuples()]
    fn_cats = fns.groupby(["category", "relationship"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    show_cols = ["family_id", "source", "record_id", "sponsor", "relation", "via", "assignee_score", "target_score",
                 "modality_score", "drug_code_score", "time_score", "confidence", "category"]
    fam_asg = fams.set_index("family_id")["assignee_primary"]
    fp_examples = (fps.sort_values("confidence", ascending=False)
                   .groupby("category", group_keys=False).head(3)[show_cols]
                   .assign(assignee=lambda d: d["family_id"].map(fam_asg)))
    fn_scored = fns.merge(final, on=["family_id", "source", "record_id"], how="left")
    fn_examples = (fn_scored.sort_values("confidence", ascending=False, na_position="last")
                   .groupby("category", group_keys=False).head(4)
                   [["family_id", "source", "record_id", "relationship", "category", "sponsor", "relation", "assignee_score",
                     "target_score", "modality_score", "time_score", "confidence"]]
                   .assign(assignee=lambda d: d["family_id"].map(fam_asg)))

    # ---- ablation (company split): refit LR + lag prior without each component; also zero it in hand-set
    tr_f, te_f = split_families(fams, "company", seed=seed)
    tr, te = np.isin(fid, list(tr_f)), np.isin(fid, list(te_f))
    c_lp = with_time_prior(cands, learned["company"]["lag_prior"])
    te_c = cands[te].reset_index(drop=True)
    abl = []
    for drop in [None, *engine.COMPONENTS]:
        keep = [c for c in engine.COMPONENTS if c != drop]
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(max_iter=2000).fit(c_lp.loc[tr, [f"{c}_score" for c in keep]].to_numpy(float), y[tr])
        conf_l = lr.predict_proba(c_lp.loc[te, [f"{c}_score" for c in keep]].to_numpy(float))[:, 1]
        sl = summarize(te_c, conf_l, y[te], tl, thr, te_f)
        hw = dict(hand_w, **({drop: 0.0} if drop else {}))
        sh = summarize(te_c, engine.confidence(cands[te], hw), y[te], tl, thr, te_f)
        abl.append({"dropped": drop or "(none)", "learned_AP": sl["average_precision"], "learned_best_F1": sl["pair_best"]["f1"],
                    "learned_F1@thr": sl["pair"]["f1"], "learned_family_F1@thr": sl["family_trial"]["f1"],
                    "hand_AP": sh["average_precision"], "hand_F1@thr": sh["pair"]["f1"]})
    ablation = pd.DataFrame(abl)

    metrics = {
        "threshold": thr,
        "n_candidates": len(cands), "n_links": int(pred.sum()), "n_truth_links": len(tl),
        "chosen_model": chosen["source"], "chosen_weights": chosen["weights"],
        "learned_clearly_better": bool(clearly_better),
        "full_data": full,
        "held_out": results,
        "by_relationship": by_rel.round(4).to_dict(orient="records"),
        "by_source": by_source.to_dict(orient="records"),
        "by_modality": by_mod.to_dict(orient="records"),
        "precision_by_predicted_relation": by_pred_rel.round(4).to_dict(orient="records"),
        "fp_categories": fp_cats.to_dict(orient="records"),
        "fn_categories": fn_cats.to_dict(orient="records"),
        "ablation_company_split": ablation.round(4).to_dict(orient="records"),
        "pr_curve_full": curve.to_dict(orient="records"),
    }
    extras = {"chosen": chosen, "final": final, "curve": curve, "curves_te": curves_te, "by_rel": by_rel,
              "by_source": by_source, "by_mod": by_mod, "by_pred_rel": by_pred_rel, "by_via": by_via,
              "fp_cats": fp_cats, "fn_cats": fn_cats, "fp_examples": fp_examples, "fn_examples": fn_examples,
              "ablation": ablation, "learned": learned}
    return metrics, extras


# ----------------------------------------------------------------------------- figure
def plot_pr(curves: dict[str, pd.DataFrame], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130, facecolor="#fcfcfb")
    for ax, (lvl, lbl) in zip(axes, [("pair", "Pair level (family, record)"), ("family", "Family level (>= 1 correct trial link)")]):
        ax.set_facecolor("#fcfcfb")
        for (name, c), col in zip(curves.items(), colors):
            ax.plot(c[f"{lvl}_recall"], c[f"{lvl}_precision"], color=col, lw=2, label=name, marker="o", ms=3)
            row = c.loc[(c["threshold"] - 0.5).abs().idxmin()]
            ax.scatter([row[f"{lvl}_recall"]], [row[f"{lvl}_precision"]], s=64, color=col, edgecolor="#fcfcfb", lw=2,
                       zorder=5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall", color="#52514e")
        ax.set_ylabel("Precision", color="#52514e")
        ax.set_title(lbl, fontsize=10, color="#0b0b0b", loc="left")
        ax.grid(color="#e4e3df", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#b9b8b2")
        ax.tick_params(colors="#52514e", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(title + "  (large dot = threshold 0.5)", fontsize=10, color="#0b0b0b", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
