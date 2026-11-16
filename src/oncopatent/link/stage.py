"""Stage 3 - linking: patent families -> clinical trials / SEC filings with a link confidence.

Synthetic datasets (``cfg.is_synthetic``): local synthetic sources + ``aliases_seed.csv``; the stage
also evaluates against ground truth, fits weights on train companies and compares them with the
hand-set config weights on held-out companies.
``real``: live ClinicalTrials.gov + EDGAR full-text search (cached) + ``data/aliases/company_aliases.csv``.

The gold-set evaluation on real patents is a separate entry point: ``python -m oncopatent.link.gold``.
"""

from __future__ import annotations

import logging

import pandas as pd

from oncopatent.io import df_to_markdown, read_json, read_parquet, write_json, write_parquet, write_report
from oncopatent.link import engine
from oncopatent.link.entities import EntityResolver, load_alias_table
from oncopatent.link.sources import (
    SEC_COLUMNS,
    TRIAL_COLUMNS,
    CTGovSource,
    EdgarFTSSource,
    LocalSECSource,
    LocalTrialSource,
    sec_frame,
    trials_frame,
)

log = logging.getLogger(__name__)
# what linking reads from families.parquet (skips independent_claims, inventors, ...)
FAM_COLUMNS = ["family_id", "priority_date", "assignees", "title", "abstract", "claims"]


def link_cfg(cfg) -> dict:
    lc = dict(cfg["link"])
    lc.setdefault("time_prior", {})
    lc.setdefault("relation_weights", {})
    return lc


def make_resolver(cfg, alias_path, extra=()) -> EntityResolver:
    lc = link_cfg(cfg)
    return EntityResolver(load_alias_table(alias_path, extra), fuzzy_threshold=float(lc.get("fuzzy_threshold", 92)),
                          relation_weights=lc.get("relation_weights"))


def load_reassignments(cfg, paths) -> pd.DataFrame | None:
    """Recorded patent transfers (stage ``ownership``) when ``link.use_reassignments`` and the file exists."""
    if not cfg.get("link.use_reassignments", True) or not paths.patent_reassignments.exists():
        return None
    ra = pd.read_parquet(paths.patent_reassignments)
    log.info("using %d recorded patent transfers on %d families", len(ra), ra["family_id"].nunique())
    return ra


def load_extractions(paths) -> pd.DataFrame | None:
    if paths.extractions.exists():
        ex = pd.read_parquet(paths.extractions)
        if "valid" in ex.columns and ex["valid"].notna().any():
            ex = ex[ex["valid"].fillna(True).astype(bool)]
        log.info("using extractions.parquet (%d rows) for patent-side targets/modality/codes", len(ex))
        return ex
    log.info("extractions.parquet not found - computing patent-side features with textmatch")
    return None


def learned_model_path(cfg):
    from oncopatent.paths import Paths

    syn = Paths(type(cfg)({**cfg, "project": {**cfg["project"], "dataset": "synthetic"}}))
    return syn.artifacts / "link" / "learned_model.json"


def scoring_model(cfg) -> dict:
    """Weights + time prior for non-synthetic runs: hand-set unless ``link.weights_source: learned``."""
    lc = link_cfg(cfg)
    if str(lc.get("weights_source", "auto")) == "learned" and learned_model_path(cfg).exists():
        m = read_json(learned_model_path(cfg))
        return {"weights": m["weights"], "time_prior": m["time_prior"], "source": "learned (synthetic)"}
    return {"weights": dict(lc["weights"]), "time_prior": dict(lc.get("time_prior") or {}), "source": "hand_set"}


def _contract(cands: pd.DataFrame) -> pd.DataFrame:
    out = cands[engine.CANDIDATE_COLUMNS + engine.EXTRA_COLUMNS].copy()
    out["record_date"] = pd.to_datetime(out["record_date"])
    return out.sort_values(["family_id", "confidence"], ascending=[True, False]).reset_index(drop=True)


def _write_tables(paths, trials, sec, resolver, fam, rec) -> None:
    write_parquet(trials[TRIAL_COLUMNS + ["intervention_names"]], paths.trials)
    write_parquet(sec[SEC_COLUMNS + ["counterparties"]], paths.sec_filings)
    roles: dict[str, str] = {}
    for lst in fam["assignees"]:
        for a in lst:
            roles[a] = "assignee"
    for s in rec["sponsor"].dropna():
        roles[s] = "both" if roles.get(s) == "assignee" else "sponsor"
    write_parquet(resolver.entity_table(roles), paths.company_entities)


def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    lc = link_cfg(cfg)
    fams = read_parquet(paths.families) if cfg.is_synthetic else read_parquet(paths.families, columns=FAM_COLUMNS)
    ex = load_extractions(paths)
    out_dir = paths.stage_artifacts("link")
    if cfg.is_synthetic:
        resolver = make_resolver(cfg, paths.synthetic_dir / "aliases_seed.csv")
        trials = trials_frame(LocalTrialSource(paths.synthetic_dir / "trials_raw.jsonl").all())
        sec = sec_frame(LocalSECSource(paths.synthetic_dir / "sec_raw.jsonl").all())
        cands, fam, rec = engine.link_records(fams, ex, trials, sec, resolver, lc)
        _write_tables(paths, trials, sec, resolver, fam, rec)
        if (paths.synthetic_dir / "truth_links.parquet").exists():
            return _finish_synthetic(cfg, paths, lc, cands, fams, fam, rec, out_dir)
        model = {"weights": dict(lc["weights"]), "time_prior": lc["time_prior"], "source": "hand_set"}
        return _finish_plain(cfg, paths, lc, cands, model, out_dir)
    # ---- real: live sources (bulk download + local blocking, or per-family live queries)
    resolver = make_resolver(cfg, paths.aliases_file, paths.aliases_extra)
    reassign = load_reassignments(cfg, paths)
    ctgov = CTGovSource(paths.cache / "ctgov", lc["ctgov"]["base_url"], int(lc["ctgov"].get("page_size", 100)),
                        float(lc["ctgov"].get("min_interval_s", 0.25)))
    edgar = EdgarFTSSource(paths.cache / "sec", lc["sec"]["efts_url"], lc["sec"].get("user_agent"),
                           float(lc["sec"].get("min_interval_s", 0.15))) if "sec" in lc.get("sources", []) else None
    mode = str(lc.get("retrieval", "bulk"))
    if mode == "bulk":
        from oncopatent.link.bulk import collect_bulk

        fam, trials, sec, qlog = collect_bulk(fams, ex, resolver, ctgov, edgar, lc.get("bulk") or {}, cfg.as_of,
                                              reassignments=reassign)
    elif mode == "live":
        from oncopatent.link.live import collect_records

        fam = engine.family_features(fams, ex, resolver, reassignments=reassign)
        trials, sec, qlog = collect_records(fam, resolver, ctgov, edgar, float(lc.get("max_trial_lag_years", 12)),
                                            int((lc.get("live") or {}).get("max_pages", 3)))
    else:
        raise ValueError(f"link.retrieval must be bulk or live, got {mode!r}")
    del fams
    from oncopatent.extract.trials import apply_trial_extractions, load_trial_extractions

    trials, n_tx = apply_trial_extractions(trials, load_trial_extractions(paths))
    qlog = {**qlog, "trials_with_llm_extraction": n_tx}
    rec = engine.records_frame(trials, sec, resolver)
    rec, common = engine.drop_common_names(fam, rec, lc.get("name_bridge_max_families"))
    if common:
        top = sorted(common.items(), key=lambda kv: -kv[1])[:15]
        log.info("name bridge: %d intervention names in > %s families dropped (top: %s)", len(common),
                 lc.get("name_bridge_max_families"), ", ".join(f"{n} {c}" for n, c in top))
    qlog = {**qlog, "name_bridge_dropped": len(common)}
    pairs = engine.generate_candidates(fam, rec, resolver, float(lc.get("max_trial_lag_years", 12)),
                                       bool(lc.get("use_target_modality_block", True)))
    model = scoring_model(cfg)
    lc_run = {**lc, "time_prior": model["time_prior"]}
    if lc.get("ctgov_sponsor_is_current"):
        lc_run["ctgov_sponsor_current_year"] = cfg.as_of.year
    cands = engine.score_candidates(pairs, fam, rec, resolver, lc_run, model["weights"])
    _write_tables(paths, trials, sec, resolver, fam, rec)
    return _finish_plain(cfg, paths, lc, cands, model, out_dir, extra={"live": qlog})


def _finish_plain(cfg, paths, lc, cands, model, out_dir, extra: dict | None = None) -> dict:
    thr = float(lc.get("min_confidence", 0.5))
    cands = _contract(cands)
    links = cands[engine.link_mask(cands, lc)]
    write_parquet(cands, paths.link_candidates)
    write_parquet(links.reset_index(drop=True), paths.links)
    m = {"n_candidates": len(cands), "n_links": len(links), "n_families_linked": int(links["family_id"].nunique()),
         "model": model, **(extra or {})}
    write_json(m, out_dir / "metrics.json")
    write_report(paths.report("03_linking.md"), "Milestone 3 - Linking",
                 f"Dataset **{cfg.dataset}**: {len(cands):,} scored candidates, {len(links):,} links "
                 f"(confidence >= {thr}{', party match required' if lc.get('require_party_match') else ''}) "
                 f"for {m['n_families_linked']:,} families. Model: {model['source']}.\n\n"
                 "No ground truth for this dataset here; see `python -m oncopatent.link.gold` for the real gold-set evaluation.",
                 m)
    return {k: v for k, v in m.items() if k != "model"}


def _finish_synthetic(cfg, paths, lc, cands, fams, fam, rec, out_dir) -> dict:
    from oncopatent.link import evaluate

    metrics, ex = evaluate.evaluate_synthetic(cands, fams, rec, lc, paths, cfg.seed, out_dir)
    chosen = ex["chosen"]
    final = _contract(ex["final"])
    links = final[engine.link_mask(final, lc)].reset_index(drop=True)
    write_parquet(final, paths.link_candidates)
    write_parquet(links, paths.links)
    lw = ex["learned"]
    w_all = chosen["weights"] if chosen["source"] == "learned" else None
    write_json({"weights": w_all or metrics["held_out"]["company"]["variants"]["learned_weights+lag_prior"]["weights"],
                "time_prior": chosen["time_prior"] if chosen["source"] == "learned" else lw["company"]["lag_prior"],
                "fitted_on": "synthetic candidates (all families)" if w_all else "synthetic train companies",
                "per_split": lw}, out_dir / "learned_model.json")
    write_json(metrics, out_dir / "metrics.json")
    ex["curve"].to_csv(out_dir / "pr_curve.csv", index=False)
    evaluate.plot_pr(ex["curves_te"], out_dir / "pr_curve.png", "Synthetic linking, held-out companies")
    _report_synthetic(cfg, paths, metrics, ex, links, final)
    hv = metrics["held_out"]["company"]["variants"]
    return {
        "n_candidates": metrics["n_candidates"], "n_links": len(links), "chosen_model": chosen["source"],
        "pair": metrics["full_data"]["pair"], "family_trial": metrics["full_data"]["family_trial"],
        "held_out_pair_f1": {k: v["pair"]["f1"] for k, v in hv.items()},
        "held_out_family_f1": {k: v["family_trial"]["f1"] for k, v in hv.items()},
    }


def _fmt_w(w: dict) -> str:
    return ", ".join(f"{k}={v:+.2f}" for k, v in w.items())


def _report_synthetic(cfg, paths, metrics, ex, links, final) -> None:
    hv = metrics["held_out"]["company"]["variants"]
    hy = metrics["held_out"]["year"]["variants"]
    rows = []
    for split, vv in (("company", hv), ("priority year >= 2013", hy)):
        for name, v in vv.items():
            rows.append({"split": split, "model": name, "AP": v["average_precision"], "P@thr": v["pair"]["precision"],
                         "R@thr": v["pair"]["recall"], "F1@thr": v["pair"]["f1"], "best F1": v["pair_best"]["f1"],
                         "best thr": v["pair_best"]["threshold"], "fam P": v["family_trial"]["precision"],
                         "fam R": v["family_trial"]["recall"], "fam F1": v["family_trial"]["f1"],
                         "F1 cap3": v["cap3"]["pair"]["f1"], "fam F1 cap3": v["cap3"]["family_trial"]["f1"]})
    comp = pd.DataFrame(rows)
    full = metrics["full_data"]
    w_rows = pd.DataFrame([{"model": k, **v["weights"]} for k, v in hv.items()])
    curve = ex["curve"][ex["curve"]["threshold"].isin([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])]
    fp = ex["fp_examples"].copy()
    fn = ex["fn_examples"].copy()
    thr = metrics["threshold"]
    body = f"""Dataset **{cfg.dataset}**. {metrics['n_candidates']:,} scored candidate pairs (blocked, not a cross join),
**{len(links):,} links** at confidence >= {thr}; {metrics['n_truth_links']:,} true links in the synthetic world.
Candidate generation recall: **{full['candidate_recall']:.1%}** of true links are among the candidates.

Chosen scoring model: **{metrics['chosen_model']}** (`{_fmt_w(metrics['chosen_weights'])}`).
Learned weights are adopted only if they beat the hand-set config weights on held-out companies by >= 0.05
pair F1 at the operating threshold without losing AP or family-level F1: clearly better = **{metrics['learned_clearly_better']}**.

## Headline (chosen model, all synthetic families)

| level | precision | recall | F1 |
|---|---|---|---|
| pair (family, record) | {full['pair']['precision']:.3f} | {full['pair']['recall']:.3f} | {full['pair']['f1']:.3f} |
| family: >= 1 correct trial link | {full['family_trial']['precision']:.3f} | {full['family_trial']['recall']:.3f} | {full['family_trial']['f1']:.3f} |
| family: >= 1 correct link (any source) | {full['family_any']['precision']:.3f} | {full['family_any']['recall']:.3f} | {full['family_any']['f1']:.3f} |

(For a learned model these full-data numbers are in-sample; the held-out table below is the honest estimate.)

## Hand-set vs learned weights (held out)

Weights fitted by logistic regression on train families only; evaluated on families of held-out companies
(company split, grouped by the primary assignee's core name) and, as a robustness check, on a temporal split.
`cap3` = additionally keep only the top-3 families per record (code matches always kept).

{df_to_markdown(comp)}

Weights (company split):

{df_to_markdown(w_rows)}

![PR curve](../../artifacts/{cfg.dataset}/link/pr_curve.png)

## PR over thresholds (chosen model, all families)

{df_to_markdown(curve)}

## Recall by true relationship (the licensing problem)

{df_to_markdown(ex['by_rel'])}

## Precision by predicted relation path

{df_to_markdown(ex['by_pred_rel'])}

## By source

{df_to_markdown(ex['by_source'])}

## By modality (true modality of the family)

{df_to_markdown(ex['by_mod'])}

## Candidate blocking

{df_to_markdown(ex['by_via'])}

## Ablation (company split): drop one component

`learned_*` = logistic regression refitted without the component; `hand_*` = hand-set weights with it zeroed.

{df_to_markdown(ex['ablation'])}

## Error analysis

False-positive categories:

{df_to_markdown(ex['fp_cats'])}

Highest-confidence false positives per category:

{df_to_markdown(fp, max_rows=15)}

False-negative categories:

{df_to_markdown(ex['fn_cats'])}

Example false negatives:

{df_to_markdown(fn, max_rows=16)}
"""
    small = {k: metrics[k] for k in ("threshold", "n_candidates", "n_links", "chosen_model", "chosen_weights",
                                     "learned_clearly_better")}
    small["full_data"] = {k: full[k] for k in ("pair", "family_trial", "candidate_recall", "average_precision")}
    write_report(paths.report("03_linking.md"), "Milestone 3 - Linking engine", body, small)
