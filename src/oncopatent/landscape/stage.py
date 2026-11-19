"""Stage 8 - landscape: map, clusters, labels, emergence, white space (+ synthetic validation).

Outputs (see docs/data_contracts.md §8 and docs/landscape.md):
``paths.landscape_points``, ``paths.clusters``, ``paths.neighbors``, ``paths.whitespace``,
``artifacts/{ds}/landscape/{metrics.json, *.png, europepmc_demo.csv, validation_*.csv}`` and
``reports/{ds}/08_landscape.md``.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from oncopatent.io import df_to_markdown, read_parquet, write_json, write_parquet, write_report
from oncopatent.landscape import emergence as em
from oncopatent.landscape import figures, scope
from oncopatent.landscape.inputs import load_embeddings, load_gnn_forecast, load_topics
from oncopatent.landscape.labels import LLMLabeler, label_clusters
from oncopatent.landscape.mapping import build_map, representatives, top_k_neighbors
from oncopatent.landscape.whitespace import build_whitespace
from oncopatent.vocab import MODALITY_LABELS, TARGETS

log = logging.getLogger(__name__)
FAM_COLUMNS = ["family_id", "title", "abstract", "assignee_primary", "priority_date", "priority_year",
               "earliest_publication_date", "cpc_main", "assignees"]


# ----------------------------------------------------------------------------- helpers
def _whitespace_source(cfg) -> str:
    src = str(cfg.get("landscape.whitespace.source", "auto") or "auto")
    if src == "auto":
        return "synthetic" if cfg.is_synthetic else "europepmc"
    if src not in ("synthetic", "europepmc"):
        raise ValueError(f"landscape.whitespace.source must be auto|synthetic|europepmc, got {src!r}")
    return src


def literature_counts(cfg, source: str, years: list[int]) -> pd.DataFrame:
    if source == "synthetic":
        p = cfg.paths.synthetic_dir / "literature_counts.parquet"
        return read_parquet(p)[["target", "year", "n_publications"]]
    from oncopatent.landscape.europepmc import client_from_config

    client = client_from_config(cfg)
    return client.counts(sorted(TARGETS), years, cfg.as_of)[["target", "year", "n_publications"]]


def europepmc_demo(cfg, out_path) -> dict:
    """Live Europe PMC counts for a handful of real targets (cached; resumable)."""
    from oncopatent.landscape.europepmc import client_from_config

    e = cfg.get("landscape.whitespace.europepmc", {}) or {}
    targets = list(e.get("demo_targets") or ["TACSTD2", "NECTIN4", "CLDN18", "FOLH1", "KRAS", "CDH6"])
    n_years = int(e.get("demo_years", 10))
    last = cfg.as_of.year - 1
    years = list(range(last - n_years + 1, last + 1))
    client = client_from_config(cfg)
    df = client.counts(targets, years, cfg.as_of)
    df.to_csv(out_path, index=False)
    piv = df.pivot(index="target", columns="year", values="n_publications")
    h = n_years // 2
    growth = np.log((piv[years[-h:]].sum(axis=1) + 0.5) / (piv[years[:h]].sum(axis=1) + 0.5)) / h
    return {"targets": targets, "years": [years[0], years[-1]], "n_requests": client.n_requests,
            "n_cache_hits": client.n_cache_hits, "path": str(out_path),
            "annual_log_growth_second_vs_first_half": {k: round(float(v), 3) for k, v in growth.items()},
            "totals": {k: int(v) for k, v in piv.sum(axis=1).items()}}


def _forecast_by_cluster(gnn: pd.DataFrame | None, fam_ids: list[str], labels: np.ndarray) -> pd.Series | None:
    """Mean within-dataset percentile of the GNN future-citation score per cluster (0.5 = average)."""
    if gnn is None or not len(gnn):
        return None
    g = gnn.drop_duplicates("family_id").set_index("family_id")["predicted_future_citations"]
    g = g.rank(pct=True)
    s = pd.Series(labels, index=fam_ids)
    df = pd.DataFrame({"cluster_id": s, "pct": g.reindex(s.index)})
    return df[df["cluster_id"] >= 0].groupby("cluster_id")["pct"].mean()


# ----------------------------------------------------------------------------- run
def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    art = paths.stage_artifacts("landscape")
    lc = cfg.get("landscape", {}) or {}
    n_recent = int(lc.get("emergence_recent_years", 4))
    method = str(lc.get("emergence_method", "poisson_slope"))
    lag_mode = str(lc.get("lag_handling", "exclude"))

    # real data: skip the claims text (GBs); the landscape reads titles/abstracts and dates only
    fams = read_parquet(paths.families) if cfg.is_synthetic else read_parquet(paths.families, columns=FAM_COLUMNS)
    fams["family_id"] = fams["family_id"].astype(str)
    fams = fams.sort_values("family_id").reset_index(drop=True)
    ids = fams["family_id"].tolist()

    # ---- inputs (with fallbacks)
    emb = load_embeddings(cfg, fams)
    topics, topic_src = load_topics(cfg, fams)
    topics = fams[["family_id"]].merge(topics, on="family_id", how="left")
    topics["targets"] = topics["targets"].map(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else [])
    topics["modality"] = topics["modality"].fillna("other")
    gnn = load_gnn_forecast(cfg)
    inputs = {"embeddings": emb.source, "embedding_dim": int(emb.vectors.shape[1]), "embedding_notes": emb.notes,
              "topics": topic_src, "gnn_forecast": bool(gnn is not None)}
    log.info("landscape inputs: %s", inputs)

    # ---- map, clusters, neighbours
    xy, labels, map_info = build_map(cfg, emb.vectors)
    nb = top_k_neighbors(emb.vectors, ids, int(lc.get("n_neighbors", 10)))
    write_parquet(nb, paths.neighbors)
    # noise families -> cluster of their nearest clustered neighbours (map/browsing only; stats use core labels)
    soft, assignment = scope.soft_assign(ids, labels, nb)
    points = pd.DataFrame({"family_id": ids, "x": xy[:, 0].astype(float), "y": xy[:, 1].astype(float),
                           "cluster_id": soft.astype(int), "cluster_id_core": labels.astype(int),
                           "cluster_assignment": assignment.astype(str)})
    write_parquet(points, paths.landscape_points)
    reps = representatives(emb.vectors, labels, ids, int(lc.get("n_representatives", 8)))

    # ---- labels
    labeler = str(lc.get("cluster_labeler", "rules"))
    llm = None
    if labeler == "llm":
        llc = lc.get("llm", {}) or {}
        llm = LLMLabeler(model=llc.get("model", "claude-haiku-5-5"), cache_dir=paths.cache / "cluster_labels",
                         max_tokens=llc.get("max_tokens", 1024), effort=llc.get("effort", "low"),
                         prompt_version=llc.get("prompt_version", "cluster-label-v1"))
    ft = fams[["family_id", "title", "abstract", "assignee_primary"]].merge(topics, on="family_id")
    lab_df, lab_info = label_clusters(ft, labels, reps, labeler, llm)

    # ---- emergence (publication-lag aware)
    lags = em.lag_days(fams, cfg.as_of)
    py = fams["priority_year"].astype(int)
    years_all = list(range(int(py.min()), cfg.as_of.year + 1))
    comp = em.year_completeness(years_all, cfg.as_of, lags, float(lc.get("publication_lag_months", 18)))
    plan = em.plan_years(py.unique(), comp, n_recent, lag_mode, float(lc.get("min_completeness", 0.95)),
                         float(lc.get("nowcast_min_completeness", 0.5)))
    dfc = pd.DataFrame({"cluster_id": labels, "priority_year": py})
    counts_all = em.yearly_count_matrix(dfc[dfc["cluster_id"] >= 0])
    field = dfc.groupby("priority_year").size()
    emt, em_info = em.emergence_table(counts_all, plan, field, n_recent, method)
    naive_last = cfg.as_of.year - 1
    naive = em.naive_growth(counts_all, naive_last, n_recent, method)
    naive_field = em.naive_growth(pd.DataFrame([field.reindex(range(naive_last - 2 * n_recent + 1, naive_last + 1),
                                                              fill_value=0)]), naive_last, n_recent, method).iloc[0]
    em_info.update({
        "completeness": {int(k): round(v, 4) for k, v in comp.items() if k >= plan.last_year - 1},
        "median_publication_lag_days": float(np.median(lags)) if len(lags) else None,
        "naive_last_year": naive_last,
        "naive_share_clusters_declining": float((naive < 0).mean()),
        "handled_share_clusters_declining": float((emt["growth_rate"] < 0).mean()),
        "naive_field_growth": float(naive_field),
    })

    # ---- clusters table
    fc = _forecast_by_cluster(gnn, ids, labels)
    yc = {int(c): {str(int(y)): int(n) for y, n in row.items() if n > 0} for c, row in counts_all.iterrows()}
    cl = lab_df.merge(emt, on="cluster_id", how="left")
    sizes = pd.Series(labels[labels >= 0]).value_counts()
    cl["size"] = cl["cluster_id"].map(sizes).astype(int)
    cl["representative_family_ids"] = cl["cluster_id"].map(lambda c: reps.get(int(c), []))
    cl["yearly_counts"] = cl["cluster_id"].map(lambda c: json.dumps(yc.get(int(c), {}), sort_keys=True))
    cl["forecast_citation_score"] = cl["cluster_id"].map(fc) if fc is not None else np.nan
    cl["forecast_citation_score"] = cl["forecast_citation_score"].astype(float)
    contract = ["cluster_id", "label", "size", "top_targets", "top_modalities", "top_assignees",
                "representative_family_ids", "yearly_counts", "growth_rate", "emergence_score", "emergence_rank",
                "forecast_citation_score"]
    extra = ["label_source", "rules_label", "description", "keywords", "top_target_shares", "growth_se",
             "excess_growth", "n_recent", "n_prev"]
    cl = cl[contract + extra].sort_values("emergence_rank").reset_index(drop=True)
    cl["cluster_id"] = cl["cluster_id"].astype(int)
    cl["emergence_rank"] = cl["emergence_rank"].astype(int)
    scope_lo, scope_hi = float(lc.get("scope_mixed_min", 0.2)), float(lc.get("scope_therapeutic_min", 0.5))
    cl = scope.add_cluster_columns(cl, labels, soft, scope.therapeutic_flags(topics), scope_lo, scope_hi)
    write_parquet(cl, paths.clusters)

    # ---- white space
    ws_src = _whitespace_source(cfg)
    wc = lc.get("whitespace", {}) or {}
    n_ws = int(wc.get("recent_years", 5))
    last_ws = plan.last_year
    lit_years = list(range(last_ws - 2 * n_ws + 1, last_ws + 1))
    lit = literature_counts(cfg, ws_src, lit_years)
    ws, ws_info = build_whitespace(topics, py, lit, last_ws, n_ws, ws_src, bool(wc.get("by_modality", False)),
                                   float(wc.get("density_weight", 0.0)))
    write_parquet(ws, paths.whitespace)

    # ---- Europe PMC live demo (network; cached; never fatal)
    demo = None
    if (wc.get("europepmc", {}) or {}).get("run_demo", True):
        try:
            demo = europepmc_demo(cfg, art / "europepmc_demo.csv")
        except Exception as e:
            log.warning("Europe PMC demo skipped: %s", e)
            demo = {"error": str(e)}

    # ---- validation on synthetic truth
    validation = {}
    truth_p = paths.synthetic_dir / "truth_families.parquet"
    if cfg.is_synthetic and truth_p.exists():
        from oncopatent.ingest.synthetic import BREAKOUTS, DECLINES, LIT_BOOMS
        from oncopatent.landscape.validation import validate_emergence, validate_whitespace

        truth = pd.read_parquet(truth_p)
        truth["family_id"] = truth["family_id"].astype(str)
        inten = pd.read_parquet(paths.synthetic_dir / "topic_intensity.parquet")
        vm, vt = validate_emergence(cl, pd.Series(labels, index=ids), truth, inten, plan.years, n_recent, method,
                                    BREAKOUTS, DECLINES)
        vt.to_csv(art / "validation_emergence.csv", index=False)
        wm, wt = validate_whitespace(ws, LIT_BOOMS)
        wt.to_csv(art / "validation_whitespace.csv", index=False)
        # naive (no lag handling) comparison on the same truth
        cl_naive = cl[["cluster_id", "label", "size", "growth_rate"]].copy()
        cl_naive["emergence_score"] = cl_naive["cluster_id"].map(naive) - naive_field
        cl_naive["emergence_rank"] = cl_naive["emergence_score"].rank(ascending=False, method="first").astype(int)
        nvm, _ = validate_emergence(cl_naive.assign(growth_rate=cl_naive["cluster_id"].map(naive)),
                                    pd.Series(labels, index=ids), truth, inten, plan.years, n_recent, method,
                                    BREAKOUTS, DECLINES)
        # topic extraction quality of the fallback vs truth (first target + modality)
        tt = truth.set_index("family_id").reindex(ids)
        first_t = topics["targets"].map(lambda v: v[0] if v else None).to_numpy()
        true_t = tt["true_targets"].map(lambda v: list(v)[0] if v is not None and len(v) else None).to_numpy()
        # sensitivity: estimator x lag handling, and the white-space density term
        sens_em = {}
        for meth in ("poisson_slope", "window_ratio"):
            for mode in ("exclude", "nowcast"):
                pl = em.plan_years(py.unique(), comp, n_recent, mode, float(lc.get("min_completeness", 0.95)),
                                   float(lc.get("nowcast_min_completeness", 0.5)))
                tx, _ = em.emergence_table(counts_all, pl, field, n_recent, meth)
                cx = cl[["cluster_id", "label", "size"]].merge(tx, on="cluster_id")
                mx, _ = validate_emergence(cx, pd.Series(labels, index=ids), truth, inten, pl.years, n_recent, meth,
                                           BREAKOUTS, DECLINES)
                sens_em[f"{meth}/{mode}"] = {k: mx[k] for k in ("spearman_emergence_vs_true_growth",
                                                                 "precision_at_10_breakouts", "decline_mean_percentile")}
        sens_ws = {}
        for w in (0.0, 0.1, 0.25, 0.5):
            wsx, _ = build_whitespace(topics, py, lit, last_ws, n_ws, ws_src, False, w)
            mx, _ = validate_whitespace(wsx, LIT_BOOMS)
            nbm = mx["n_lit_booms_present"]
            sens_ws[str(w)] = {f"precision_at_{nbm}": mx[f"precision_at_{nbm}_lit_booms"],
                               "auc": mx["auc_lit_boom_vs_rest"]}
        validation = {
            "emergence": vm, "whitespace": wm,
            "emergence_sensitivity": sens_em, "whitespace_density_weight_sensitivity": sens_ws,
            "emergence_naive_no_lag_handling": {k: nvm[k] for k in ("spearman_emergence_vs_true_growth",
                                                                    "precision_at_10_breakouts",
                                                                    "decline_mean_percentile")},
            "topic_accuracy": {"first_target": float(np.mean(first_t == true_t)),
                               "modality": float(np.mean(topics["modality"].to_numpy() == tt["true_modality"].to_numpy()))},
        }

    # ---- figures
    figs = {}
    try:
        figs["map_clusters"] = str(figures.map_by_cluster(points, cl, art / "map_clusters.png"))
        figs["map_modality"] = str(figures.map_by_modality(points, topics["modality"], art / "map_modality.png",
                                                           MODALITY_LABELS))
        figs["emergence"] = str(figures.emergence_chart(cl, field, plan.years, em_info["recent_window"][0],
                                                        art / "emergence.png"))
        figs["whitespace"] = str(figures.whitespace_chart(ws, art / "whitespace.png"))
    except Exception as e:  # figures must never break the data outputs
        log.warning("figure generation failed: %s", e)

    metrics = {
        "dataset": cfg.dataset, "as_of": cfg.as_of.isoformat(), "n_families": len(fams), "inputs": inputs,
        "map": {**map_info, "n_clusters": int(len(cl)), "median_cluster_size": float(cl["size"].median()),
                "largest_cluster": int(cl["size"].max()), "smallest_cluster": int(cl["size"].min()),
                "neighbors_k": int(nb.groupby("family_id").size().max()),
                "neighbor_mean_similarity": float(nb["similarity"].mean()),
                **scope.scope_info(labels, assignment, cl, scope_lo, scope_hi)},
        "labels": lab_info, "emergence": em_info, "whitespace": {"source": ws_src, **ws_info, "density_weight": float(wc.get("density_weight", 0.0)),
                                                                 "n_rows": int(len(ws))},
        "europepmc_demo": demo, "validation": validation, "figures": figs,
    }
    write_json(metrics, art / "metrics.json")
    _report(cfg, metrics, cl, ws, demo)
    return {"n_clusters": metrics["map"]["n_clusters"], "noise_fraction": round(map_info["noise_fraction"], 4),
            "embeddings": emb.source, "topics": topic_src,
            **({"spearman": round(validation["emergence"]["spearman_emergence_vs_true_growth"], 3),
                "precision_at_10_breakouts": validation["emergence"]["precision_at_10_breakouts"],
                "whitespace_auc": validation["whitespace"]["auc_lit_boom_vs_rest"]} if validation else {})}


# ----------------------------------------------------------------------------- report
def _fmt(v, f=".3f"):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)


def _scope_note(mp: dict) -> str:
    if "soft_fraction" not in mp:
        return ""
    t, c = mp["scope_thresholds"], mp["scope_counts"]
    return (f"\nSoft assignment (map and browsing only): {mp['soft_fraction']:.1%} of families are noise points assigned to "
            f"the cluster that dominates their top-{mp['neighbors_k']} neighbours; {mp['unassigned_fraction']:.1%} stay unassigned "
            f"(no clustered neighbour). Emergence and cluster sizes use core members only.\n\n"
            f"Scope (share of core members with a target or drug modality): **{c.get('therapeutic', 0)} therapeutic** "
            f"(≥ {t['therapeutic']:.0%}), **{c.get('mixed', 0)} mixed** (≥ {t['mixed']:.0%}: delivery platforms, "
            f"diagnostics), **{c.get('non_therapeutic', 0)} non-therapeutic** (devices, imaging, food extracts, assays).\n")


def _hidden_note(hidden: pd.DataFrame) -> str:
    if not len(hidden):
        return ""
    items = ", ".join(f"#{int(r.emergence_rank)} {r.label}" for r in hidden.itertuples())
    return f"\nNon-therapeutic clusters that rank in this range and are left out above: {items}.\n"


def _report(cfg, m: dict, cl: pd.DataFrame, ws: pd.DataFrame, demo: dict | None) -> None:
    e, mp, inp, v = m["emergence"], m["map"], m["inputs"], m["validation"]
    has_scope = "scope" in cl.columns
    ranked = cl.sort_values("emergence_rank")
    top_src = ranked[ranked["scope"] != "non_therapeutic"] if has_scope else ranked
    top_cols = ["emergence_rank", "label", "size", "n_prev", "n_recent", "growth_rate", "emergence_score",
                "forecast_citation_score"] + (["scope"] if has_scope else [])
    top = top_src.head(10)[top_cols].copy()
    hidden = (ranked[(ranked["scope"] == "non_therapeutic") & (ranked["emergence_rank"] <= int(top["emergence_rank"].max()))]
              if has_scope and len(top) else ranked.head(0))
    bottom = cl.tail(5)[["emergence_rank", "label", "size", "n_prev", "n_recent", "growth_rate", "emergence_score"]]
    wst = ws[ws["modality"].isna()].head(12)[["topic", "n_patents_prev", "n_patents_recent", "n_pubs_prev",
                                              "n_pubs_recent", "patent_growth", "pub_growth", "whitespace_score"]]
    body = [f"""Dataset **{m['dataset']}**, as of {m['as_of']}: {m['n_families']:,} families.

## Inputs
- Embeddings: **{inp['embeddings']}** (dim {inp['embedding_dim']}). {'; '.join(inp['embedding_notes']) or ''}
- Targets/modality: **{inp['topics']}**
- GNN forecast: {'used (forecast_citation_score = mean percentile of member families)' if inp['gnn_forecast'] else 'not available (forecast_citation_score is null)'}
- Cluster labels: {m['labels']['labeler']} ({m['labels']['n_llm']} LLM, {m['labels']['n_rules']} rules){
        ' — LLM unavailable: ' + str(m['labels'].get('llm_disabled_reason')) if m['labels'].get('llm_disabled_reason') else ''}

## Map and clusters
UMAP 2D for display; HDBSCAN on a {mp['cluster_space_dim']}D cosine UMAP.
**{mp['n_clusters']} clusters**, noise fraction **{mp['noise_fraction']:.1%}**, cluster size median
{mp['median_cluster_size']:.0f} (range {mp['smallest_cluster']}–{mp['largest_cluster']}).
Top-{mp['neighbors_k']} cosine neighbours per family (mean similarity {mp['neighbor_mean_similarity']:.3f}).
{_scope_note(mp)}
## Emergence
Method `{e['method']}` over complete priority years {e['analysis_years'][0]}–{e['analysis_years'][1]}
(recent window {e['recent_window'][0]}–{e['recent_window'][1]} vs {e['previous_window'][0]}–{e['previous_window'][1]}).
Publication lag: median {_fmt(e['median_publication_lag_days'], '.0f')} days from priority to first publication;
lag handling `{e['lag_handling']}`; excluded incomplete years: {e['excluded_incomplete_years']}
(estimated completeness {e['completeness']}). Field growth {e['field_growth']:+.3f}/yr (log);
emergence_score = empirical-Bayes-shrunk excess growth over the field (tau² = {e['tau2']:.4f}).

Lag check: with the latest calendar years taken at face value (through {e['naive_last_year']}),
{e['naive_share_clusters_declining']:.0%} of clusters would show a decline (field {e['naive_field_growth']:+.3f}/yr);
with incomplete years handled, {e['handled_share_clusters_declining']:.0%} do.

### Top-10 emerging clusters{' (excluding non-therapeutic clusters)' if has_scope else ''}
{df_to_markdown(top)}
{_hidden_note(hidden)}
### Least emergent
{df_to_markdown(bottom)}
"""]
    if v:
        ve, vw = v["emergence"], v["whitespace"]
        nv = v["emergence_naive_no_lag_handling"]
        body.append(f"""## Validation against planted synthetic truth
Topic extraction used for labels/white space vs truth: first target {v['topic_accuracy']['first_target']:.1%},
modality {v['topic_accuracy']['modality']:.1%}. Mean cluster purity (share of the dominant true topic) {ve['mean_purity']:.1%}.

| metric | lag-handled | naive (no lag handling) |
|---|---|---|
| Spearman(emergence score, true intensity growth of dominant topic) | **{_fmt(ve['spearman_emergence_vs_true_growth'])}** | {_fmt(nv['spearman_emergence_vs_true_growth'])} |
| Precision@10 vs BREAKOUTS (excluding topics that also DECLINE) | **{_fmt(ve['precision_at_10_breakouts'], '.0%')}** | {_fmt(nv['precision_at_10_breakouts'], '.0%')} |
| Mean emergence percentile of DECLINES clusters (1 = top, 0 = bottom) | **{_fmt(ve['decline_mean_percentile'], '.2f')}** | {_fmt(nv['decline_mean_percentile'], '.2f')} |

Further: Spearman of the unshrunk growth_rate {_fmt(ve['spearman_raw_growth_vs_true_growth'])};
precision@10 vs breakouts within the window {_fmt(ve['precision_at_10_recent_breakouts'], '.0%')};
breakout base rate {_fmt(ve['breakout_base_rate'], '.0%')} (oracle precision@10 when ranking by true growth
{_fmt(ve['oracle_precision_at_10_breakouts'], '.0%')}); AUC breakout vs rest {_fmt(ve['auc_breakout_vs_rest'])};
{ve['n_decline_clusters']} DECLINES clusters, {_fmt(ve['decline_share_bottom_half'], '.0%')} in the bottom half,
{_fmt(ve['decline_share_bottom_quartile'], '.0%')} in the bottom quartile.
Per-cluster detail: `artifacts/{m['dataset']}/landscape/validation_emergence.csv`.

Sensitivity (estimator / lag handling; nowcast equals exclude whenever no partially published year
reaches nowcast_min_completeness = {cfg.get('landscape.nowcast_min_completeness', 0.5)}): {json.dumps({k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in d.items()} for k, d in v['emergence_sensitivity'].items()})}

White space: planted LIT_BOOMS ranks {vw['lit_boom_ranks']};
precision@{vw['n_lit_booms_present']} = {_fmt(vw.get(f"precision_at_{vw['n_lit_booms_present']}_lit_booms"), '.0%')},
precision@10 = {_fmt(vw['precision_at_10_lit_booms'], '.0%')}, AUC = {_fmt(vw['auc_lit_boom_vs_rest'])}.
Density-term sensitivity (density_weight -> metrics): {v['whitespace_density_weight_sensitivity']}
(best AUC here at density_weight = {max(v['whitespace_density_weight_sensitivity'].items(), key=lambda kv: (kv[1]['auc'] or 0, -float(kv[0])))[0]}).
The default density_weight = 0 (pure growth gap) was set after a first look at this synthetic world and
because the density term rewards zero-patent targets with flat literature; differences between weights
are small, and any choice made on this validation set makes these numbers mildly optimistic.
""")
    w = m["whitespace"]
    body.append(f"""## White space ({w['source']} literature)
Windows {w['recent_window'][0]}–{w['recent_window'][1]} vs {w['previous_window'][0]}–{w['previous_window'][1]};
field growth patents {w['field_patent_growth']:+.3f}/yr, literature {w['field_pub_growth']:+.3f}/yr (log).
Score = shrunk literature excess growth − shrunk patent excess growth + density_weight × thinness
(density_weight = {w['density_weight']}).

{df_to_markdown(wst)}
""")
    if demo and "error" not in demo:
        body.append(f"""## Europe PMC live demo (real literature counts)
Targets {', '.join(demo['targets'])}, publication years {demo['years'][0]}–{demo['years'][1]}
(title/abstract mentions of the symbol or aliases AND cancer terms). {demo['n_requests']} live requests,
{demo['n_cache_hits']} cache hits. Totals: {demo['totals']}.
Annual log growth, second vs first half of the period: {demo['annual_log_growth_second_vs_first_half']}.
File: `{demo['path']}`.
""")
    elif demo:
        body.append(f"## Europe PMC live demo\nSkipped: {demo['error']}\n")
    if cfg.is_synthetic:
        data_caveats = """- Synthetic world: the generator stops at priority year 2024, so all later years are empty; the
  "naive" row above shows what reading such truncated years at face value does to the ranking — the
  same effect the ~18-month publication lag produces on real data.
- Clusters can mix several (target, modality) topics; validation uses each cluster's dominant true topic.
"""
    else:
        data_caveats = f"""- Unclustered families: HDBSCAN leaves {m['map']['noise_fraction']:.0%} of families as noise. Most get a *soft*
  cluster from their nearest neighbours for the map and browsing (flagged `cluster_assignment = soft`), but
  emergence, sizes and labels use core members only, so they describe the denser part of the field.
- Scope: the oncology filter keeps any family whose text is about cancer, so some clusters are not drug
  programs (diet and food extracts, surgical and imaging devices, diagnostics). They are flagged
  `non_therapeutic` from the share of members with a target or drug modality (a heuristic: a drug platform
  described without target or modality can land in `mixed` or below), and the top-10 table leaves them out.
- Clusters can mix several (target, modality) topics; the label names the dominant ones.
"""
    body.append("""## Caveats
""" + data_caveats + """- Growth is measured on priority years and relative to the whole field, so "emergent" means faster
  than oncology filings overall, not merely growing.
- White space compares counts, not inventive scope: a thin patent count can mean freedom to operate,
  a scientific dead end, or simply that patents use different vocabulary than papers. Not legal advice.
- Real literature counts use title/abstract matching of symbols and aliases; ambiguous short aliases are
  dropped (`landscape.europepmc.EXCLUDE_TERMS`), which under-counts some targets (e.g. MET, KIT).
""")
    write_report(cfg.paths.report("08_landscape.md"), "Milestone 8 — Landscape", "\n".join(body))
