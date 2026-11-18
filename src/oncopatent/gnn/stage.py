"""Stage 7 - citation-graph GNN (spec 6b): temporal link prediction + future-citation forecast.

Backtest at T = gnn.split_year: train on citations dated < T, test on citations dated >= T (settings
`existing` and `new_citing`, see gnn/graph.py), with one shared negative set for every method:
GraphSAGE, the same model without message passing (MLP), embedding cosine (base, fine-tuned
leakage-safe), common neighbours, Adamic-Adar, and preferential attachment.
Node features come from a leakage-safe embedding tag (`finetuned_pre{Y}` with Y <= T) so neither the
GNN nor the cosine baseline has seen a test citation.

Forecast: validated on the backtest (predicted vs realised citations in [T, T + horizon)), then a
production model is retrained on all citations up to as_of and written to `paths.gnn_forecast`.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from oncopatent.embed.encoders import setup_torch
from oncopatent.embed.store import aligned, available_tags, leakage_safe_tag, load_embeddings, resolve_tag
from oncopatent.gnn import forecast as fc
from oncopatent.gnn.graph import (
    adamic_adar,
    build_temporal_graph,
    common_neighbours,
    cosine,
    make_eval_set,
    preferential_attachment,
    undirected_adjacency,
)
from oncopatent.gnn.metrics import forecast_metrics, link_metrics
from oncopatent.gnn.model import embed_nodes, score_pairs, train_link_model
from oncopatent.io import df_to_markdown, read_parquet, write_json, write_parquet, write_report

log = logging.getLogger(__name__)

SETTINGS = ("existing", "new_citing")


FAM_COLUMNS = ["family_id", "priority_date", "earliest_publication_date", "cpc_main"]


def _emb(paths, tag: str, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    eids, vecs, meta = load_embeddings(paths, tag)
    return aligned(eids, vecs, ids), meta


def _cutoff_ok(meta: dict, cutoff: pd.Timestamp) -> bool:
    """True if the embedding carried no citation signal from on/after the cutoff."""
    if str(meta.get("citation_signal", "")).startswith("none"):
        return True
    c = meta.get("citation_cutoff")
    return c is not None and pd.Timestamp(c) <= cutoff


def _mean_std(runs: list[dict]) -> dict:
    out = {}
    for k in runs[0]:
        vals = [r[k] for r in runs]
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            out[k] = float(np.mean(vals))
            if len(vals) > 1 and k not in ("n_pos", "neg_per_pos"):
                out[f"{k}_std"] = float(np.std(vals))
        else:
            out[k] = vals[0]
    return out


def _years(h: float) -> pd.Timedelta:
    return pd.Timedelta(days=int(h * 365.25))


def run(cfg) -> dict:
    t_stage = time.time()
    paths = cfg.paths.ensure()
    gc = cfg["gnn"]
    setup_torch(gc.get("device", "auto"), gc.get("cpu_threads", 8))  # small graph: CPU tensors throughout
    out_dir = paths.stage_artifacts("gnn")
    T = pd.Timestamp(year=int(gc["split_year"]), month=1, day=1)
    H = float(gc.get("forecast_horizon_years", 3))
    seeds = [cfg.seed + i for i in range(int(gc.get("n_seeds", 3)))]
    ks = [int(k) for k in gc.get("hits_ks", [1, 5, 10])]
    max_prox = gc.get("max_proxies")
    agg = gc.get("forecast_aggregation", "odds")
    hp = dict(hidden=int(gc["hidden_dim"]), num_layers=int(gc["num_layers"]), epochs=int(gc["epochs"]),
              lr=float(gc["lr"]), dropout=float(gc.get("dropout", 0.2)),
              isolate_frac=float(gc.get("isolate_fraction", 0.15)), sup_frac=float(gc.get("supervision_fraction", 0.2)))

    fams = read_parquet(paths.families, columns=FAM_COLUMNS).reset_index(drop=True)  # no text: ~20 GB otherwise
    fams["family_id"] = fams.family_id.astype(str)
    cites = read_parquet(paths.family_citations)
    g = build_temporal_graph(fams, cites, T, recent_years=H)
    pub = fams.earliest_publication_date.to_numpy().astype("datetime64[ns]")

    # ---------------------------------------------------------------- features (leakage-safe)
    feat_tag = gc.get("embedding_tag") or leakage_safe_tag(cfg, T.year)
    x_feat, feat_meta = _emb(paths, feat_tag, g.ids)
    feat_safe = _cutoff_ok(feat_meta, T)
    if not feat_safe:
        log.warning("embedding tag %s has citation signal after %s: backtest is LEAKY", feat_tag, T.date())
    x_base, _ = _emb(paths, "base", g.ids)
    log.info("features: %s (leakage-safe=%s, dim %d); %d nodes, %d known at %s, %d train edges, test %s",
             feat_tag, feat_safe, x_feat.shape[1], g.n, int(g.known.sum()), T.date(), g.train.shape[1],
             {s: int(e.shape[1]) for s, e in g.test.items()})

    # ---------------------------------------------------------------- link prediction backtest
    n_rand, n_hard = int(gc.get("neg_random", 10)), int(gc.get("neg_hard", 10))
    evals = {s: make_eval_set(g, g.test[s], n_rand, n_hard, cfg.seed) for s in SETTINGS}
    A = undirected_adjacency(g.n, g.train)
    heuristics = {
        "common_neighbours": lambda u, v: common_neighbours(A, u, v),
        "adamic_adar": lambda u, v: adamic_adar(A, u, v),
        "preferential_attachment": lambda u, v: preferential_attachment(A, u, v),
        "cosine_base": lambda u, v: cosine(x_base, u, v),
    }
    if feat_tag != "base":
        heuristics[f"cosine_{feat_tag}"] = lambda u, v: cosine(x_feat, u, v)
    leaky_ref = None
    if "finetuned" in available_tags(paths) and feat_tag != "finetuned":
        x_leak, _ = _emb(paths, "finetuned", g.ids)
        leaky_ref = "cosine_finetuned_LEAKY_reference"
        heuristics[leaky_ref] = lambda u, v: cosine(x_leak, u, v)

    results: dict[str, dict[str, dict]] = {s: {} for s in SETTINGS}
    for s, es in evals.items():
        u, v = es.pairs()
        for name, fn in heuristics.items():
            results[s][name] = link_metrics(fn(u, v), es.pos.shape[1], es.neg.shape[1], es.neg_hard, ks)

    learned = {"mlp_no_graph": False, "graphsage": True}
    models: dict[str, list] = {k: [] for k in learned}
    train_info: dict[str, list] = {k: [] for k in learned}
    t_learn = time.time()
    for name, use_graph in learned.items():
        runs = {s: [] for s in SETTINGS}
        for sd in seeds:
            m, info = train_link_model(g, x_feat, use_graph=use_graph, seed=sd, **hp)
            models[name].append(m)
            train_info[name].append(info)
            h = embed_nodes(m, g, x_feat)
            for s, es in evals.items():
                u, v = es.pairs()
                runs[s].append(link_metrics(score_pairs(m, h, g, u, v), es.pos.shape[1], es.neg.shape[1],
                                            es.neg_hard, ks))
        for s in SETTINGS:
            results[s][name] = _mean_std(runs[s])
        log.info("%s: %s", name, {s: round(results[s][name]["auc"], 3) for s in SETTINGS})
    learn_s = time.time() - t_learn

    # ---------------------------------------------------------------- forecast backtest
    cand = np.flatnonzero(g.known)
    proxies = fc.proxy_nodes(g, pub, float(gc.get("proxy_years", 2)), max_prox, cfg.seed)
    d = cites.citation_date.to_numpy()
    pos = pd.Series(np.arange(g.n), index=g.ids)
    cited_idx = pos.reindex(cites.cited_family_id.astype(str)).to_numpy()
    in_win = (d >= np.datetime64(T)) & (d < np.datetime64(T + _years(H)))
    realised = np.bincount(cited_idx[in_win].astype(int), minlength=g.n)[cand]
    prev_win = (d < np.datetime64(T)) & (d >= np.datetime64(T - _years(H)))
    total_prev = float(prev_win.sum())
    indeg_T = np.bincount(g.train[1], minlength=g.n)[cand].astype(float)
    recent_indeg = np.bincount(cited_idx[prev_win].astype(int), minlength=g.n)[cand].astype(float)
    method = gc.get("forecast_method", "poisson")
    fscores: dict[str, np.ndarray] = {}
    # (a) node-level Poisson forecasters: fit on the graph at T0 = T - H against citations received in
    #     [T0, T), applied at T. Features must not encode the fit window: embedding cutoff <= T0.
    T0 = T - _years(H)
    g0 = build_temporal_graph(fams, cites, T0, recent_years=H)
    target0 = fc.received(g0, cited_idx, d, T0, T)
    fc_tag = gc.get("forecast_embedding_tag") or leakage_safe_tag(cfg, T0.year)
    x_fc, _ = _emb(paths, fc_tag, g.ids)
    fhp = dict(hidden=hp["hidden"], num_layers=hp["num_layers"], dropout=hp["dropout"],
               lr=float(gc.get("forecast_lr", 0.003)), epochs=int(gc.get("forecast_epochs", 500)))
    for kind in ("graphsage", "mlp_no_graph", "glm"):
        khp = {**fhp, "lr": max(fhp["lr"], 0.05)} if kind == "glm" else fhp  # linear model: converge fully
        preds = [fc.predict_node_forecaster(fc.train_node_forecaster(g0, x_fc, target0, kind=kind, seed=sd, **khp),
                                            g, x_fc, cand) for sd in (seeds if kind != "glm" else seeds[:1])]
        fscores["poisson_" + ("glm_counts_only" if kind == "glm" else kind)] = np.mean(preds, axis=0)
    # (b) link-model demand: summed link odds from proxy citers
    fscores["link_demand_graphsage"] = np.mean(
        [fc.link_demand(m, g, x_feat, proxies, cand, aggregation=agg) for m in models["graphsage"]], axis=0)
    fscores["link_demand_mlp_no_graph"] = np.mean(
        [fc.link_demand(m, g, x_feat, proxies, cand, aggregation=agg) for m in models["mlp_no_graph"]], axis=0)
    # (c) simple baselines
    fscores[f"embedding_knn_{feat_tag}"] = fc.embedding_knn_demand(x_feat, g, proxies, cand)
    if feat_tag != "base":
        fscores["embedding_knn_base"] = fc.embedding_knn_demand(x_base, g, proxies, cand)
    fscores["in_degree_at_T"] = indeg_T
    fscores[f"in_degree_last_{H:g}y"] = recent_indeg
    gnn_key = f"{method}_graphsage"
    # Poisson forecasts are already expected counts; the others are rescaled to last period's volume
    as_counts = {k: (v if k.startswith("poisson_") else fc.rescale(v, total_prev)) for k, v in fscores.items()}
    fmetrics = {k: forecast_metrics(v, realised) for k, v in as_counts.items()}
    gs_pred = as_counts[gnn_key]
    by_decile = (pd.DataFrame({"pred": gs_pred, "realised": realised})
                 .assign(decile=lambda x: pd.qcut(x.pred.rank(method="first"), 10, labels=False) + 1)
                 .groupby("decile").agg(mean_pred=("pred", "mean"), mean_realised=("realised", "mean")).reset_index())
    write_parquet(pd.DataFrame({"family_id": g.ids[cand], "predicted_future_citations": gs_pred,
                                "realised_citations": realised, "split_year": T.year}),
                  out_dir / "backtest_forecast.parquet")
    calibration = {"predicted_total": float(gs_pred.sum()), "realised_total": float(realised.sum())}

    # ---------------------------------------------------------------- production forecast
    t_prod = time.time()
    as_of = pd.Timestamp(cfg.as_of) + pd.Timedelta(days=1)
    gp = build_temporal_graph(fams, cites, as_of, recent_years=H)
    pc = np.flatnonzero(gp.known)
    if method == "poisson":
        T0p = as_of - _years(H)
        g0p = build_temporal_graph(fams, cites, T0p, recent_years=H)
        tgt_p = fc.received(g0p, cited_idx, d, T0p, as_of)
        prod_tag = gc.get("forecast_embedding_tag") or leakage_safe_tag(cfg, T0p.year)
        x_prod, _ = _emb(paths, prod_tag, gp.ids)
        prod_pred = np.mean([fc.predict_node_forecaster(
            fc.train_node_forecaster(g0p, x_prod, tgt_p, kind="graphsage", seed=sd, **fhp), gp, x_prod, pc)
            for sd in seeds], axis=0)
        pprox = np.zeros(0, int)
    else:
        prod_tag = resolve_tag(cfg)
        x_prod, _ = _emb(paths, prod_tag, gp.ids)
        pprox = fc.proxy_nodes(gp, pub, float(gc.get("proxy_years", 2)), max_prox, cfg.seed)
        d_prev = (d < np.datetime64(as_of)) & (d >= np.datetime64(as_of - _years(H)))
        prod_scores = []
        for sd in seeds:
            m, _ = train_link_model(gp, x_prod, use_graph=True, seed=sd, **hp)
            prod_scores.append(fc.link_demand(m, gp, x_prod, pprox, pc, aggregation=agg))
        prod_pred = fc.rescale(np.mean(prod_scores, axis=0), float(d_prev.sum()))
    forecast = pd.DataFrame({"family_id": gp.ids[pc], "predicted_future_citations": prod_pred.astype(float),
                             "split_year": int(cfg.as_of.year)})
    write_parquet(forecast, paths.gnn_forecast)
    prod_s = time.time() - t_prod

    # ---------------------------------------------------------------- 6b vs 6a verdict
    gs_fit = float(np.mean([i["seconds"] for i in train_info["graphsage"]]))
    verdict = _verdict(results, fmetrics, gnn_key, feat_tag, float(gc.get("decision_margin_auc", 0.02)), gs_fit,
                       g.n, int(g.train.shape[1]))
    metrics = {
        "split_year": T.year, "cutoff": T.date(), "known_nodes_at_T": int(g.known.sum()), "n_nodes": g.n,
        "n_train_edges": int(g.train.shape[1]), "test_edges": {s: int(g.test[s].shape[1]) for s in SETTINGS},
        "eval_positives": {s: int(e.pos.shape[1]) for s, e in evals.items()},
        "negatives_per_positive": {"random": n_rand, "hard_same_cpc": n_hard},
        "feature_tag": feat_tag, "feature_tag_leakage_safe": feat_safe,
        "feature_meta_cutoff": feat_meta.get("citation_cutoff"),
        "hyperparams": hp, "seeds": seeds, "link_prediction": results, "train_info": train_info,
        "forecast_backtest": {"horizon_years": H, "method": method, "gnn_forecast": gnn_key,
                              "poisson_fit_window": [T0.date(), T.date()], "poisson_feature_tag": fc_tag,
                              "link_demand_aggregation": agg, "n_proxies": int(len(proxies)), "metrics": fmetrics,
                              "graphsage_calibration": calibration,
                              "graphsage_by_decile": by_decile.to_dict(orient="records")},
        "production_forecast": {"method": method, "tag": prod_tag, "cutoff": as_of.date(), "n_families": len(forecast),
                                "n_proxies": int(len(pprox)), "seconds": round(prod_s, 1)},
        "verdict_6b_vs_6a": verdict,
        "timings_s": {"learned_models_backtest": round(learn_s, 1), "production": round(prod_s, 1),
                      "stage": round(time.time() - t_stage, 1)},
    }
    write_json(metrics, out_dir / "metrics.json")
    _report(cfg, paths, metrics, by_decile, ks, leaky_ref)
    return {"feature_tag": feat_tag, "graphsage_auc_new_citing": results["new_citing"]["graphsage"]["auc"],
            "graphsage_auc_existing": results["existing"]["graphsage"]["auc"],
            "forecast_spearman": fmetrics[gnn_key]["spearman"],
            "adds_value_over_6a": verdict["adds_value_over_6a"], "recommend_gpu_for_6b": verdict["recommend_gpu"],
            "wall_clock_s": metrics["timings_s"]["stage"]}


def _verdict(results: dict, fmetrics: dict, gnn_key: str, feat_tag: str, margin: float, gnn_fit_s: float,
             n_nodes: int, n_edges: int) -> dict:
    """Three separate questions: does GraphSAGE beat the best 6a-only alternative (fine-tuned cosine, or
    the same model without message passing) by `margin` AUC in every setting; does its forecast beat
    every simpler forecast; and does it need a GPU at all."""
    six_a = [k for k in (f"cosine_{feat_tag}", "mlp_no_graph") if k in next(iter(results.values()))]
    out: dict = {"margin_auc": margin, "settings": {}}
    for s, r in results.items():
        best_a = max(six_a, key=lambda k: r[k]["auc"])
        others = [k for k in r if k != "graphsage" and "LEAKY" not in k]
        best_any = max(others, key=lambda k: r[k]["auc"])
        gs = r["graphsage"]
        out["settings"][s] = {
            "graphsage_auc": gs["auc"], "best_6a_only": best_a, "best_6a_only_auc": r[best_a]["auc"],
            "delta_auc_vs_6a": gs["auc"] - r[best_a]["auc"], "delta_ap_vs_6a": gs["ap"] - r[best_a]["ap"],
            "delta_hits10_vs_6a": gs.get("hits@10", np.nan) - r[best_a].get("hits@10", np.nan),
            "best_non_gnn": best_any, "delta_auc_vs_best_non_gnn": gs["auc"] - r[best_any]["auc"]}
    f_other = {k: v["spearman"] for k, v in fmetrics.items() if "graphsage" not in k}
    best_f = max(f_other, key=f_other.get)
    twin = gnn_key.replace("graphsage", "mlp_no_graph")
    out["forecast"] = {"gnn_forecast": gnn_key, "graphsage_spearman": fmetrics[gnn_key]["spearman"],
                       "best_other": best_f, "best_other_spearman": f_other[best_f],
                       "delta_spearman": fmetrics[gnn_key]["spearman"] - f_other[best_f],
                       "delta_spearman_vs_6a_twin": fmetrics[gnn_key]["spearman"] - fmetrics[twin]["spearman"]}
    out["adds_value_over_6a"] = bool(all(v["delta_auc_vs_6a"] >= margin for v in out["settings"].values()))
    out["forecast_beats_simple"] = bool(out["forecast"]["delta_spearman"] > 0)  # any gain; the report applies a margin
    # full-batch GraphSAGE cost is ~linear in edges; a GPU only pays off once a CPU fit takes many minutes
    out["gnn_fit_seconds_cpu"] = round(gnn_fit_s, 1)
    out["graph_size"] = {"nodes": n_nodes, "train_edges": n_edges}
    out["needs_gpu"] = bool(gnn_fit_s > 600)
    out["recommend_gpu"] = bool(out["adds_value_over_6a"] and out["needs_gpu"])
    return out


def _report(cfg, paths, m: dict, by_decile: pd.DataFrame, ks: list[int], leaky_ref: str | None) -> None:
    cols = ["auc", "ap", "auc_random_neg", "auc_hard_neg", *(f"hits@{k}" for k in ks), "mrr"]

    def table(s: str) -> str:
        rows = []
        for name, r in sorted(m["link_prediction"][s].items(), key=lambda kv: -kv[1]["auc"]):
            row = {"method": name}
            for c in cols:
                row[c] = (f"{r[c]:.3f} ± {r[c + '_std']:.3f}" if c + "_std" in r else f"{r[c]:.3f}") if c in r else ""
            rows.append(row)
        return df_to_markdown(pd.DataFrame(rows))

    fm = m["forecast_backtest"]["metrics"]
    frows = [{"forecast": k, **{kk: vv for kk, vv in v.items() if kk != "n_families"}}
             for k, v in sorted(fm.items(), key=lambda kv: -kv[1]["spearman"])]
    v = m["verdict_6b_vs_6a"]
    vs = v["settings"]
    va = v["adds_value_over_6a"]
    fmargin = float(cfg["gnn"].get("forecast_margin_spearman", 0.02))
    d_f = v["forecast"]["delta_spearman"]
    vf = d_f >= fmargin
    if vf:
        f_line = f"- **Forecast: the GraphSAGE forecast beats every simpler forecast** (Δ Spearman {d_f:+.3f} ≥ {fmargin})."
    elif d_f > 0:
        f_line = (f"- **Forecast: no meaningful gain.** The GraphSAGE forecast is ahead of `{v['forecast']['best_other']}` "
                  f"by only Δ Spearman {d_f:+.3f} (< {fmargin}); treat the two as equivalent.")
    else:
        f_line = (f"- **Forecast: the GraphSAGE forecast does *not* beat `{v['forecast']['best_other']}`** "
                  f"(Δ Spearman {d_f:+.3f}). Use the simple one for ranking families by future citations.")
    if va:
        rec_text = ("**Recommendation:** keep 6b. Its link-prediction lift over the fine-tuned embeddings clears the margin"
                    + (", and its forecast is the best ranking." if vf else "; for the forecast a simpler model is as good."))
    elif vf:
        rec_text = ("**Recommendation:** use 6b for the citation forecast only; for link prediction the leakage-safe "
                    "fine-tuned cosine is as good.")
    else:
        rec_text = ("**Recommendation:** 6b does not earn its place on this data. The citation graph adds nothing "
                    "measurable over the fine-tuned embeddings: use their cosine for link prediction and the same "
                    "forecaster without message passing for ranking. Keep 6b as a documented negative result; any "
                    "further GPU budget is better spent on 6a (the encoder).")
    rec = "\n".join([
        ("- **Link prediction: 6b adds value over 6a.** GraphSAGE beats the best 6a-only method by at least "
         f"{v['margin_auc']} AUC in both settings." if va else
         "- **Link prediction: 6b does not add enough over 6a.** GraphSAGE misses the "
         f"{v['margin_auc']} AUC margin over the best 6a-only method in at least one setting."),
        f_line,
        (f"- **GPU: not needed for training.** A GraphSAGE link-model fit takes {v['gnn_fit_seconds_cpu']:.0f}s on CPU "
         f"({v['graph_size']['nodes']:,} nodes, {v['graph_size']['train_edges']:,} training edges); the whole stage "
         f"took {m['timings_s']['stage'] / 3600:.1f} h, mostly forecast fitting and scoring." if not v["needs_gpu"] else
         f"- **GPU: would speed this up** (a CPU fit takes {v['gnn_fit_seconds_cpu']:.0f}s)."),
        "",
        rec_text,
    ])
    leak_note = (f"\n`{leaky_ref}` uses the `finetuned` embeddings (trained on all citations, including the test "
                 "period). It is shown only to quantify leakage and is excluded from every comparison.\n") if leaky_ref else ""
    tl = m["timings_s"]
    cal = m["forecast_backtest"]["graphsage_calibration"]
    ratio = cal["predicted_total"] / max(cal["realised_total"], 1e-9)
    top = by_decile.iloc[-1]
    level_note = (f"it runs high, mostly in the top decile: {top.mean_pred:.1f} predicted vs {top.mean_realised:.1f} realised"
                  if ratio > 1.05 else "it runs low" if ratio < 0.95 else "the level happens to be close")
    neg = m["negatives_per_positive"]
    fb = m["forecast_backtest"]

    def bullet(s: str) -> str:
        x = vs[s]
        return (f"- `{s}`: GraphSAGE AUC {x['graphsage_auc']:.3f} vs best 6a-only (`{x['best_6a_only']}`) "
                f"{x['best_6a_only_auc']:.3f}: ΔAUC {x['delta_auc_vs_6a']:+.3f}, ΔAP {x['delta_ap_vs_6a']:+.3f}, "
                f"Δhits@10 {x['delta_hits10_vs_6a']:+.3f} (vs best non-GNN `{x['best_non_gnn']}`: "
                f"ΔAUC {x['delta_auc_vs_best_non_gnn']:+.3f}).")

    body = f"""Dataset **{cfg.dataset}**. Temporal split at **T = {m['cutoff']}**: {m['n_train_edges']:,} training citations
(dated < T) among {m['known_nodes_at_T']:,} families known (published) at T, out of {m['n_nodes']:,} nodes.
Node features: `{m['feature_tag']}` embeddings (leakage-safe: **{m['feature_tag_leakage_safe']}**, citation cutoff
{m['feature_meta_cutoff']}) + log in-degree, log recent in-degree (last {fb['horizon_years']:g}y) and log out-degree in
the training graph. The decoder also sees the priority gap between the two families.
Negatives (shared by all methods): {neg['random']} random + {neg['hard_same_cpc']} same-CPC-main-group per positive,
earlier priority than the citing family, never linked to it. hits@k and MRR rank each positive against its own
{neg['random'] + neg['hard_same_cpc']} negatives (expected value under random tie-breaking). Learned models: mean ± std
over {len(m['seeds'])} seeds.
{leak_note}
## Setting `existing`: both families known at T ({m['eval_positives']['existing']:,} test citations)

{table('existing')}

## Setting `new_citing`: future filing cites a family known at T ({m['eval_positives']['new_citing']:,} test citations)
Structural heuristics have no edges for a brand-new node: CN/AA are constant and PA reduces to the cited node's degree.

{table('new_citing')}

## Forecast validation (backtest)
Every forecast is made at T and scored against the citations actually received in [T, T + {fb['horizon_years']:g}y)
by the {m['known_nodes_at_T']:,} families known at T.
- `poisson_*`: node-level Poisson regression of new incoming citations, fitted on the graph at
  T0 = {fb['poisson_fit_window'][0]} against citations received in [T0, T), then applied at T. Features: `{fb['poisson_feature_tag']}`
  embeddings (citation cutoff <= T0, so they do not encode the fit window) + log in-degree / recent in-degree /
  out-degree + age. `glm_counts_only` uses no embeddings and no graph.
- `link_demand_*`: summed link odds from {fb['n_proxies']:,} proxy citers (families published in the 2 years before T,
  each encoded as a brand-new node), rescaled to last period's citation volume.
- `embedding_knn_*`: how many proxies have the family among their top-50 cosine neighbours (6a only).

The headline GNN forecast is `{fb['gnn_forecast']}`. Calibration: predicted total {fb['graphsage_calibration']['predicted_total']:.0f}
vs realised {fb['graphsage_calibration']['realised_total']:.0f} (ratio {ratio:.2f}). The fit window differs from the test window, so
the level is not calibrated ({level_note}); the ranking is what counts.

{df_to_markdown(pd.DataFrame(frows))}

GraphSAGE forecast deciles (1 = lowest):

{df_to_markdown(by_decile, floatfmt=".2f")}

## Does 6b add enough over 6a to justify GPU time?
6a-only = the same features without message passing (`mlp_no_graph`), or plain fine-tuned cosine.

{bullet('existing')}
{bullet('new_citing')}
- Forecast Spearman: `{v['forecast']['gnn_forecast']}` {v['forecast']['graphsage_spearman']:.3f} vs best non-GNN forecast
  `{v['forecast']['best_other']}` {v['forecast']['best_other_spearman']:.3f} (Δ {v['forecast']['delta_spearman']:+.3f}); vs the same
  forecaster without message passing (6a-only): Δ {v['forecast']['delta_spearman_vs_6a_twin']:+.3f}.

{rec}

## Production forecast
`{paths.gnn_forecast.name}`: {m['production_forecast']['n_families']:,} families, method `{m['production_forecast']['method']}`.
GraphSAGE refitted on all data up to {m['production_forecast']['cutoff']} with `{m['production_forecast']['tag']}` features,
{len(m['seeds'])}-seed average. `predicted_future_citations` = expected new in-subset citations over the next
{fb['horizon_years']:g} years.

Runtime (CPU): learned models in the backtest ({len(m['seeds'])} seeds × 2 models) {tl['learned_models_backtest']:.0f}s,
production {tl['production']:.0f}s, whole stage {tl['stage']:.0f}s.
"""
    write_report(paths.report("07_gnn.md"), "Milestone 7 — Citation-graph GNN", body)
