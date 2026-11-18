"""GNN stage: temporal split, negatives, heuristic baselines, metrics, model/forecast shapes, contract."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from oncopatent.config import load_config
from oncopatent.embed.store import save_embeddings
from oncopatent.gnn import forecast as fc
from oncopatent.gnn import stage as gnn_stage
from oncopatent.gnn.graph import (
    NegativeSampler,
    adamic_adar,
    build_temporal_graph,
    common_neighbours,
    make_eval_set,
    preferential_attachment,
    undirected_adjacency,
)
from oncopatent.gnn.metrics import expected_hits, forecast_metrics, link_metrics
from oncopatent.gnn.model import embed_nodes, score_pairs, train_link_model

CPC = ["C07K16/32", "C07K16/28", "C07D401/14"]


def toy_world(n: int = 150, seed: int = 0, out_deg: int = 3):
    rng = np.random.default_rng(seed)
    prio = pd.Timestamp("2008-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 15 * 365, n)), unit="D")
    topic = rng.integers(0, len(CPC), n)
    fams = pd.DataFrame({"family_id": [f"F{i:04d}" for i in range(n)], "priority_date": prio,
                         "earliest_publication_date": prio + pd.Timedelta(days=548),
                         "cpc_main": [CPC[t] for t in topic]})
    rows, indeg = [], np.ones(n)
    pub = fams.earliest_publication_date.to_numpy()
    for i in range(5, n):
        earlier = np.flatnonzero(pub < fams.priority_date.to_numpy()[i])
        if not len(earlier):
            continue
        w = np.where(topic[earlier] == topic[i], 6.0, 1.0) * indeg[earlier]
        for j in rng.choice(earlier, size=min(out_deg, len(earlier)), replace=False, p=w / w.sum()):
            indeg[j] += 1
            rows.append((fams.family_id[i], fams.family_id[j], pd.Timestamp(pub[i]) + pd.Timedelta(days=int(rng.integers(0, 300)))))
    cites = pd.DataFrame(rows, columns=["citing_family_id", "cited_family_id", "citation_date"])
    emb = np.eye(len(CPC))[topic] + 0.3 * rng.normal(size=(n, len(CPC)))
    emb = np.hstack([emb, rng.normal(size=(n, 5)) * 0.1]).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return fams, cites, emb


@pytest.fixture(scope="module")
def world():
    return toy_world()


T = pd.Timestamp("2018-01-01")


def test_temporal_split(world):
    fams, cites, _ = world
    g = build_temporal_graph(fams, cites, T)
    pos = {f: i for i, f in enumerate(g.ids)}
    d = cites.set_index([cites.citing_family_id.map(pos), cites.cited_family_id.map(pos)]).citation_date
    assert (d.loc[list(zip(*g.train, strict=True))] < T).all()
    known = (fams.earliest_publication_date < T).to_numpy()
    np.testing.assert_array_equal(g.known, known)
    ex, nc = g.test["existing"], g.test["new_citing"]
    assert known[ex[0]].all() and known[ex[1]].all()
    assert (~known[nc[0]]).all() and known[nc[1]].all()
    assert (d.loc[list(zip(*ex, strict=True))] >= T).all() and (d.loc[list(zip(*nc, strict=True))] >= T).all()
    # train endpoints are known at T by construction (citation dated by the citing publication)
    assert known[g.train].all()
    n_after_known_cited = ((cites.citation_date >= T) &
                           cites.cited_family_id.map(fams.set_index("family_id").earliest_publication_date.lt(T))).sum()
    assert ex.shape[1] + nc.shape[1] == n_after_known_cited


def test_negatives_valid_and_shared(world):
    fams, cites, _ = world
    g = build_temporal_graph(fams, cites, T)
    es = make_eval_set(g, g.test["new_citing"], n_random=3, n_hard=3, seed=0)
    es2 = make_eval_set(g, g.test["new_citing"], n_random=3, n_hard=3, seed=0)
    np.testing.assert_array_equal(es.neg, es2.neg)  # deterministic -> identical for every method
    linked = set(zip(*np.vstack([*build_temporal_graph(fams, cites, pd.Timestamp("2100-01-01")).train]), strict=True))
    same = []
    for (u, v), negs in zip(es.pos.T, es.neg, strict=True):
        for k, w in enumerate(negs):
            assert g.known[w] and w != v and (u, w) not in linked and (w, u) not in linked
            assert g.prio[w] < g.prio[u]
            if es.neg_hard[k]:
                same.append(g.group[w] == g.group[v])
    assert np.mean(same) > 0.9  # hard negatives come from the cited family's CPC group (fallback: random)


def test_sampler_respects_forbidden(world):
    fams, cites, _ = world
    g = build_temporal_graph(fams, cites, T)
    u, v = g.train
    samp = NegativeSampler(g, g.known, g.all_keys)
    neg = samp.sample(u, v, np.random.default_rng(0), hard=False)
    ok = neg >= 0
    assert not np.isin(u[ok] * g.n + neg[ok], g.all_keys).any()


def test_heuristics_on_toy_graph():
    # 0-1, 0-2, 1-2, 2-3, 3-4 (undirected)
    edges = np.array([[0, 0, 1, 2, 3], [1, 2, 2, 3, 4]])
    a = undirected_adjacency(5, edges)
    u, v = np.array([0, 1, 0, 4]), np.array([3, 3, 4, 0])
    np.testing.assert_allclose(common_neighbours(a, u, v), [1, 1, 0, 0])
    # common neighbour of (0,3) is node 2 with degree 3 -> 1/log 3
    np.testing.assert_allclose(adamic_adar(a, u, v), [1 / np.log(3), 1 / np.log(3), 0, 0])
    np.testing.assert_allclose(preferential_attachment(a, u, v), [3 * 3, 3 * 3, 3 * 2, 2 * 3])


def test_metrics():
    pos = np.array([3.0, 1.0])
    neg = np.array([[1.0, 2.0], [1.0, 1.0]])
    h = expected_hits(pos, neg, [1, 2])
    # positive 0 ranks 1st; positive 1 ties with both negatives -> P(top1)=1/3, P(top2)=2/3
    assert h["hits@1"] == pytest.approx((1 + 1 / 3) / 2)
    assert h["hits@2"] == pytest.approx((1 + 2 / 3) / 2)
    m = link_metrics(np.r_[[5.0, 4.0], [0.0, 1.0, 2.0, 3.0]], 2, 2, np.array([False, True]), [1])
    assert m["auc"] == 1.0 and m["ap"] == 1.0 and m["hits@1"] == 1.0
    f = forecast_metrics(np.array([3, 2, 1, 0.0]), np.array([5, 3, 1, 0]), top_frac=0.25)
    assert f["spearman"] == pytest.approx(1.0) and f["top25pct_capture"] == pytest.approx(5 / 9)


def test_model_and_forecast_shapes(world):
    fams, cites, emb = world
    g = build_temporal_graph(fams, cites, T)
    for use_graph in (True, False):
        m, info = train_link_model(g, emb, use_graph=use_graph, hidden=16, num_layers=2, epochs=15, lr=0.01, seed=0)
        assert np.isfinite(info["final_loss"]) and info["epochs"] == 15
        h = embed_nodes(m, g, emb)
        assert h.shape == (g.n, 16)
        u, v = g.test["new_citing"]
        assert score_pairs(m, h, g, u, v).shape == (len(u),)
    pub = fams.earliest_publication_date.to_numpy().astype("datetime64[ns]")
    prox = fc.proxy_nodes(g, pub, 2)
    cand = np.flatnonzero(g.known)
    assert len(prox) and g.known[prox].all()
    dem = fc.link_demand(m, g, emb, prox, cand)
    assert dem.shape == (len(cand),) and (dem >= 0).all()
    knn = fc.embedding_knn_demand(emb, g, prox, cand, k=5)
    assert knn.shape == (len(cand),) and knn.sum() <= 5 * len(prox)
    assert fc.rescale(dem, 100).sum() == pytest.approx(100)


def test_poisson_forecaster_shapes_and_signal(world):
    fams, cites, emb = world
    g0 = build_temporal_graph(fams, cites, pd.Timestamp("2015-01-01"))
    g = build_temporal_graph(fams, cites, T)
    pos = pd.Series(np.arange(g.n), index=g.ids)
    cited = pos.reindex(cites.cited_family_id).to_numpy()
    d = cites.citation_date.to_numpy()
    y0 = fc.received(g0, cited, d, g0.cutoff, T)
    assert y0.sum() == ((d >= np.datetime64(g0.cutoff)) & (d < np.datetime64(T))).sum()
    cand = np.flatnonzero(g.known)
    realised = fc.received(g, cited, d, T, pd.Timestamp("2021-01-01"))[cand]
    for kind in ("glm", "mlp_no_graph", "graphsage"):
        m = fc.train_node_forecaster(g0, emb, y0, kind=kind, hidden=16, num_layers=1, dropout=0.0,
                                     lr=0.05, epochs=200, seed=0)
        pred = fc.predict_node_forecaster(m, g, emb, cand)
        assert pred.shape == (len(cand),) and (pred > 0).all() and np.isfinite(pred).all()
    # toy citations follow preferential attachment: the GraphSAGE forecaster must rank better than chance
    assert forecast_metrics(pred, realised)["spearman"] > 0


def test_stage_contract(tmp_path, world):
    fams, cites, emb = world
    cfg = load_config(overrides={
        "project.dataset": "toygnn", "project.as_of_date": "2024-06-30", "paths.data_root": str(tmp_path / "d"),
        "paths.artifacts_root": str(tmp_path / "a"), "paths.reports_root": str(tmp_path / "r"),
        "gnn.split_year": 2018, "gnn.epochs": 10, "gnn.hidden_dim": 16, "gnn.n_seeds": 2,
        "gnn.neg_random": 3, "gnn.neg_hard": 3}, use_env=False)
    p = cfg.paths.ensure()
    fams.to_parquet(p.families, index=False)
    cites.to_parquet(p.family_citations, index=False)
    ids = fams.family_id.tolist()
    save_embeddings(p, "base", ids, emb, {"citation_signal": "none (zero-shot)", "citation_cutoff": None})
    save_embeddings(p, "finetuned", ids, emb, {"citation_cutoff": None, "citation_signal": "all"})
    save_embeddings(p, "finetuned_pre2017", ids, emb, {"citation_cutoff": "2017-01-01", "citation_signal": "pre"})
    out = gnn_stage.run(cfg)
    assert out["feature_tag"] == "finetuned_pre2017"
    fcst = pd.read_parquet(p.gnn_forecast)
    assert list(fcst.columns) == ["family_id", "predicted_future_citations", "split_year"]
    assert fcst.family_id.is_unique and set(fcst.family_id) <= set(ids)
    assert np.isfinite(fcst.predicted_future_citations).all()
    m = json.loads((p.stage_artifacts("gnn") / "metrics.json").read_text())
    assert m["feature_tag_leakage_safe"] is True
    for s in ("existing", "new_citing"):
        r = m["link_prediction"][s]
        for meth in ("graphsage", "mlp_no_graph", "common_neighbours", "adamic_adar", "preferential_attachment",
                     "cosine_base", "cosine_finetuned_pre2017"):
            assert 0 <= r[meth]["auc"] <= 1 and "hits@10" in r[meth]
        # heuristics with no edges at a brand-new citing node are uninformative
        if s == "new_citing":
            assert r["common_neighbours"]["auc"] == pytest.approx(0.5)
    assert "recommend_gpu" in m["verdict_6b_vs_6a"]
    assert p.report("07_gnn.md").exists()


@pytest.mark.parametrize("max_pairs", [7, 50, 10**9])  # 7 < candidates: splits the candidate axis too
def test_forecast_chunking_is_exact(world, max_pairs):
    """Chunked link demand / kNN demand equal the one-shot computation (memory fix for 387k families)."""
    fams, cites, emb = world
    g = build_temporal_graph(fams, cites, T)
    m, _ = train_link_model(g, emb, use_graph=True, hidden=8, num_layers=1, epochs=3, lr=0.01, seed=0)
    pub = fams.earliest_publication_date.to_numpy().astype("datetime64[ns]")
    prox, cand = fc.proxy_nodes(g, pub, 2), np.flatnonzero(g.known)
    full = fc.link_demand(m, g, emb, prox, cand, max_pairs=len(prox) * len(cand))
    np.testing.assert_allclose(fc.link_demand(m, g, emb, prox, cand, max_pairs=max_pairs), full, rtol=1e-5)
    knn_full = fc.embedding_knn_demand(emb, g, prox, cand, k=5, max_cells=len(prox) * len(cand))
    np.testing.assert_array_equal(fc.embedding_knn_demand(emb, g, prox, cand, k=5, max_cells=max_pairs), knn_full)


def test_pair_heuristics_chunking_is_exact(world, monkeypatch):
    from oncopatent.gnn import graph as gr

    fams, cites, emb = world
    g = build_temporal_graph(fams, cites, T)
    a = gr.undirected_adjacency(g.n, g.train)
    u, v = g.test["new_citing"]
    full = [f(a, u, v) for f in (gr.common_neighbours, gr.adamic_adar)] + [gr.cosine(emb, u, v)]
    monkeypatch.setattr(gr, "PAIR_CHUNK", 3)
    monkeypatch.setattr(gr._chunked, "__defaults__", (3,))
    chunked = [f(a, u, v) for f in (gr.common_neighbours, gr.adamic_adar)] + [gr.cosine(emb, u, v)]
    for x, y in zip(full, chunked, strict=True):
        np.testing.assert_allclose(y, x, rtol=1e-6)
