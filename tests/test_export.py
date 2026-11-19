"""Export stage: DuckDB + static JSON built from the fixture dataset (in a temp dir)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import duckdb
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _fixtures_module():
    spec = importlib.util.spec_from_file_location("make_fixtures", ROOT / "scripts" / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mf = _fixtures_module()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return mf.make_fixture_env(tmp_path_factory.mktemp("export"), n=400)


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def test_fixtures_refuse_non_fixture_dataset(tmp_path):
    cfg = mf.load_config(overrides={"project.dataset": "synthetic", "paths.data_root": str(tmp_path)})
    with pytest.raises(SystemExit):
        mf.write_fixtures(cfg, n=10)


def test_duckdb_tables(env):
    con = duckdb.connect(str(env.paths.duckdb), read_only=True)
    try:
        tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
        expected = {"families", "extractions", "links", "trials", "sec_filings", "labels", "dev_scores", "shap", "features",
                    "landscape_points", "clusters", "neighbors", "whitespace", "gnn_forecast", "family_summary", "export_meta"}
        assert expected <= tables
        n_fam = con.execute("select count(*) from families").fetchone()[0]
        n_sum = con.execute("select count(*) from family_summary").fetchone()[0]
        assert n_fam == n_sum == 400
    finally:
        con.close()


def test_static_export_files(env):
    out = env.paths.web_export
    for f in ("meta.json", "points.json", "clusters.json", "emerging.json", "whitespace.json", "adc.json", "search.json"):
        assert (out / f).exists(), f
    meta = _load(out / "meta.json")
    assert meta["dataset"] == "fixture" and meta["is_synthetic"] is True
    assert meta["window_years"] == 5
    assert meta["disclaimer"].startswith("Research software")
    assert meta["tables_missing"] == []
    assert all(meta["views"].values())
    pts = _load(out / "points.json")
    n = pts["n"]
    for col in ("id", "x", "y", "cluster", "modality", "score", "year", "target", "assignee", "tier"):
        assert len(pts[col]) == n, col
    assert max(pts["modality"]) < len(pts["dict"]["modality"])
    assert max(pts["assignee"]) < len(pts["dict"]["assignee"])
    fam_files = list((out / "families").glob("*.json"))
    assert len(fam_files) == 400
    assert (env.paths.report("10_export.md")).exists()


def test_family_detail_consistency(env):
    """SHAP contributions + base value reproduce the score's logit; links carry component scores."""
    out = env.paths.web_export / "families"
    checked = 0
    for f in sorted(out.glob("*.json")):
        d = _load(f)
        sc = d["score"]
        assert sc is not None
        total = sc["base_value"] + sum(c["shap"] for c in sc["contributions"]) + (sc["other"]["shap"] if sc["other"] else 0)
        assert math.isclose(total, sc["logit"], abs_tol=1e-3)
        for link in d["links"]:
            assert 0 <= link["confidence"] <= 1
            assert set(link["components"]) == {"assignee", "target", "modality", "drug_code", "time"}
            assert link["above_threshold"] is True
        if d["extraction"]["modality"] != "adc":
            assert d["extraction"]["payload"] is None
        assert len(d["neighbors"]) <= 10
        checked += 1
    assert checked == 400


def test_adc_and_clusters(env):
    adc = _load(env.paths.web_export / "adc.json")
    assert adc["available"] and adc["n_adc"] > 0
    assert sum(p["n"] for p in adc["payloads"]) == adc["n_adc"]
    m = adc["payload_target"]
    assert len(m["values"]) == len(m["rows"]) and all(len(r) == len(m["cols"]) for r in m["values"])
    clusters = _load(env.paths.web_export / "clusters.json")
    assert clusters and all(c["centroid"] is not None for c in clusters)
    ranks = [c["emergence_rank"] for c in clusters]
    assert ranks == sorted(ranks)


def test_missing_optional_tables(tmp_path):
    """Only families + extractions + points: export must still succeed and record what is missing."""
    cfg = mf.make_fixture_env(tmp_path, n=120, export=False)
    p = cfg.paths
    w = p.window
    for path in (p.gnn_forecast, p.whitespace, p.shap_values(w), p.clusters, p.links, p.link_candidates, p.labels(w),
                 p.dev_scores(w), p.neighbors, p.trials, p.sec_filings):
        path.unlink()
    from oncopatent.export.stage import run

    metrics = run(cfg)
    assert {"gnn_forecast", "whitespace", "shap", "clusters", "links", "dev_scores"} <= set(metrics["tables_missing"])
    meta = _load(p.web_export / "meta.json")
    assert meta["views"]["whitespace"] is False and meta["views"]["gnn"] is False and meta["views"]["scores"] is False
    assert _load(p.web_export / "whitespace.json")["available"] is False
    clusters = _load(p.web_export / "clusters.json")  # derived from the points
    assert clusters and clusters[0]["label"].startswith("Cluster")
    fam = _load(next((p.web_export / "families").glob("*.json")))
    assert fam["score"] is None and fam["links"] == [] and fam["neighbors"] == []


def test_copy_to_web(tmp_path):
    dst = tmp_path / "public_data"
    cfg = mf.make_fixture_env(tmp_path, n=60, **{"export.copy_to_web": True, "export.web_public_dir": str(dst)})
    assert (dst / "meta.json").exists() and len(list((dst / "families").glob("*.json"))) == 60
    assert cfg.paths.web_export.exists()


def test_bulk_export_matches_single_family_api(env):
    """The chunked static export (small chunks here) builds the same page as the per-family API path,
    including the unlinked-candidate count kept in link_candidate_counts."""
    from oncopatent.export.store import Store

    store = Store.open(env.paths.duckdb, read_only=True)
    try:
        assert store.has("link_candidate_counts")
        bulk = {f["family_id"]: f for f in store.iter_families(chunk=37)}
        assert len(bulk) == len(store.summary)
        for fid in sorted(bulk)[::25]:
            assert json.loads(json.dumps(bulk[fid], default=str)) == json.loads(json.dumps(store.family(fid), default=str)), fid
    finally:
        store.close()
