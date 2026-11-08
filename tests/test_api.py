"""FastAPI endpoints against a fixture DuckDB built once per session (in a temp dir)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def _fixtures_module():
    spec = importlib.util.spec_from_file_location("make_fixtures", ROOT / "scripts" / "make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def fixture_cfg(tmp_path_factory):
    mf = _fixtures_module()
    return mf.make_fixture_env(tmp_path_factory.mktemp("api"), n=500)


@pytest.fixture(scope="session")
def client(fixture_cfg):
    from oncopatent.api.app import create_app

    with TestClient(create_app(fixture_cfg)) as c:
        yield c


def test_health_and_meta(client):
    assert client.get("/api/health").json()["ok"] is True
    m = client.get("/api/meta").json()
    assert m["dataset"] == "fixture" and m["mode"] == "api"
    assert m["counts"]["families"] == 500
    assert "Not legal advice" in m["disclaimer"]


def test_points_columnar_and_filters(client):
    full = client.get("/api/points").json()
    assert full["n"] == full["n_total"] == 500
    assert len(full["id"]) == len(full["x"]) == len(full["score"]) == 500
    adc_idx = full["dict"]["modality"].index("adc")
    r = client.get("/api/points", params={"modality": "adc", "year_min": 2012, "year_max": 2020, "min_score": 0.2}).json()
    assert 0 < r["n"] < 500
    assert set(r["modality"]) == {adc_idx}
    assert all(2012 <= y <= 2020 for y in r["year"])
    assert all(s >= 0.2 for s in r["score"])
    cl = full["cluster"][0]
    r2 = client.get("/api/points", params={"cluster": str(cl)}).json()
    assert set(r2["cluster"]) == {cl}
    assert client.get("/api/points", params={"cluster": "x"}).status_code == 422


def test_search_target_alias(client):
    r = client.get("/api/search", params={"q": "HER-2"}).json()
    assert r["target"] == "ERBB2" and r["target_label"] == "HER2"
    assert r["total"] > 0
    assert all("ERBB2" in f["targets"] for f in r["results"] if f["match"][0] == "target")
    assert r["results"][0]["match"][0] == "target"


def test_search_assignee_and_title(client):
    pts = client.get("/api/points").json()
    assignee = pts["dict"]["assignee"][0]
    r = client.get("/api/search", params={"q": assignee.split()[0].lower()}).json()
    assert r["total"] > 0 and any("assignee" in f["match"] for f in r["results"])
    r = client.get("/api/search", params={"q": "chimeric antigen"}).json()
    assert r["total"] > 0 and all("title" in f["match"] for f in r["results"])
    assert client.get("/api/search").status_code == 422


def test_search_drug_code(client, fixture_cfg):
    import pandas as pd

    ext = pd.read_parquet(fixture_cfg.paths.extractions)
    code = next(c for cs in ext["drug_codes"] for c in cs)
    r = client.get("/api/search", params={"q": code}).json()
    assert r["total"] >= 1 and "drug code" in r["results"][0]["match"]


def test_family_matches_static_export(client, fixture_cfg):
    files = sorted((fixture_cfg.paths.web_export / "families").glob("*.json"))
    for f in files[:25]:
        static = json.loads(f.read_text(encoding="utf-8"))
        live = client.get(f"/api/families/{static['family_id']}").json()
        assert live == static
    assert client.get("/api/families/does-not-exist").status_code == 404


def test_views_match_static_export(client, fixture_cfg):
    out = fixture_cfg.paths.web_export
    for name in ("clusters", "emerging", "whitespace", "adc"):
        static = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        assert client.get(f"/api/{name}").json() == static, name
    assert client.get("/api/points").json() == json.loads((out / "points.json").read_text(encoding="utf-8"))


def test_adc_payload(client):
    a = client.get("/api/adc").json()
    assert a["available"] and a["n_adc"] > 0
    assert a["top_families"] and all(f["modality"] == "adc" for f in a["top_families"])
    scores = [f["score"] for f in a["top_families"]]
    assert scores == sorted(scores, reverse=True)


def test_cors_localhost(client):
    r = client.get("/api/meta", headers={"Origin": "http://localhost:3000"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
    r = client.get("/api/meta", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_missing_database_503(tmp_path):
    from oncopatent.api.app import create_app

    mf = _fixtures_module()
    cfg = mf.fixture_config(tmp_path)
    with TestClient(create_app(cfg)) as c:
        assert c.get("/api/meta").status_code == 503
        assert c.get("/api/health").json()["ok"] is False


def test_reexport_while_serving(tmp_path):
    """The API copies the DuckDB into memory, so a re-export can replace the file and is picked up."""
    from oncopatent.api.app import create_app
    from oncopatent.export.stage import run as run_export

    mf = _fixtures_module()
    cfg = mf.make_fixture_env(tmp_path, n=80)
    app = create_app(cfg)
    with TestClient(app) as c:
        assert c.get("/api/meta").json()["counts"]["families"] == 80
        first = app.state.holder._store
        mf.write_fixtures(cfg, n=90, seed=3)
        run_export(cfg)  # would raise PermissionError on Windows if the file were held open
        assert c.get("/api/meta").json()["counts"]["families"] == 90
        assert app.state.holder._store is not first
