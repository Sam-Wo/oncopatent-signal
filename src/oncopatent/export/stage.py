"""Export stage: processed parquet -> DuckDB (for the API) + static JSON (for a static-hosted site).

    python -m oncopatent run export
    python -m oncopatent run export --set export.copy_to_web=true   # also refresh web/public/data

Outputs
- ``cfg.paths.duckdb``: one table per processed parquet that exists (window-specific tables are
  stored under window-independent names: ``labels``, ``dev_scores``, ``shap``, ``features``), plus
  ``family_summary`` (one denormalised row per family) and ``export_meta`` (key -> JSON).
- ``cfg.paths.web_export``: ``meta.json``, ``points.json``, ``clusters.json``, ``emerging.json``,
  ``whitespace.json``, ``adc.json``, ``search.json`` and ``families/{family_id}.json``.

Only ``families`` is required; every other table is optional and recorded as missing.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import duckdb
import pandas as pd

from oncopatent.config import REPO_ROOT
from oncopatent.export.store import META_TABLE, SUMMARY_TABLE, Store, as_list, clean, target_label
from oncopatent.io import df_to_markdown, write_report
from oncopatent.vocab import MODALITIES, MODALITY_LABELS

log = logging.getLogger("oncopatent.export")

STATIC_FILES = ("meta.json", "points.json", "clusters.json", "emerging.json", "whitespace.json", "adc.json", "search.json")


def table_sources(cfg) -> dict[str, tuple[Path, bool]]:
    """DuckDB table name -> (parquet path, required)."""
    p = cfg.paths
    w = p.window
    return {
        "families": (p.families, True),
        "family_citations": (p.family_citations, False),
        "extractions": (p.extractions, False),
        "trials": (p.trials, False),
        "sec_filings": (p.sec_filings, False),
        "company_entities": (p.company_entities, False),
        "link_candidates": (p.link_candidates, False),
        "links": (p.links, False),
        "labels": (p.labels(w), False),
        "features": (p.features(w), False),
        "dev_scores": (p.dev_scores(w), False),
        "shap": (p.shap_values(w), False),
        "gnn_forecast": (p.gnn_forecast, False),
        "landscape_points": (p.landscape_points, False),
        "clusters": (p.clusters, False),
        "neighbors": (p.neighbors, False),
        "whitespace": (p.whitespace, False),
    }


def web_public_dir(cfg) -> Path:
    d = Path(cfg.get("export.web_public_dir", "web/public/data"))
    return d if d.is_absolute() else REPO_ROOT / d


def _sql_str(p: Path) -> str:
    return "'" + str(p).replace("\\", "/").replace("'", "''") + "'"


# --------------------------------------------------------------------------------------
# family_summary
# --------------------------------------------------------------------------------------


def build_summary(con: duckdb.DuckDBPyConnection, present: set[str]) -> pd.DataFrame:
    fam = con.execute(
        "select family_id, title, assignee_primary, assignees, priority_date, priority_year, rep_publication_number from families"
    ).df()
    fam["family_id"] = fam["family_id"].astype(str)
    fam = fam.drop_duplicates("family_id")
    fam = fam[fam["family_id"] != "-1"]  # Google Patents placeholder for "no family" (older ingests grouped these)
    if fam["priority_year"].isna().any() and "priority_date" in fam:
        fam["priority_year"] = fam["priority_year"].fillna(pd.to_datetime(fam["priority_date"]).dt.year)

    def left(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        other = other.copy()
        other["family_id"] = other["family_id"].astype(str)
        return df.merge(other.drop_duplicates("family_id"), on="family_id", how="left")

    s = fam.rename(columns={"assignee_primary": "assignee"})
    if "extractions" in present:
        s = left(s, con.execute("select family_id, targets, modality, payload, linker, indications, claim_type, drug_codes, "
                                "extractor, prompt_version, valid from extractions").df())
    else:
        for c in ("targets", "indications", "drug_codes"):
            s[c] = [[] for _ in range(len(s))]
        for c in ("modality", "payload", "linker", "claim_type", "extractor", "prompt_version", "valid"):
            s[c] = None
    if "landscape_points" in present:
        s = left(s, con.execute("select family_id, x, y, cluster_id from landscape_points").df())
    else:
        s["x"] = s["y"] = s["cluster_id"] = None
    if "dev_scores" in present:
        s = left(s, con.execute("select family_id, score, split, tier as score_tier from dev_scores").df())
    else:
        s["score"] = s["split"] = s["score_tier"] = None
    if "labels" in present:
        s = left(s, con.execute("select family_id, status as label_status, tier from labels").df())
    else:
        s["label_status"] = None
        s["tier"] = s["score_tier"]
    s = s.drop(columns=["score_tier"])
    if "gnn_forecast" in present:
        s = left(s, con.execute("select family_id, predicted_future_citations as forecast from gnn_forecast").df())
    else:
        s["forecast"] = None

    for c in ("targets", "indications", "drug_codes", "assignees"):
        s[c] = s[c].map(lambda v: [str(x) for x in as_list(v)])
    s["top_target"] = s["targets"].map(lambda ts: ts[0] if ts else None)
    s["assignees_text"] = s.apply(lambda r: " | ".join([r["assignee"] or ""] + [a for a in r["assignees"] if a != r["assignee"]]).lower(),
                                  axis=1)
    s["score"] = pd.to_numeric(s["score"], errors="coerce")
    s["forecast"] = pd.to_numeric(s["forecast"], errors="coerce")
    s["x"] = pd.to_numeric(s["x"], errors="coerce")
    s["y"] = pd.to_numeric(s["y"], errors="coerce")
    s["cluster_id"] = pd.to_numeric(s["cluster_id"], errors="coerce").astype("Int64")
    s["tier"] = pd.to_numeric(s["tier"], errors="coerce").astype("Int64")
    s["priority_year"] = pd.to_numeric(s["priority_year"], errors="coerce").astype("Int64")
    s["score_pct"] = s["score"].rank(pct=True)
    s["forecast_pct"] = s["forecast"].rank(pct=True)
    return s.sort_values("family_id").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# DuckDB
# --------------------------------------------------------------------------------------


def _limit_duckdb(cfg, con, tmp_dir: Path) -> None:
    """DuckDB defaults to 80% of RAM; cap it and let large sorts spill to disk instead."""
    limit = str(cfg.get("export.duckdb_memory_limit", "4GB"))
    if not re.fullmatch(r"\d+(\.\d+)?\s*(KB|MB|GB|KiB|MiB|GiB)", limit, flags=re.IGNORECASE):
        raise ValueError(f"export.duckdb_memory_limit must look like '4GB', got {limit!r}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"set memory_limit = '{limit}'")
    con.execute(f"set temp_directory = {_sql_str(tmp_dir)}")
    con.execute("set preserve_insertion_order = false")


def build_duckdb(cfg, db_path: Path) -> tuple[dict, list[str], list[str]]:
    sources = table_sources(cfg)
    present, missing = [], []
    counts: dict[str, int] = {}
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    _limit_duckdb(cfg, con, db_path.parent / "duckdb_tmp")
    k_cand = int(cfg.get("export.max_candidates_per_family", 10))
    links_path = sources["links"][0]
    try:
        for name, (path, required) in sources.items():
            if not path.exists():
                if required:
                    raise FileNotFoundError(f"{path} not found - the export needs at least the ingest stage output")
                missing.append(name)
                continue
            if name == "link_candidates":
                # pages show the top few *unlinked* candidates and how many there are; the full table is
                # tens of millions of rows on real data, so keep the top-k per family plus a count table
                src = f"read_parquet({_sql_str(path)}) c"
                if links_path.exists():
                    src += f" anti join read_parquet({_sql_str(links_path)}) l using (family_id, source, record_id)"
                con.execute(f"create table link_candidate_counts as select c.family_id, count(*)::integer as n_below "
                            f"from {src} group by c.family_id order by c.family_id")
                counts["link_candidate_counts"] = int(con.execute("select count(*) from link_candidate_counts").fetchone()[0])
                present.append("link_candidate_counts")
                con.execute(f"create table {name} as select c.* from {src} qualify row_number() over "
                            f"(partition by c.family_id order by c.confidence desc, c.source, c.record_id) <= {k_cand}")
            else:
                con.execute(f"create table {name} as select * from read_parquet({_sql_str(path)})")
            # family-sorted storage keeps per-family lookups cheap (zone maps)
            cols = {r[0] for r in con.execute(f"describe {name}").fetchall()}
            if "family_id" in cols:
                con.execute(f"create or replace table {name} as select * from {name} order by family_id")
            counts[name] = int(con.execute(f"select count(*) from {name}").fetchone()[0])
            present.append(name)
        summary = build_summary(con, set(present))
        con.register("_summary_df", summary)
        con.execute(f"create table {SUMMARY_TABLE} as select * from _summary_df")
        con.unregister("_summary_df")
        counts[SUMMARY_TABLE] = len(summary)
        meta = build_meta(cfg, con, set(present), missing, counts, summary)
        con.execute(f"create table {META_TABLE} (key varchar primary key, value varchar)")
        con.execute(f"insert into {META_TABLE} values (?, ?)", ["meta", json.dumps(clean(meta))])
        con.execute("checkpoint")
    finally:
        con.close()
    return counts, present, missing


def build_meta(cfg, con, present: set[str], missing: list[str], counts: dict, summary: pd.DataFrame) -> dict:
    ds = cfg.dataset
    tier_counts = summary["tier"].value_counts(dropna=True).to_dict()
    views = {
        "map": bool(summary["x"].notna().any()),
        "scores": "dev_scores" in present,
        "shap": "shap" in present,
        "emerging": "clusters" in present or "landscape_points" in present,
        "whitespace": "whitespace" in present,
        "adc": bool((summary["modality"] == "adc").any()),
        "gnn": "gnn_forecast" in present,
        "links": "links" in present,
    }
    mods_present = [m for m in MODALITIES if m in set(summary["modality"].dropna())]
    yr = summary["priority_year"].dropna()
    return {
        "project": cfg.get("project.name", "OncoPatent Signal"),
        "dataset": ds,
        "is_synthetic": ds != "real",
        "as_of": cfg.as_of.isoformat(),
        "window_years": cfg.paths.window,
        "disclaimer": " ".join(str(cfg.get("web.disclaimer", "")).split()),
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "counts": {
            "families": int(len(summary)),
            "mapped": int(summary["x"].notna().sum()),
            "clusters": int(summary.loc[summary["cluster_id"].notna() & (summary["cluster_id"] >= 0), "cluster_id"].nunique()),
            "extractions": counts.get("extractions", 0),
            "trials": counts.get("trials", 0),
            "sec_filings": counts.get("sec_filings", 0),
            "links": counts.get("links", 0),
            "linked_families": int(con.execute("select count(distinct family_id) from links").fetchone()[0]) if "links" in present else 0,
            "labeled": int((summary["label_status"] == "labeled").sum()),
            "excluded": int((summary["label_status"] == "excluded").sum()),
            "tiers": {str(int(k)): int(v) for k, v in tier_counts.items()},
            "scored": int(summary["score"].notna().sum()),
            "adc": int((summary["modality"] == "adc").sum()),
            "citations": counts.get("family_citations", 0),
        },
        "views": views,
        "tables_present": sorted(present),
        "tables_missing": sorted(missing),
        "year_range": [int(yr.min()), int(yr.max())] if len(yr) else None,
        "modalities": [{"key": m, "label": MODALITY_LABELS.get(m, m)} for m in mods_present],
        "link_weights": dict(cfg.get("link.weights", {}) or {}),
        "min_confidence": cfg.get("link.min_confidence"),
        "emergence_recent_years": cfg.get("landscape.emergence_recent_years"),
        "whitespace_recent_years": cfg.get("landscape.whitespace.recent_years"),
        "gnn_split_year": cfg.get("gnn.split_year"),
        "devmodel_test_from_year": cfg.get("devmodel.test_from_year"),
        "feature_horizon_months": cfg.get("devmodel.feature_horizon_months"),
    }


# --------------------------------------------------------------------------------------
# Static JSON
# --------------------------------------------------------------------------------------


def _dump(obj, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    path.write_text(txt, encoding="utf-8")
    return len(txt.encode("utf-8"))


def safe_filename(family_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(family_id))


def _rmtree(path: Path, attempts: int = 6) -> None:
    """shutil.rmtree that tolerates transient Windows locks (indexer / antivirus / a dev server reading a file)."""
    for i in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.5 * (i + 1))


def write_static(store: Store, out_dir: Path) -> dict:
    if out_dir.exists():
        _rmtree(out_dir)
    out_dir.mkdir(parents=True)
    sizes = {}
    meta = store.meta()
    meta["mode"] = "static"
    sizes["meta.json"] = _dump(meta, out_dir / "meta.json")
    sizes["points.json"] = _dump(store.points(), out_dir / "points.json")
    sizes["clusters.json"] = _dump(store.clusters(), out_dir / "clusters.json")
    sizes["emerging.json"] = _dump(store.emerging(), out_dir / "emerging.json")
    sizes["whitespace.json"] = _dump(store.whitespace(), out_dir / "whitespace.json")
    sizes["adc.json"] = _dump(store.adc(), out_dir / "adc.json")
    sizes["search.json"] = _dump(store.search_index(), out_dir / "search.json")
    fam_dir = out_dir / "families"
    fam_dir.mkdir()
    n, total = 0, 0
    for fam in store.iter_families():
        total += _dump(fam, fam_dir / f"{safe_filename(fam['family_id'])}.json")
        n += 1
    sizes["families/*.json"] = total
    return {"n_family_files": n, "bytes": sizes}


def copy_to_web(src: Path, dst: Path) -> None:
    if dst.exists():
        _rmtree(dst)
    shutil.copytree(src, dst)
    log.info("copied static export -> %s", dst)


# --------------------------------------------------------------------------------------
# Stage entry point
# --------------------------------------------------------------------------------------


def run(cfg) -> dict:
    t0 = time.time()
    paths = cfg.paths
    db_path = paths.duckdb
    tmp = db_path.with_suffix(".duckdb.tmp")
    counts, present, missing = build_duckdb(cfg, tmp)
    try:
        os.replace(tmp, db_path)
    except PermissionError as e:  # Windows: the API (or another process) holds the old file open
        raise PermissionError(f"could not replace {db_path} - stop the API server (it holds the database open) and rerun") from e

    store = Store.open(db_path, read_only=True)
    try:
        static = write_static(store, paths.web_export)
        meta = store.meta()
        clusters = store.clusters()
    finally:
        store.close()

    copied = None
    if bool(cfg.get("export.copy_to_web", False)):
        dst = web_public_dir(cfg)
        copy_to_web(paths.web_export, dst)
        copied = str(dst)

    metrics = {
        "dataset": cfg.dataset,
        "window_years": paths.window,
        "duckdb": str(db_path),
        "web_export": str(paths.web_export),
        "copied_to_web": copied,
        "tables_present": present,
        "tables_missing": missing,
        "row_counts": counts,
        "n_family_files": static["n_family_files"],
        "static_bytes": static["bytes"],
        "seconds": round(time.time() - t0, 1),
    }
    _report(cfg, meta, clusters, metrics)
    return metrics


def _report(cfg, meta: dict, clusters: list[dict], metrics: dict) -> None:
    counts = meta.get("counts", {})
    sizes = metrics["static_bytes"]
    size_rows = pd.DataFrame([{"file": k, "KB": round(v / 1024, 1)} for k, v in sizes.items()])
    top = pd.DataFrame([{"rank": c["emergence_rank"], "cluster": c["label"], "size": c["size"],
                         "growth": c["growth_rate"], "top targets": ", ".join(target_label(t["symbol"]) or "" for t in c["top_targets"][:3])}
                        for c in clusters[:8]])
    missing = metrics["tables_missing"]
    body = f"""
Dataset **{cfg.dataset}**, label window **{metrics['window_years']} years**, data as of {meta.get('as_of')}.

Built `{Path(metrics['duckdb']).name}` with {len(metrics['tables_present'])} tables plus `family_summary` / `export_meta`,
and a static JSON export of {metrics['n_family_files']:,} family pages for hosting the web app without a backend.

- Families: {counts.get('families', 0):,} ({counts.get('mapped', 0):,} on the map, {counts.get('clusters', 0)} clusters)
- Scored: {counts.get('scored', 0):,}; labeled: {counts.get('labeled', 0):,}; tiers: {counts.get('tiers', {})}
- Linked families: {counts.get('linked_families', 0):,} ({counts.get('links', 0):,} links to {counts.get('trials', 0):,} trials /
  {counts.get('sec_filings', 0):,} SEC filings)
- ADC families: {counts.get('adc', 0):,}
- Missing optional tables: {', '.join(missing) if missing else 'none'}
- Copied to web: {metrics['copied_to_web'] or 'no (set export.copy_to_web=true)'}

## Static export size

{df_to_markdown(size_rows, floatfmt='.1f')}

## Most emergent clusters

{df_to_markdown(top) if len(top) else '_no clusters_'}
"""
    write_report(cfg.paths.report("10_export.md"), "10 - Export (DuckDB + static web data)", body,
                 {k: v for k, v in metrics.items() if k not in ("static_bytes",)})
