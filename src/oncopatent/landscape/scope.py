"""Soft cluster assignment and therapeutic scope.

HDBSCAN leaves a large share of families as noise (46% on the real data with min_samples 25). For the map
and browsing, each noise family is *soft-assigned* to the cluster that dominates its top-k cosine
neighbours (similarity-weighted vote over the neighbours that have a core cluster). Emergence and every
other cluster statistic keep using the core members only; soft members are flagged
(`cluster_assignment` = core | soft | noise).

The oncology filter keeps anything about cancer, so some clusters are not drug programs (devices,
imaging, diagnostics, food extracts). `therapeutic_share` = share of a cluster's core members with an
extracted target or a drug modality; `scope` = therapeutic (>= hi) | mixed (>= lo; delivery platforms,
diagnostics) | non_therapeutic (< lo). `emergence_rank_therapeutic` ranks the clusters that are not
non_therapeutic.

Standalone (re-applies to saved landscape outputs, no UMAP/HDBSCAN rerun):
    python -m oncopatent.landscape.scope --set project.dataset=real
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

THERAPEUTIC_MODALITIES = frozenset({"small_molecule", "mab", "adc", "bispecific", "car_t", "cell_therapy", "vaccine",
                                    "rna", "radioligand"})


def soft_assign(family_ids: list[str] | np.ndarray, core: np.ndarray, nb: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(cluster id per family incl. soft assignments, assignment kind core|soft|noise)."""
    core = np.asarray(core, int)
    pos = pd.Series(np.arange(len(core)), index=pd.Index(np.asarray(family_ids, dtype=object)))
    fi = pos.reindex(nb["family_id"].to_numpy()).to_numpy()
    ni = pos.reindex(nb["neighbor_family_id"].to_numpy()).to_numpy()
    ok = ~(np.isnan(fi.astype(float)) | np.isnan(ni.astype(float)))
    fi, ni, sim = fi[ok].astype(int), ni[ok].astype(int), nb["similarity"].to_numpy(float)[ok]
    keep = (core[fi] < 0) & (core[ni] >= 0)  # noise family, clustered neighbour
    votes = pd.DataFrame({"f": fi[keep], "c": core[ni[keep]], "w": np.maximum(sim[keep], 0.0)})
    soft = core.copy()
    kind = np.where(core >= 0, "core", "noise").astype(object)
    if len(votes):
        best = (votes.groupby(["f", "c"], sort=True)["w"].sum().reset_index()
                .sort_values(["f", "w", "c"], ascending=[True, False, True]).drop_duplicates("f"))
        soft[best["f"].to_numpy()] = best["c"].to_numpy()
        kind[best["f"].to_numpy()] = "soft"
    return soft, kind


def therapeutic_flags(topics: pd.DataFrame) -> np.ndarray:
    """Per family: has an extracted target or a drug modality."""
    has_t = topics["targets"].map(lambda v: v is not None and len(v) > 0).to_numpy(bool)
    return has_t | topics["modality"].isin(THERAPEUTIC_MODALITIES).to_numpy(bool)


def cluster_scope(core: np.ndarray, ther: np.ndarray, lo: float = 0.2, hi: float = 0.5) -> pd.DataFrame:
    m = np.asarray(core) >= 0
    df = pd.DataFrame({"cluster_id": np.asarray(core)[m], "t": np.asarray(ther, bool)[m]})
    out = df.groupby("cluster_id")["t"].mean().rename("therapeutic_share").reset_index()
    out["scope"] = np.select([out["therapeutic_share"] >= hi, out["therapeutic_share"] >= lo],
                             ["therapeutic", "mixed"], "non_therapeutic")
    return out


def add_cluster_columns(cl: pd.DataFrame, core: np.ndarray, soft: np.ndarray, ther: np.ndarray,
                        lo: float, hi: float) -> pd.DataFrame:
    cl = cl.drop(columns=[c for c in ("therapeutic_share", "scope", "emergence_rank_therapeutic", "size_with_soft")
                          if c in cl.columns])
    cl = cl.merge(cluster_scope(core, ther, lo, hi), on="cluster_id", how="left")
    cl["size_with_soft"] = cl["cluster_id"].map(pd.Series(soft[soft >= 0]).value_counts()).fillna(0).astype(int)
    rank = (cl[cl["scope"] != "non_therapeutic"].sort_values("emergence_rank")
            .assign(r=lambda x: np.arange(1, len(x) + 1)).set_index("cluster_id")["r"])
    cl["emergence_rank_therapeutic"] = cl["cluster_id"].map(rank).astype("Int64")
    return cl


def scope_info(core: np.ndarray, kind: np.ndarray, cl: pd.DataFrame, lo: float, hi: float) -> dict:
    n = max(len(core), 1)
    return {"core_fraction": float((kind == "core").mean()), "soft_fraction": float((kind == "soft").mean()),
            "unassigned_fraction": float((kind == "noise").sum() / n),
            "scope_thresholds": {"mixed": lo, "therapeutic": hi},
            "scope_counts": {k: int(v) for k, v in cl["scope"].value_counts().items()}}


def apply_saved(cfg) -> dict:
    """Re-apply soft assignment + scope to saved landscape outputs and re-render the report."""
    import json

    from oncopatent.io import read_parquet, write_json, write_parquet
    from oncopatent.landscape import figures
    from oncopatent.landscape.inputs import load_topics
    from oncopatent.landscape.stage import FAM_COLUMNS, _report

    paths, lc = cfg.paths, cfg.get("landscape", {}) or {}
    lo, hi = float(lc.get("scope_mixed_min", 0.2)), float(lc.get("scope_therapeutic_min", 0.5))
    pts = read_parquet(paths.landscape_points)
    core = (pts["cluster_id_core"] if "cluster_id_core" in pts.columns else pts["cluster_id"]).to_numpy(int)
    ids = pts["family_id"].astype(str).to_numpy()
    nb = read_parquet(paths.neighbors)
    fams = read_parquet(paths.families, columns=FAM_COLUMNS)
    fams["family_id"] = fams["family_id"].astype(str)
    topics, _ = load_topics(cfg, fams)
    topics = pd.DataFrame({"family_id": ids}).merge(topics, on="family_id", how="left")
    topics["targets"] = topics["targets"].map(lambda v: list(v) if isinstance(v, (list, np.ndarray)) else [])
    topics["modality"] = topics["modality"].fillna("other")
    soft, kind = soft_assign(ids, core, nb)
    ther = therapeutic_flags(topics)
    pts = pts.assign(cluster_id=soft, cluster_id_core=core, cluster_assignment=kind.astype(str))
    write_parquet(pts[["family_id", "x", "y", "cluster_id", "cluster_id_core", "cluster_assignment"]], paths.landscape_points)
    cl = add_cluster_columns(read_parquet(paths.clusters), core, soft, ther, lo, hi)
    write_parquet(cl, paths.clusters)
    art = paths.stage_artifacts("landscape")
    m = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
    m["map"].update(scope_info(core, kind, cl, lo, hi))
    try:
        figures.map_by_cluster(pts, cl, art / "map_clusters.png")
    except Exception as e:  # pragma: no cover
        log.warning("figure regeneration failed: %s", e)
    write_json(m, art / "metrics.json")
    ws = read_parquet(paths.whitespace)
    _report(cfg, m, cl, ws, m.get("europepmc_demo"))
    log.info("scope: %s", m["map"]["scope_counts"])
    return m["map"]


def main(argv: list[str] | None = None) -> int:
    from oncopatent.config import load_config

    p = argparse.ArgumentParser(prog="python -m oncopatent.landscape.scope")
    p.add_argument("--set", action="append", default=[], dest="overrides")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    print(apply_saved(load_config(overrides=args.overrides)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
