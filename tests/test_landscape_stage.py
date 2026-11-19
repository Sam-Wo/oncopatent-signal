"""End-to-end landscape stage on a tiny fixture world: contract columns and fallbacks."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from oncopatent.config import load_config

TOPICS = [
    ("TROP2", "Anti-TROP2 antibody-drug conjugates comprising exatecan", "An antibody-drug conjugate binding TROP2 "
     "with a topoisomerase I inhibitor payload for breast cancer.", 0.35),
    ("KRAS", "Covalent KRAS G12C inhibitors", "Compounds of formula I that inhibit KRAS G12C, useful for treating "
     "non-small cell lung cancer.", 0.0),
    ("PD-1", "Humanized anti-PD-1 antibodies", "Monoclonal antibodies binding PD-1 for treating melanoma.", -0.2),
]


def _fixture(root):
    rng = np.random.default_rng(0)
    rows = []
    i = 0
    for _t, title, abstract, g in TOPICS:
        for y in range(2008, 2025):
            n = int(rng.poisson(6 * np.exp(g * (y - 2016))))
            for _ in range(min(n, 40)):
                prio = pd.Timestamp(f"{y}-{rng.integers(1, 13):02d}-15")
                rows.append({"family_id": f"X{i:05d}", "title": f"{title} {rng.choice(['I', 'II', 'variant'])}",
                             "abstract": abstract, "assignee_primary": f"Co{rng.integers(5)}",
                             "priority_date": prio, "earliest_publication_date": prio + pd.Timedelta(days=550),
                             "priority_year": y})
                i += 1
    fams = pd.DataFrame(rows)
    fams["priority_year"] = fams["priority_year"].astype("Int64")
    ds = root / "fixture"
    (ds / "processed").mkdir(parents=True)
    fams.to_parquet(ds / "processed" / "families.parquet", index=False)
    lit = pd.DataFrame([(s, y, 100 + 10 * (y - 2008)) for s in ("TACSTD2", "KRAS", "PDCD1", "CDH6")
                        for y in range(2008, 2027)], columns=["target", "year", "n_publications"])
    (ds / "raw" / "synthetic").mkdir(parents=True)
    lit.to_parquet(ds / "raw" / "synthetic" / "literature_counts.parquet", index=False)
    return fams


@pytest.mark.slow
def test_landscape_stage_contracts(tmp_path):
    fams = _fixture(tmp_path / "data")
    cfg = load_config([
        "project.dataset=fixture", f"paths.data_root={(tmp_path / 'data').as_posix()}",
        f"paths.artifacts_root={(tmp_path / 'art').as_posix()}", f"paths.reports_root={(tmp_path / 'rep').as_posix()}",
        "landscape.hdbscan.min_cluster_size=10", "landscape.hdbscan.min_samples=5",
        "landscape.umap.n_neighbors=10", "landscape.cluster_umap.n_neighbors=10", "landscape.tfidf_dim=16",
        "landscape.whitespace.europepmc.run_demo=false",
    ], use_env=False)
    from oncopatent.landscape.stage import run

    out = run(cfg)
    p = cfg.paths
    assert out["embeddings"] == "tfidf_svd" and out["topics"].startswith("textmatch")

    pts = pd.read_parquet(p.landscape_points)
    assert list(pts.columns) == ["family_id", "x", "y", "cluster_id", "cluster_id_core", "cluster_assignment"]
    assert len(pts) == len(fams) and pts["cluster_id"].dtype.kind == "i"
    # soft assignment: core members keep their cluster, noise points may get one, nothing else changes
    core = pts["cluster_assignment"] == "core"
    assert set(pts["cluster_assignment"]) <= {"core", "soft", "noise"}
    assert (pts.loc[core, "cluster_id"] == pts.loc[core, "cluster_id_core"]).all()
    assert (pts.loc[~core, "cluster_id_core"] == -1).all()
    assert ((pts["cluster_assignment"] == "soft") == ((pts["cluster_id"] >= 0) & ~core)).all()

    cl = pd.read_parquet(p.clusters)
    for c in ["cluster_id", "label", "size", "top_targets", "top_modalities", "top_assignees",
              "representative_family_ids", "yearly_counts", "growth_rate", "emergence_score", "emergence_rank",
              "forecast_citation_score"]:
        assert c in cl.columns, c
    assert len(cl) >= 2 and cl["emergence_rank"].tolist() == sorted(cl["emergence_rank"].tolist())
    assert cl["size"].sum() == (pts["cluster_id_core"] >= 0).sum()  # sizes and emergence use core members
    assert (cl["size_with_soft"] >= cl["size"]).all() and cl["size_with_soft"].sum() == (pts["cluster_id"] >= 0).sum()
    assert set(cl["scope"]) <= {"therapeutic", "mixed", "non_therapeutic"} and cl["therapeutic_share"].between(0, 1).all()
    nt = cl["scope"] == "non_therapeutic"
    assert cl.loc[nt, "emergence_rank_therapeutic"].isna().all()
    assert sorted(cl.loc[~nt, "emergence_rank_therapeutic"].astype(int)) == list(range(1, int((~nt).sum()) + 1))
    yc = json.loads(cl["yearly_counts"].iloc[0])
    assert all(k.isdigit() for k in yc) and sum(yc.values()) == cl["size"].iloc[0]
    assert cl["label"].is_unique
    assert cl["forecast_citation_score"].isna().all()  # no GNN forecast in the fixture
    # the growing TROP2 cluster outranks the declining PD-1 cluster
    top_t = cl.set_index("cluster_id")["top_targets"].map(lambda v: list(v)[0] if len(v) else None)
    rank = cl.set_index("cluster_id")["emergence_rank"]
    assert rank[top_t == "TACSTD2"].min() < rank[top_t == "PDCD1"].min()

    nb = pd.read_parquet(p.neighbors)
    assert list(nb.columns) == ["family_id", "neighbor_family_id", "rank", "similarity"]
    assert (nb.groupby("family_id").size() == 10).all()

    ws = pd.read_parquet(p.whitespace)
    for c in ["topic", "modality", "n_patents_recent", "n_patents_prev", "n_pubs_recent", "n_pubs_prev",
              "patent_growth", "pub_growth", "whitespace_score", "source"]:
        assert c in ws.columns
    assert set(ws["source"]) == {"synthetic"} and "CDH6" in set(ws["topic"])

    m = json.loads((p.artifacts / "landscape" / "metrics.json").read_text())
    assert m["emergence"]["last_complete_year"] == 2024 and 2025 in m["emergence"]["excluded_incomplete_years"]
    assert (p.reports / "08_landscape.md").exists()
    assert (p.artifacts / "landscape" / "map_clusters.png").exists()


def test_soft_assign_votes_by_similarity():
    from oncopatent.landscape.scope import soft_assign

    ids = ["a", "b", "c", "d", "e"]
    core = [0, 1, -1, -1, 1]
    nb = pd.DataFrame({"family_id": ["c", "c", "c", "d", "d"], "neighbor_family_id": ["a", "b", "e", "d", "c"],
                       "rank": [1, 2, 3, 1, 2], "similarity": [0.9, 0.5, 0.5, 1.0, 0.8]})
    soft, kind = soft_assign(ids, core, nb)
    assert soft.tolist() == [0, 1, 1, -1, 1]  # c: cluster 1 (0.5 + 0.5) beats cluster 0 (0.9); d: only noise neighbours
    assert kind.tolist() == ["core", "core", "soft", "noise", "core"]
