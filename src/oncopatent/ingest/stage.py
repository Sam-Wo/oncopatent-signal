"""Stage 1 - ingestion: raw rows -> publications -> families + citation edges."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from oncopatent.ingest.families import build_families, build_family_citations, flatten_publications
from oncopatent.ingest.filters import OncologyFilter
from oncopatent.ingest.streaming import ingest_bucketed, n_buckets_for
from oncopatent.io import df_to_markdown, read_parquet, write_json, write_parquet, write_report

log = logging.getLogger(__name__)


def _ensure_raw(cfg, paths) -> None:
    if paths.raw_publications.exists() and not cfg.get("ingest.force_refresh", False):
        log.info("raw publications present: %s", paths.raw_publications)
        return
    if cfg.dataset == "synthetic":
        from oncopatent.ingest.synthetic import generate

        log.info("generating synthetic world ...")
        generate(cfg, paths)
    elif cfg.dataset == "real":
        from oncopatent.ingest import bigquery

        table = bigquery.materialize_or_reuse(cfg)  # reuses the table if it exists: no bytes scanned
        bigquery.download(cfg, table, paths.raw_publications)
    else:
        raise ValueError(f"unknown dataset {cfg.dataset!r}")


def filter_evaluation(pubs: pd.DataFrame, paths) -> dict:
    """Synthetic: compare the filter against ground truth. Real: write an annotation sample."""
    fam_flags = pubs.groupby("family_id").agg(
        is_oncology=("is_oncology", "max"), cpc_hit=("cpc_hit", "max"), keyword_hit=("keyword_hit", "max"),
        negative_hit=("negative_hit", "max"))
    truth_path = paths.synthetic_dir / "truth_families.parquet"
    if truth_path.exists():
        truth = pd.read_parquet(truth_path, columns=["family_id", "is_oncology"]).set_index("family_id")
        j = fam_flags.join(truth, rsuffix="_true", how="inner")
        cand_only = j  # every row is a candidate (CPC or keyword hit)
        tp = int((j.is_oncology & j.is_oncology_true).sum())
        fp = int((j.is_oncology & ~j.is_oncology_true).sum())
        fn = int((~j.is_oncology & j.is_oncology_true).sum())
        # naive candidate query (CPC OR keyword) without negative-phrase refinement
        naive = j.cpc_hit | j.keyword_hit
        tp0 = int((naive & j.is_oncology_true).sum())
        fp0 = int((naive & ~j.is_oncology_true).sum())
        return {
            "refined_precision": tp / max(tp + fp, 1), "refined_recall": tp / max(tp + fn, 1),
            "naive_precision": tp0 / max(tp0 + fp0, 1), "naive_recall": tp0 / max(int(j.is_oncology_true.sum()), 1),
            "n_candidates": len(cand_only), "cpc_only_recall": float((j.cpc_hit & j.is_oncology_true).sum() / max(j.is_oncology_true.sum(), 1)),
        }
    # real data: stratified sample for hand annotation
    rng = np.random.default_rng(0)
    rep = pubs.drop_duplicates("family_id").set_index("family_id")
    strata = {
        "cpc_and_kw": fam_flags.index[fam_flags.cpc_hit & fam_flags.keyword_hit],
        "cpc_only": fam_flags.index[fam_flags.cpc_hit & ~fam_flags.keyword_hit],
        "kw_only": fam_flags.index[~fam_flags.cpc_hit & fam_flags.keyword_hit],
        "negative_phrase": fam_flags.index[fam_flags.negative_hit],
    }
    rows = []
    for name, ids in strata.items():
        take = rng.choice(np.asarray(ids), size=min(50, len(ids)), replace=False) if len(ids) else []
        for fid in take:
            r = rep.loc[fid]
            rows.append({"stratum": name, "family_id": fid, "publication_number": r.publication_number,
                         "title": r.title, "abstract": (r.abstract or "")[:600], "filter_decision": bool(fam_flags.loc[fid, "is_oncology"]),
                         "is_oncology_annotated": ""})
    out = paths.data / "annotation" / "filter_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        pd.DataFrame(rows).to_csv(out, index=False)
    ann = pd.read_csv(out)
    done = ann[ann.is_oncology_annotated.astype(str).str.lower().isin(["1", "0", "true", "false", "y", "n"])]
    if len(done):
        y = done.is_oncology_annotated.astype(str).str.lower().isin(["1", "true", "y"])
        pred = done.filter_decision.astype(bool)
        return {"annotated": len(done), "precision": float((y & pred).sum() / max(pred.sum(), 1)),
                "recall": float((y & pred).sum() / max(y.sum(), 1)), "sample_file": str(out)}
    return {"annotated": 0, "sample_file": str(out), "note": "fill is_oncology_annotated (1/0) and rerun ingest"}


def run(cfg) -> dict:
    paths = cfg.paths.ensure()
    _ensure_raw(cfg, paths)
    filt = OncologyFilter.from_config(cfg)
    pref = cfg["ingest"]["english_preference"]
    rows_per_bucket = int(cfg.get("ingest.rows_per_bucket", 150_000))
    if n_buckets_for(paths.raw_publications, rows_per_bucket) > 1:
        # large (real) pulls: one family-hash bucket at a time, bounded memory
        fams, cites, pubs, n_pubs = ingest_bucketed(paths.raw_publications, paths.processed, filt, pref,
                                                    rows_per_bucket, paths.publications)
    else:
        raw = read_parquet(paths.raw_publications)
        pubs = flatten_publications(raw, filt)
        del raw
        write_parquet(pubs, paths.publications)
        fams = build_families(pubs, pref)
        cites = build_family_citations(pubs, fams)
        n_pubs = len(pubs)
    write_parquet(fams, paths.families)
    write_parquet(cites, paths.family_citations)
    feval = filter_evaluation(pubs, paths)

    by_year = fams.groupby("priority_year").size()
    top_assignees = fams["assignee_primary"].value_counts().head(15)
    cpc_main = fams["cpc_main"].str[:4].value_counts().head(10)
    stats = {
        "n_publications": n_pubs, "n_candidate_families": int(pubs["family_id"].nunique()),
        "n_families": len(fams), "n_citation_edges": len(cites),
        "pubs_per_family_mean": float(fams["n_publications"].mean()),
        "jurisdictions_mean": float(fams["n_jurisdictions"].mean()),
        "families_with_claims": float(fams["claims"].notna().mean()),
        "independent_claims_mean": float(fams["n_independent_claims"].mean()),
        "priority_year_range": [int(fams["priority_year"].min()), int(fams["priority_year"].max())],
        "filter": feval,
    }
    write_json(stats, paths.stage_artifacts("ingest") / "stats.json")
    body = f"""Dataset: **{cfg.dataset}**. {n_pubs:,} publications in {stats['n_candidate_families']:,} candidate families
→ **{len(fams):,} oncology families** after the filter, {len(cites):,} in-subset family citation edges.
Mean {stats['pubs_per_family_mean']:.2f} publications and {stats['jurisdictions_mean']:.2f} jurisdictions per family;
{stats['families_with_claims']:.0%} of families have English claims.

## Oncology filter
{"Evaluated against synthetic ground truth." if "refined_precision" in feval else "Real data: annotate the sample file to measure precision/recall."}

```
{feval}
```

## Families per priority year
{df_to_markdown(by_year.rename('families').reset_index())}

## Top assignees (primary)
{df_to_markdown(top_assignees.rename('families').reset_index())}

## CPC main-class distribution
{df_to_markdown(cpc_main.rename('families').reset_index())}
"""
    write_report(paths.report("01_data.md"), "Milestone 1 — Data", body)
    return stats
