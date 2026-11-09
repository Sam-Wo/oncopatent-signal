"""Bounded-memory ingest for large raw tables (real BigQuery pulls run to ~2M publications).

The raw nested parquet is partitioned on disk by a hash of ``family_id``, so every family lands in exactly
one bucket. Each bucket is then flattened and deduplicated with the same in-memory functions used for small
data, and only the per-family outputs are kept. Citations are resolved in a second pass against a global
publication -> family map, because a cited publication can sit in any bucket.

Peak memory is one bucket of nested rows plus the family table, instead of the whole corpus.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from oncopatent.ingest.families import build_families, build_family_citations, flatten_publications

log = logging.getLogger(__name__)

FLAG_COLS = ["is_oncology", "cpc_hit", "keyword_hit", "negative_hit"]
CITE_COLS = ["publication_number", "family_id", "publication_date", "cited_publications", "cited_categories"]


def n_buckets_for(raw_path: Path, rows_per_bucket: int) -> int:
    n = pq.ParquetFile(raw_path).metadata.num_rows
    return max(1, int(np.ceil(n / max(int(rows_per_bucket), 1))))


def bucket_of(family_ids, n_buckets: int) -> np.ndarray:
    """Stable bucket per family id (pandas' hash is deterministic across runs and platforms)."""
    vals = pd.Series(family_ids, dtype="object").astype(str).to_numpy()
    return (pd.util.hash_array(vals) % np.uint64(n_buckets)).astype(np.int64)


def partition_raw(raw_path: Path, out_dir: Path, n_buckets: int, batch_rows: int = 50_000) -> list[Path]:
    """Split the raw parquet into ``n_buckets`` files by family hash, streaming batch by batch."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    writers: dict[int, pq.ParquetWriter] = {}
    try:
        for batch in pq.ParquetFile(raw_path).iter_batches(batch_size=batch_rows):
            keys = bucket_of(batch.column("family_id").to_pylist(), n_buckets)
            for b in np.unique(keys):
                part = batch.filter(pa.array(keys == b))
                w = writers.get(int(b))
                if w is None:
                    w = writers[int(b)] = pq.ParquetWriter(out_dir / f"part-{int(b):04d}.parquet", batch.schema)
                w.write_batch(part)
    finally:
        for w in writers.values():
            w.close()
    return sorted(out_dir.glob("part-*.parquet"))


def _arrow(df: pd.DataFrame, schema: pa.Schema | None) -> pa.Table:
    t = pa.Table.from_pandas(df, preserve_index=False)
    if schema is not None:
        return t.cast(schema)
    # an all-empty column in the first bucket infers as null / list<null>: pin it to string
    fields = []
    for f in t.schema:
        if pa.types.is_null(f.type):
            f = f.with_type(pa.string())
        elif pa.types.is_list(f.type) and pa.types.is_null(f.type.value_type):
            f = f.with_type(pa.list_(pa.string()))
        fields.append(f)
    return t.cast(pa.schema(fields))


def ingest_bucketed(raw_path: Path, work_dir: Path, filt, preference: list[str], rows_per_bucket: int,
                    publications_out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Returns (families, family_citations, per-family filter frame, n_publications)."""
    n_buckets = n_buckets_for(raw_path, rows_per_bucket)
    parts = partition_raw(raw_path, work_dir / "buckets", n_buckets)
    log.info("partitioned %s into %d family buckets", raw_path.name, len(parts))
    publications_out.parent.mkdir(parents=True, exist_ok=True)
    writer: pq.ParquetWriter | None = None
    fams, evals, cite_parts = [], [], []
    pub2fam: dict = {}
    n_pubs = 0
    try:
        for i, part in enumerate(parts):
            pubs = flatten_publications(pd.read_parquet(part), filt)
            n_pubs += len(pubs)
            t = _arrow(pubs, writer.schema if writer else None)
            if writer is None:
                writer = pq.ParquetWriter(publications_out, t.schema, compression="zstd")
            writer.write_table(t)
            del t
            pub2fam.update(zip(pubs["publication_number"], pubs["family_id"]))
            f = build_families(pubs, preference)
            fams.append(f)
            # one row per candidate family: max of the filter flags + the first publication (what the
            # in-memory filter_evaluation uses for the annotation sample)
            first = pubs.drop_duplicates("family_id").set_index("family_id")[["publication_number", "title", "abstract"]]
            evals.append(pubs.groupby("family_id")[FLAG_COLS].max().join(first).reset_index())
            cp = work_dir / "buckets" / f"cites-{i:04d}.parquet"
            pubs.loc[pubs["family_id"].isin(set(f["family_id"])), CITE_COLS].to_parquet(cp, index=False)
            cite_parts.append(cp)
            log.info("bucket %d/%d: %d publications -> %d oncology families", i + 1, len(parts), len(pubs), len(f))
            del pubs
    finally:
        if writer is not None:
            writer.close()
    families = pd.concat(fams, ignore_index=True).sort_values("priority_date", kind="stable").reset_index(drop=True)
    keep = set(families["family_id"])
    edges = [build_family_citations(pd.read_parquet(cp), families, pub2fam=pub2fam, keep=keep) for cp in cite_parts]
    edges = [e for e in edges if not e.empty]
    cites = (pd.concat(edges, ignore_index=True).sort_values("citation_date", kind="stable").reset_index(drop=True)
             if edges else pd.DataFrame(columns=["citing_family_id", "cited_family_id", "citation_date", "category"]))
    shutil.rmtree(work_dir / "buckets", ignore_errors=True)
    return families, cites, pd.concat(evals, ignore_index=True), n_pubs
