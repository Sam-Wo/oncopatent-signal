"""Google Patents Public Datasets on BigQuery: cost-controlled extraction (spec 4.1, 8).

Workflow (each step dry-runs first and refuses to exceed ``max_bytes_billed_gb``):

1. ``materialize``: one scan of ``patents-public-data.patents.publications`` with the
   CPC/keyword candidate predicate, selecting only needed columns, written to your own
   table (``ingest.bigquery.destination_table``). This is the only expensive query.
2. ``download``: read the materialized table into ``data/real/raw/publications_nested.parquet``
   (BigQuery Storage read of a small table; cheap).

Requires ``google-cloud-bigquery`` and application-default credentials
(``gcloud auth application-default login``) and a billing project
(``GOOGLE_CLOUD_PROJECT`` or ``ingest.bigquery.project_id``).

Notes on cost: the publications table is several TB in total, but BigQuery bills
only the columns referenced. Text columns (abstract/claims/description) dominate;
``description_localized`` is by far the largest and is excluded by default
(set ``include_description=True`` to add it). Always check the dry-run estimate,
which is logged and written to the spend log.
"""

from __future__ import annotations

import datetime as dt
import logging
import os

from oncopatent.ingest.filters import bigquery_where_clause

log = logging.getLogger(__name__)

COLUMNS = [
    "publication_number", "application_number", "country_code", "kind_code", "family_id",
    "publication_date", "filing_date", "priority_date", "title_localized", "abstract_localized",
    "claims_localized", "assignee", "assignee_harmonized", "inventor_harmonized", "cpc", "citation",
]

PRICE_PER_TB_USD = 6.25  # on-demand list price; check current pricing


class CostGuardError(RuntimeError):
    pass


def _columns(cfg, include_description: bool | None = None, include_claims: bool | None = None) -> list[str]:
    bq = cfg["ingest"]["bigquery"]
    claims = bq.get("include_claims", True) if include_claims is None else include_claims
    desc = bq.get("include_description", False) if include_description is None else include_description
    cols = [c for c in COLUMNS if claims or c != "claims_localized"]
    return cols + (["description_localized"] if desc else [])


def candidate_families_sql(cfg) -> str:
    """Pass 1: candidate family ids. Touches only light columns (cpc, title, abstract, ids, dates)."""
    ic = cfg["ingest"]
    bq = ic["bigquery"]
    where = bigquery_where_clause(ic["cpc_prefixes"], ic["keywords"])
    return (
        f"SELECT DISTINCT family_id\n"
        f"FROM `{bq['source_table']}`\n"
        f"WHERE priority_date >= {int(bq['min_priority_date'])}\n"
        f"  AND {where}"
    )


def family_publications_sql(cfg, family_ids_source: str | None = None, **col_kw) -> str:
    """Pass 2: every publication of the candidate families (other jurisdictions may lack the CPC/keyword
    hit but belong to the same family). The heavy text columns are scanned exactly once, here.

    ``family_ids_source``: a table name, or None to inline pass 1 as a subquery (used for dry-run estimates).
    """
    bq = cfg["ingest"]["bigquery"]
    src = f"SELECT family_id FROM `{family_ids_source}`" if family_ids_source else candidate_families_sql(cfg)
    return (
        f"SELECT {', '.join(_columns(cfg, **col_kw))}\n"
        f"FROM `{bq['source_table']}`\n"
        f"WHERE family_id IN ({src})"
    )


def build_candidate_sql(cfg, include_description: bool = False, family_ids_table: str | None = None) -> str:
    """Backwards-compatible wrapper: pass 1 (ids) or pass 2 (publications of the families in a table)."""
    if family_ids_table:
        return family_publications_sql(cfg, family_ids_table, include_description=include_description)
    return candidate_families_sql(cfg)


def _client(cfg):
    try:
        from google.cloud import bigquery
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install google-cloud-bigquery db-dtypes") from e
    project = cfg.get("ingest.bigquery.project_id") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise RuntimeError("Set ingest.bigquery.project_id or GOOGLE_CLOUD_PROJECT (a GCP billing project).")
    return bigquery.Client(project=project), bigquery


def dry_run(cfg, sql: str) -> int:
    client, bigquery = _client(cfg)
    job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
    nbytes = int(job.total_bytes_processed)
    log.info("dry run: %.2f GB scanned (~$%.2f on-demand)", nbytes / 1e9, nbytes / 1e12 * PRICE_PER_TB_USD)
    return nbytes


def run_guarded(cfg, sql: str, destination: str | None = None, label: str = "query"):
    """Dry-run, check the cap, then run with maximum_bytes_billed set server-side too."""
    client, bigquery = _client(cfg)
    cap = int(float(cfg["ingest"]["bigquery"]["max_bytes_billed_gb"]) * 1e9)
    est = dry_run(cfg, sql)
    if est > cap:
        raise CostGuardError(f"{label}: estimated {est / 1e9:.1f} GB exceeds cap {cap / 1e9:.1f} GB")
    jc = bigquery.QueryJobConfig(maximum_bytes_billed=cap)
    if destination:
        jc.destination = destination
        jc.write_disposition = "WRITE_TRUNCATE"
    job = client.query(sql, job_config=jc)
    job.result()
    billed = int(job.total_bytes_billed or 0)
    _log_spend(cfg, label, est, billed)
    return job


def _log_spend(cfg, label: str, estimated: int, billed: int) -> None:
    from oncopatent.config import REPO_ROOT

    path = REPO_ROOT / "docs" / "spend_log.csv"
    new = not path.exists()
    usd = billed / 1e12 * PRICE_PER_TB_USD
    if cfg.get("ingest.bigquery.billing", "on_demand") == "sandbox":  # no billing account: free tier, nothing charged
        label, usd = f"{label} (sandbox free tier; list-price equivalent ${usd:.2f})", 0.0
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("date,item,category,estimated_gb,billed_gb,usd\n")
        f.write(f"{dt.date.today()},{label},bigquery,{estimated / 1e9:.2f},{billed / 1e9:.2f},{usd:.2f}\n")


def table_exists(cfg, table: str) -> bool:
    client, _ = _client(cfg)
    try:
        t = client.get_table(table)  # metadata only: free, no bytes scanned
    except Exception as e:  # noqa: BLE001 - google.api_core NotFound; other errors surface on the real query
        if "not found" in str(e).lower() or type(e).__name__ == "NotFound":
            return False
        raise
    log.info("materialized table %s: %d rows, %.2f GB, expires %s", table, t.num_rows or 0,
             (t.num_bytes or 0) / 1e9, t.expires)
    return True


def materialize_or_reuse(cfg) -> str:
    """Reuse the destination table when it exists (free) unless ingest.bigquery.requery is set (full scan)."""
    dest = cfg.get("ingest.bigquery.destination_table")
    if not dest:
        raise RuntimeError("Set ingest.bigquery.destination_table (e.g. myproject.oncopatent.publications_onc)")
    if not cfg.get("ingest.bigquery.requery", False) and table_exists(cfg, dest):
        log.info("reusing %s: no query run (set ingest.bigquery.requery=true to re-scan the public table)", dest)
        return dest
    return materialize(cfg)


def materialize(cfg) -> str:
    dest = cfg.get("ingest.bigquery.destination_table")
    if not dest:
        raise RuntimeError("Set ingest.bigquery.destination_table (e.g. myproject.oncopatent.publications_onc)")
    # one job with pass 1 inlined: the light columns are scanned once (~440 GB at the default config),
    # whereas materializing pass 1 separately would scan them twice (~690 GB in two jobs)
    run_guarded(cfg, family_publications_sql(cfg), destination=dest, label="family_publications")
    return dest


def estimate(cfg) -> dict:
    """Free dry runs: bytes each pass would scan, with and without the optional heavy columns."""
    free_tb = 1.0
    variants = {
        "pass1_candidate_ids": candidate_families_sql(cfg),
        "pass1+2_no_claims": family_publications_sql(cfg, include_claims=False, include_description=False),
        "pass1+2_with_claims (default)": family_publications_sql(cfg, include_claims=True, include_description=False),
        "pass1+2_with_claims+description": family_publications_sql(cfg, include_claims=True, include_description=True),
    }
    out = {}
    for name, sql in variants.items():
        b = dry_run(cfg, sql)
        out[name] = {"gb": round(b / 1e9, 1), "fraction_of_free_tier": round(b / 1e12 / free_tb, 3),
                     "usd_on_demand_if_no_free_tier": round(b / 1e12 * PRICE_PER_TB_USD, 2)}
    return out


def write_batches(batches, out_path, log_every: int = 100_000) -> int:
    """Stream Arrow record batches into one parquet file without holding the table in memory.

    Writes to ``<out>.partial`` and renames on success, so an interrupted download never looks complete.
    """
    import pyarrow.parquet as pq

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".partial")
    writer, n, next_log = None, 0, log_every
    try:
        for b in batches:
            if b.num_rows == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp, b.schema, compression="zstd")
            elif b.schema != writer.schema:
                b = b.cast(writer.schema)
            writer.write_batch(b)
            n += b.num_rows
            if n >= next_log:
                log.info("downloaded %d rows ...", n)
                next_log += log_every
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise RuntimeError("download returned no rows")
    os.replace(tmp, out_path)
    return n


def download(cfg, table: str, out_path) -> int:
    """Stream the materialized table to ``out_path`` (parquet). Bounded memory: one batch at a time."""
    client, _ = _client(cfg)
    try:  # Storage Read API: fast; needs bigquery.readsessions.create (e.g. role BigQuery Read Session User)
        from google.cloud import bigquery_storage

        bqs = bigquery_storage.BigQueryReadClient(credentials=client._credentials)
        n = write_batches(client.list_rows(table).to_arrow_iterable(bqstorage_client=bqs), out_path)
    except Exception as e:  # noqa: BLE001 - missing lib/permission/API disabled: paged REST reads (slower, free)
        log.warning("Storage Read API unavailable (%s); falling back to REST paging", str(e)[:300])
        n = write_batches(client.list_rows(table, page_size=2000).to_arrow_iterable(), out_path)
    log.info("downloaded %d rows -> %s", n, out_path)
    return n


if __name__ == "__main__":  # python -m oncopatent.ingest.bigquery [estimate|sql]
    import json
    import sys

    from oncopatent.config import load_config
    from oncopatent.io import setup_logging

    setup_logging()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "estimate"
    c = load_config(overrides=[a.split("--set=", 1)[-1] for a in sys.argv[2:]] + ["project.dataset=real"])
    if cmd == "sql":
        print("-- pass 1\n" + candidate_families_sql(c) + "\n\n-- pass 2\n" + family_publications_sql(c, "<families_table>"))
    else:
        print(json.dumps(estimate(c), indent=2))
