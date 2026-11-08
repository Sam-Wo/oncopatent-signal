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

import pandas as pd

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


def build_candidate_sql(cfg, include_description: bool = False, family_ids_table: str | None = None) -> str:
    ic = cfg["ingest"]
    bq = ic["bigquery"]
    cols = COLUMNS + (["description_localized"] if include_description else [])
    where = bigquery_where_clause(ic["cpc_prefixes"], ic["keywords"])
    sql = (
        f"SELECT {', '.join(cols)}\n"
        f"FROM `{bq['source_table']}`\n"
        f"WHERE priority_date >= {int(bq['min_priority_date'])}\n"
        f"  AND {where}"
    )
    if family_ids_table:
        # second pass: pull *all* publications of the candidate families (other jurisdictions
        # may lack the CPC/keyword hit but belong to the same family)
        sql = (
            f"SELECT {', '.join(cols)}\nFROM `{bq['source_table']}`\n"
            f"WHERE family_id IN (SELECT DISTINCT family_id FROM `{family_ids_table}`)"
        )
    return sql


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
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("date,item,category,estimated_gb,billed_gb,usd\n")
        f.write(f"{dt.date.today()},{label},bigquery,{estimated / 1e9:.2f},{billed / 1e9:.2f},"
                f"{billed / 1e12 * PRICE_PER_TB_USD:.2f}\n")


def materialize(cfg) -> str:
    dest = cfg.get("ingest.bigquery.destination_table")
    if not dest:
        raise RuntimeError("Set ingest.bigquery.destination_table (e.g. myproject.oncopatent.publications_onc)")
    cand = dest + "_candidates"
    run_guarded(cfg, build_candidate_sql(cfg), destination=cand, label="candidates")
    run_guarded(cfg, build_candidate_sql(cfg, family_ids_table=cand), destination=dest, label="family_expand")
    return dest


def download(cfg, table: str, out_path) -> pd.DataFrame:
    client, _ = _client(cfg)
    df = client.list_rows(table).to_dataframe(create_bqstorage_client=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    log.info("downloaded %d rows -> %s", len(df), out_path)
    return df
