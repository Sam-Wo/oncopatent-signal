"""Canonical file locations for every stage output (the data contracts).

All stages must read and write through these helpers so the synthetic and real
datasets never mix and the web app knows where to look. See docs/data_contracts.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from oncopatent.config import REPO_ROOT

if TYPE_CHECKING:
    from oncopatent.config import Config


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


class Paths:
    def __init__(self, cfg: Config):
        ds = cfg.dataset
        self.dataset = ds
        self.data = _abs(cfg["paths"]["data_root"]) / ds
        self.raw = self.data / "raw"
        self.processed = self.data / "processed"
        self.cache = self.data / "cache"
        self.artifacts = _abs(cfg["paths"]["artifacts_root"]) / ds
        self.reports = _abs(cfg["paths"]["reports_root"]) / ds
        self.gold = _abs(cfg["paths"]["gold_dir"])
        self.aliases_file = _abs(cfg["paths"]["aliases_file"])
        self.aliases_extra = [_abs(x) for x in (cfg["paths"].get("aliases_extra") or [])]
        self.window = int(cfg["labels"]["window_years"])

    def ensure(self) -> Paths:
        for d in (self.raw, self.processed, self.cache, self.artifacts, self.reports):
            d.mkdir(parents=True, exist_ok=True)
        return self

    # ---------------- 1. ingest ----------------
    @property
    def raw_publications(self) -> Path:  # BigQuery-shaped nested rows (parquet)
        return self.raw / "publications_nested.parquet"

    @property
    def publications(self) -> Path:  # flattened, one row per publication
        return self.processed / "publications.parquet"

    @property
    def families(self) -> Path:
        return self.processed / "families.parquet"

    @property
    def family_citations(self) -> Path:
        return self.processed / "family_citations.parquet"

    # synthetic-world side tables (only for dataset=synthetic)
    @property
    def synthetic_dir(self) -> Path:
        return self.raw / "synthetic"

    # ---------------- 2. extraction ----------------
    @property
    def extractions(self) -> Path:
        return self.processed / "extractions.parquet"

    @property
    def extraction_cache(self) -> Path:
        return self.cache / "extraction"

    @property
    def trial_llm_inputs(self) -> Path:  # rendered CT.gov text per trial (extract_trials input; portable to the homelab)
        return self.processed / "trial_llm_inputs.parquet"

    @property
    def trial_extractions(self) -> Path:  # LLM targets / modality / codes per trial
        return self.processed / "trial_extractions.parquet"

    @property
    def trial_extraction_cache(self) -> Path:
        return self.cache / "trial_extraction"

    @property
    def patent_reassignments(self) -> Path:  # stage `ownership`: recorded US transfers, one row per new owner
        return self.processed / "patent_reassignments.parquet"

    # ---------------- 3. linking ----------------
    @property
    def trials(self) -> Path:  # normalized trial records considered as candidates
        return self.processed / "trials.parquet"

    @property
    def sec_filings(self) -> Path:
        return self.processed / "sec_filings.parquet"

    @property
    def link_candidates(self) -> Path:  # every scored candidate (audit trail)
        return self.processed / "link_candidates.parquet"

    @property
    def links(self) -> Path:  # candidates with confidence >= min_confidence
        return self.processed / "links.parquet"

    @property
    def company_entities(self) -> Path:  # resolved assignee -> entity table
        return self.processed / "company_entities.parquet"

    # ---------------- 4. labels ----------------
    def labels(self, window: int | None = None) -> Path:
        return self.processed / f"labels_w{window or self.window}.parquet"

    # ---------------- 5. embeddings ----------------
    def embedding_dir(self, tag: str) -> Path:  # tag: base | finetuned
        return self.artifacts / "embeddings" / tag

    def embedding_vectors(self, tag: str) -> Path:  # float32 [n, d], L2-normalised
        return self.embedding_dir(tag) / "vectors.npy"

    def embedding_ids(self, tag: str) -> Path:  # parquet: family_id in row order
        return self.embedding_dir(tag) / "ids.parquet"

    # ---------------- 6. dev model ----------------
    def features(self, window: int | None = None) -> Path:
        return self.processed / f"features_w{window or self.window}.parquet"

    def dev_scores(self, window: int | None = None) -> Path:
        return self.processed / f"dev_scores_w{window or self.window}.parquet"

    def shap_values(self, window: int | None = None) -> Path:
        return self.processed / f"shap_w{window or self.window}.parquet"

    # ---------------- 7. GNN ----------------
    @property
    def gnn_forecast(self) -> Path:
        return self.processed / "gnn_forecast.parquet"

    # ---------------- 8. landscape ----------------
    @property
    def landscape_points(self) -> Path:
        return self.processed / "landscape_points.parquet"

    @property
    def clusters(self) -> Path:
        return self.processed / "clusters.parquet"

    @property
    def whitespace(self) -> Path:
        return self.processed / "whitespace.parquet"

    @property
    def neighbors(self) -> Path:
        return self.processed / "neighbors.parquet"

    # ---------------- 9. export / web ----------------
    @property
    def duckdb(self) -> Path:
        return self.data / "oncopatent.duckdb"

    @property
    def web_export(self) -> Path:
        return self.artifacts / "web_export"

    def stage_artifacts(self, stage: str) -> Path:
        p = self.artifacts / stage
        p.mkdir(parents=True, exist_ok=True)
        return p

    def report(self, name: str) -> Path:
        self.reports.mkdir(parents=True, exist_ok=True)
        return self.reports / name
