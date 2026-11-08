# Data contracts

Every stage reads and writes through `oncopatent.paths.Paths` (get it via `cfg.paths`).
Paths are namespaced by dataset (`synthetic` | `real`) so the two never mix:
`data/{dataset}/{raw,processed,cache}`, `artifacts/{dataset}/...`, `reports/{dataset}/`.

Each stage is a module `oncopatent.<stage>.stage` exposing `run(cfg) -> dict` (a metrics
summary dict). Stages are run with `python -m oncopatent run <stage>`. Each stage also writes
a short markdown results note to `cfg.paths.report("NN_<stage>.md")` via `oncopatent.io.write_report`.

**Unit of analysis = patent family** (`family_id`, string). Dates are `datetime64[ns]`
(pandas Timestamp) unless noted. List columns are Python lists in pandas / list types in Parquet.

The "data as of" date is `cfg.as_of` (`project.as_of_date`). Nothing after that date exists.

---

## 1. ingest  (`oncopatent.ingest.stage`)

### `paths.raw_publications` — BigQuery-shaped nested rows
Same column names/nesting as `patents-public-data.patents.publications` (subset):
`publication_number, application_number, country_code, kind_code, family_id, publication_date (int YYYYMMDD),
filing_date (int), priority_date (int), title_localized [{text, language}], abstract_localized [...],
claims_localized [...], description_localized [...], assignee_harmonized [{name, country_code}],
inventor_harmonized [{name, country_code}], cpc [{code, inventive, first}],
citation [{publication_number, type, category, filing_date}]`.

### `paths.publications` — flattened, one row per publication
| column | type | notes |
|---|---|---|
| publication_number | str | e.g. `US-2019123456-A1` (synthetic numbers contain an `S`, e.g. `US-2019S012345-A1`) |
| family_id | str | DOCDB family |
| country_code, kind_code | str | |
| publication_date, filing_date, priority_date | datetime | |
| title, abstract, claims, description | str or null | English text only (null if no English) |
| assignees | list[str] | harmonized names, original casing |
| inventors | list[str] | |
| cpc_codes | list[str] | e.g. `A61K47/6803` |
| cited_publications | list[str] | publication numbers this publication cites |
| cpc_hit, keyword_hit, negative_hit | bool | candidate-filter flags |
| is_oncology | bool | final filter decision (see `ingest/filters.py`) |

### `paths.families` — one row per family (only `is_oncology` families)
| column | type | notes |
|---|---|---|
| family_id | str | primary key |
| rep_publication_number | str | representative English publication (pref order `ingest.english_preference`) |
| priority_date | datetime | earliest priority date in family |
| earliest_filing_date, earliest_publication_date | datetime | |
| priority_year | int | |
| title, abstract, claims | str | from representative (fallback: any English member) |
| independent_claims | list[str] | parsed from claims (claims not referring to another claim) |
| n_claims, n_independent_claims | int | |
| assignees | list[str] | union across members, original strings |
| assignee_primary | str | first assignee of representative publication |
| inventors | list[str] | |
| cpc_codes | list[str] | union |
| cpc_main | str | first/inventive CPC of the representative |
| countries | list[str] | jurisdictions in family |
| n_publications, n_jurisdictions | int | |
| publication_numbers | list[str] | |
| n_backward_citations | int | all backward citations (in + out of subset) |

### `paths.family_citations` — citation edges between in-subset families
| column | type | notes |
|---|---|---|
| citing_family_id, cited_family_id | str | both in `families` |
| citation_date | datetime | publication date of the earliest citing publication that carries the citation |
| category | str or null | X/Y/A etc. when known |
Deduplicated on (citing, cited). Self-loops removed.

### Synthetic only: `paths.synthetic_dir`
Ground truth for evaluating the pipeline (never read by production logic except evaluation code):
- `truth_families.parquet`: family_id, is_oncology, true_targets (list), true_modality, true_payload, true_linker,
  true_indications (list), true_claim_type, true_drug_codes (list), program_id (nullable), is_program_seed (bool),
  latent_quality (float), company_id
- `truth_programs.parquet`: program_id, company_id, developer_company_id, target, modality, drug_code,
  seed_family_id, first_trial_date (nullable), first_sec_date (nullable), relationship (self|subsidiary|acquired|licensee)
- `truth_links.parquet`: family_id, source (ctgov|sec), record_id — the true family→record links
- `companies.parquet`: company_id, name, kind, size, public, cik, parent_id, acquired_by, acquired_year, aliases (list)
- `trials_raw.jsonl`: ClinicalTrials.gov v2-shaped study JSON (one per line), `synthetic: true`
- `sec_raw.jsonl`: EDGAR-like filing records with text snippets, `synthetic: true`
- `literature_counts.parquet`: target, year, n_publications (stand-in for Europe PMC counts)
- `aliases_seed.csv`: an incomplete hand-maintained alias table (same format as `data/aliases/company_aliases.csv`)

## 2. extract  (`oncopatent.extract.stage`)

### `paths.extractions`
| column | type | notes |
|---|---|---|
| family_id | str | |
| targets | list[str] | HGNC symbols (normalised with `vocab.normalize_target`) |
| modality | str | one of `vocab.MODALITIES` |
| payload, linker | str or null | ADC only |
| indications | list[str] | canonical names from `vocab.INDICATIONS` keys where possible |
| claim_type | str | one of `vocab.CLAIM_TYPES` |
| drug_codes | list[str] | upper-case, e.g. `DS-8201` |
| extractor | str | `rules` or `llm:<model>` |
| prompt_version | str | |
| valid | bool | passed Pydantic validation (`schemas.PatentExtraction`) |
Cache: `paths.extraction_cache / f"{family_id}__{prompt_version}__{model}.json"` (raw LLM responses).

## 3. link  (`oncopatent.link.stage`)

### `paths.trials` — normalised candidate trial records
nct_id, title, sponsor, collaborators (list), interventions (list[str] names), intervention_text (str),
conditions (list), start_date, first_post_date, study_type, phases (list), targets (list, HGNC — extracted),
modality (str or null — extracted), drug_codes (list — extracted), source_url

### `paths.sec_filings` — normalised SEC filing hits
accession_no, cik, company_name, form, filed_date, snippet, targets (list), modality, drug_codes (list), source_url

### `paths.company_entities` — assignee resolution
raw_name, entity_id, entity_name, relation (self|subsidiary|acquired|licensee|fuzzy), match_score, since_year

### `paths.link_candidates` — every scored family↔record pair (audit trail)
family_id, source (`ctgov`|`sec`), record_id, record_date, sponsor, assignee_score, target_score,
modality_score, drug_code_score, time_score, confidence (0–1), lag_years, is_interventional (bool), phase (str)

### `paths.links` — candidates with `confidence >= link.min_confidence`, same columns.

## 4. labels  (`oncopatent.labels.stage`)

### `paths.labels(window)` — `labels_w{N}.parquet`
| column | type | notes |
|---|---|---|
| family_id | str | |
| priority_date | datetime | |
| window_years | int | |
| window_end | datetime | priority_date + N years |
| status | str | `labeled` or `excluded` (window not elapsed by as_of) |
| tier | Int64 (nullable) | 2 trial in window, 1 SEC/press only, 0 none and window elapsed, null if excluded |
| first_trial_date, first_sec_date | datetime or NaT | earliest linked signal |
| max_link_confidence | float | |
| n_linked_trials, n_linked_filings | int | |

## 5. embed  (`oncopatent.embed.stage`)
- `paths.embedding_vectors(tag)`: `float32 [n, d]`, L2-normalised. Tags:
  - `base`: zero-shot encoder (best baseline candidate). Has no citation signal, so it is leakage-safe for everything.
  - `finetuned`: contrastively fine-tuned on all citations (except held-out retrieval queries). **For the map and neighbours only.**
  - `finetuned_pre{YEAR}`: fine-tuned only on citations dated before `{YEAR}-01-01`. Leakage-safe for temporal tasks whose cutoff is ≥ YEAR.
- `paths.embedding_ids(tag)`: parquet with one column `family_id`; row order matches the vectors.
- `paths.embedding_dir(tag)/meta.json`: model name, dim, created, text fields, `citation_cutoff` (null = all citations),
  `citation_signal`, `leakage_safe_for`.
- `artifacts/{ds}/embed/metrics.json`: retrieval recall@k / MRR for the baselines and before vs after fine-tuning.
- Helpers in `oncopatent.embed.store`: `resolve_tag(cfg)` (non-temporal consumers: `embeddings.use_for_downstream`, falling
  back to `base`) and **`leakage_safe_tag(cfg, year)`** (temporal consumers: the largest `finetuned_pre{Y}` with Y ≤ year, else `base`).
  The dev model and the GNN must use `leakage_safe_tag`.

## 6. gnn  (`oncopatent.gnn.stage`)
- `paths.gnn_forecast`: family_id, predicted_future_citations (expected new in-subset citations over the next 3 years,
  from a model refitted on all edges up to `as_of`), split_year (= the as-of year)
- `artifacts/{ds}/gnn/metrics.json`: temporal link prediction (train < `gnn.split_year`) ROC-AUC/AP/hits@k for GraphSAGE,
  an MLP ablation and the baselines (embedding cosine, common neighbours, Adamic-Adar, preferential attachment), plus forecast validation
- `artifacts/{ds}/gnn/backtest_forecast.parquet`: forecasts made at `split_year` vs realised citations (validation)

## 7. devmodel  (`oncopatent.devmodel.stage`)
- `paths.features(window)` — family_id + feature columns (all computed from information available at
  `priority_date + devmodel.feature_horizon_months`) + `priority_year`
- `paths.dev_scores(window)` — family_id, score (P(tier≥1)), score_multiclass_tier2 (P(tier=2), optional),
  split (`train`|`test`|`unlabeled`), tier (nullable)
- `paths.shap_values(window)` — long format: family_id, feature, value (float), shap (float)
- `artifacts/{ds}/devmodel/metrics.json`, `.../feature_importance.json`, `docs/leakage_audit.md`

## 8. landscape  (`oncopatent.landscape.stage`)
- `paths.landscape_points` — family_id, x, y (UMAP 2D), cluster_id (int, -1 noise)
- `paths.clusters` — one row per cluster (noise -1 may be present; consumers skip it): cluster_id, label, size, top_targets (list), top_modalities (list), top_assignees (list),
  representative_family_ids (list), yearly_counts (JSON str {year: n}), growth_rate, emergence_score,
  emergence_rank, forecast_citation_score (from GNN if available)
- `paths.neighbors` — family_id, neighbor_family_id, rank, similarity (top-10 cosine neighbours)
- `paths.whitespace` — topic (target symbol), modality (nullable), n_patents_recent, n_patents_prev,
  n_pubs_recent, n_pubs_prev, patent_growth, pub_growth, whitespace_score, source (`europepmc`|`synthetic`)

## 9. export  (`oncopatent.export.stage`)
- `paths.duckdb` — DuckDB database with one table per processed parquet (views for the API)
- `paths.web_export` — static JSON for a static-hosted map (`points.json`, `clusters.json`, `families/{id}.json`)
