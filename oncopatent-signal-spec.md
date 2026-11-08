# OncoPatent Signal — Project Spec

> Which oncology patents turn into real drug programs, and where is the field heading?

Hand-off spec for implementation in Claude Code. Scoping decisions below were made deliberately; treat them as constraints, and flag any you think should change before building around them.

---

## 1. Goal

Build an independent, public-data system that:

1. Ingests oncology patents with full text and citation links.
2. Extracts structured facts from each patent (target, modality, payload/linker, assignee).
3. Links patents to real-world development signals (clinical trials, SEC disclosures).
4. Predicts which patents become real programs, with interpretable reasons.
5. Maps the oncology patent landscape: emerging clusters, citation-based forecasts, white space.
6. Presents all of this in an explorable web interface.

It doubles as a portfolio piece, so it should show NLP, deep learning, graph ML and interpretable ML end to end, with clean code, documentation and an honest evaluation.

## 2. Fixed decisions

| Topic | Decision |
|---|---|
| Name | **OncoPatent Signal** (not "PatentPulse", which is taken; not "OncoPat", which reads as pathology) |
| Scope | Oncology broadly. ADCs are a showcase view, not the boundary. |
| Ownership | Built independently of the employer, on personal time and hardware, using **public data only**. The employer may use it later. Check the employment contract's IP clause before publishing. |
| Patent source | **Google Patents Public Datasets on BigQuery**. A USPTO account exists and is optional for later enrichment (legal status, prosecution history). |
| Ground truth | **Tiered labels** from clinical trials and SEC filings traceable to a patent (see §5). |
| Label window | **5 years** from priority date by default, **configurable** (to rerun at 7 or 10 years). |
| Budget | Low three figures (USD), covering GPU rental and LLM extraction combined. |

## 3. Architecture

```
BigQuery (Google Patents) ──► 1. Ingestion ──► local store (Parquet + Postgres/DuckDB)
                                   │
                                   ▼
                             2. LLM extraction ──► structured patent records
                                   │
ClinicalTrials.gov API v2 ─┐       ▼
SEC EDGAR full-text ───────┼─► 3. Linking engine ──► tiered labels (+ confidence)
(optional) PubMed ─────────┘       │
                                   ▼
                             4. ML core
                                ├─ 4a. Citation-trained patent embeddings (GPU)
                                ├─ 4b. Citation-graph GNN (GPU)
                                ├─ 4c. Development-likelihood model (XGBoost + SHAP)
                                └─ 4d. Landscape: clusters, emergence, white space
                                   │
                                   ▼
                             5. Web app (map, patent pages, scores, white space)
```

Suggested stack: Python, DuckDB or Postgres, PyTorch, sentence-transformers, PyTorch Geometric, XGBoost, SHAP, UMAP, HDBSCAN; FastAPI backend; Next.js frontend with a WebGL scatter view (deck.gl or regl-scatterplot) for the map. Docker for reproducibility.

## 4. Layer details

### 4.1 Ingestion

- Source: `patents-public-data.patents.publications` on BigQuery.
- Oncology filter as a starting point, to be refined against hand-checked samples:
  - CPC `A61P35` (antineoplastic agents)
  - CPC `C07K16/30` and children (antibodies against tumour-associated antigens)
  - CPC `A61K47/68` and children (antibody conjugates, which covers ADCs)
  - plus a keyword pass on title and abstract (cancer, tumour/tumor, carcinoma, neoplasm, …) to catch misclassified filings
- Pull: publication number, family ID, priority date, filing date, assignees (harmonized), inventors, CPC codes, title, abstract, claims, description where available, cited and citing publications.
- **Deduplicate to patent family level.** The family is the unit of analysis, since one invention appears as many publications across jurisdictions.
- **Cost control:** BigQuery bills by bytes scanned. Filter on CPC early, select only needed columns, materialize the oncology subset once into your own table or Parquet, and work from that. Do a dry run before every big query.

### 4.2 LLM extraction

- Input: abstract + independent claims (not the full description, to save cost).
- Output schema (JSON, validated with Pydantic):
  - `targets` (gene symbols, normalized to HGNC)
  - `modality` (small molecule, mAb, ADC, bispecific, CAR-T, cell therapy, vaccine, RNA, radioligand, other)
  - `payload`, `linker` (ADC only)
  - `indications` (cancer types)
  - `claim_type` (composition of matter, method of use, formulation, combination, process)
  - `drug_codes` mentioned (e.g. "DS-8201"), if any
- Use a cheap model for the bulk run; spot-check about 100 records by hand and report extraction accuracy.
- Cache every response, keyed by family ID + prompt version, so reruns cost nothing.

### 4.3 Linking engine (the hardest part)

Patents rarely name a drug code, so linking is its own matching problem.

- **Candidates:** for each patent family, find trials (ClinicalTrials.gov API v2) and SEC filings (EDGAR full-text search) by the same or an affiliated sponsor, with an overlapping target and modality, and a start date after the priority date.
- **Assignee resolution:** map assignee names to sponsor/company entities (subsidiaries, acquisitions, licensors). Keep a hand-maintainable alias table.
- **Scoring:** combine assignee match, target match, modality match, drug-code match and time plausibility into a link confidence.
- **Gold set:** hand-pick known patent → program pairs (e.g. trastuzumab deruxtecan / Enhertu, enfortumab vedotin / Padcev, plus non-ADC oncology examples) and a matching set of known non-links. Report linking precision and recall on this set. This evaluation is a key portfolio piece in itself.

## 5. Labels

| Tier | Meaning |
|---|---|
| 2 (strong positive) | Linked interventional clinical trial registered within the window |
| 1 (weak positive) | SEC filing or press mention of a linked program, no trial within the window |
| 0 (negative) | No linked signal within the window, **and** the full window has elapsed |
| excluded | Window not yet elapsed (too recent to label) |

- `LABEL_WINDOW_YEARS = 5` lives in config; the whole pipeline must rerun cleanly with 7 or 10.
- Train either as ordinal/multiclass, or binary (tier ≥ 1) with sample weights. Compare both.
- Expect heavy class imbalance. Report PR-AUC, not just ROC-AUC.

## 6. ML core

### 6a. Citation-trained patent embeddings (GPU)

- Start from a patent- or biomedical-aware encoder (candidates to evaluate: Google's BERT for Patents, PatentSBERTa, or a general sentence-transformer). Pick by baseline performance, not by name.
- Fine-tune contrastively: a citing–cited pair is a positive; other patents in the batch are negatives (MultipleNegativesRankingLoss). Hard negatives come from the same CPC class but with no citation link.
- Evaluate on held-out citation retrieval (recall@k), before vs after fine-tuning. That before-and-after comparison is the headline result.

### 6b. Citation-graph GNN (GPU)

- Nodes are patent families, with fine-tuned embeddings + extracted features; edges are citations.
- Task: temporal link prediction. Train on citations up to year T and predict citations made after T.
- Start with GraphSAGE in PyTorch Geometric; compare against simple baselines (embedding cosine, common neighbours). Baselines are mandatory.
- Use the outputs to forecast which areas will draw citations next.

### 6c. Development-likelihood model (CPU)

- XGBoost on features known **at or shortly after the priority date only**: claim breadth (number and length of independent claims), claim type, modality, target novelty, assignee size and track record, family size and jurisdictions, early forward citations, embedding-based novelty (distance to prior art).
- **Strict temporal split** (train on older priority years, test on newer). No random splits.
- **Leakage audit:** no feature may encode information from after the prediction date. Document this explicitly.
- SHAP for global feature importance and per-patent explanations shown in the UI.

### 6d. Landscape analysis

- UMAP on fine-tuned embeddings for the map; HDBSCAN for clusters; LLM-generated cluster labels from representative patents.
- **Emergence:** clusters whose filing rate is growing fastest, relative to their size, in recent years.
- **White space:** compare patent density with literature density (PubMed/Europe PMC, by target or topic) to find areas where publications are booming but patents are thin. Treat this as a stretch goal.

## 7. Web interface

- **Landscape map:** every patent family as a point, coloured by cluster, modality or development score; search by target, assignee or drug; filter by year range.
- **Patent page:** extracted facts, linked trials and filings with confidence, development score with SHAP explanation, nearest neighbours.
- **Emerging fields** and **white space** views.
- **ADC showcase** preset view.
- Clear disclaimer that this is research software, not legal or freedom-to-operate advice.

## 8. Budget plan (low three figures)

- **BigQuery:** materialize the subset once and use the free monthly query allowance where possible. Dry-run every query.
- **LLM extraction:** cheap model, abstracts + claims only, cached. Run on a 500-patent pilot first and extrapolate cost before the full run.
- **GPU:** rent by the hour (e.g. a single A100 or similar) for 6a and 6b only. Develop and debug on a small sample on CPU first, then rent for the real training runs. Check current rental prices before booking.
- Track actual spend in a simple log in the repo.

## 9. Milestones

1. **Data:** BigQuery oncology subset, family deduplication, local store, basic stats notebook.
2. **Extraction:** schema, 500-patent pilot, accuracy check, full run.
3. **Linking:** trial and SEC matching, alias table, gold set, precision/recall report.
4. **Labels:** tiered labels with configurable window, class balance report.
5. **Embeddings:** baseline vs fine-tuned retrieval evaluation (GPU).
6. **Development model:** XGBoost + SHAP, temporal evaluation, leakage audit.
7. **GNN:** temporal link prediction vs baselines (GPU).
8. **Landscape:** UMAP, clusters, emergence, white space.
9. **Web app:** map, patent pages, views.
10. **Write-up:** README, methods, results, limitations; optional blog post.

Each milestone should end in something runnable and a short results note, so the project stays useful even if later milestones slip.

## 10. Repository and quality

- Config-driven pipeline (`config.yaml`: CPC filters, label window, model choices, paths).
- Reproducible: pinned dependencies, Docker, random seeds, data versioning (DVC or dated Parquet snapshots).
- Tests for parsing, linking and label generation.
- No secrets in the repo; API keys via environment variables.
- README leads with the question, the headline results and screenshots, then methods.

## 11. Open questions to settle during the build

- Final oncology CPC/keyword filter, tuned on a hand-checked sample.
- How to treat licensing and acquisitions in assignee resolution (a patent filed by A and developed by B).
- Whether to include non-US full text; BigQuery full-text coverage varies by jurisdiction.
- Whether 6b adds enough over 6a to justify its GPU time; decide after the 6a results are in.
- Public hosting: static export of the map vs. live backend.
