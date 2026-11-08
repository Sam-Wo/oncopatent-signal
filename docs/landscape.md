# Landscape analysis (Milestone 8)

`python -m oncopatent run landscape` — module `oncopatent.landscape`, config section `landscape:`.

The stage answers *where is the field heading?* with three products: a **map** of every patent
family with clusters and nearest neighbours, an **emergence** ranking of clusters, and a
**white-space** table of targets whose literature is booming while patents stay thin. Outputs follow
`docs/data_contracts.md` §8; results are written to `reports/{ds}/08_landscape.md`.

## Inputs and fallbacks

Each input degrades gracefully so the stage runs on partial upstreams; the choice is logged and
recorded in `metrics.json → inputs` and in the report.

| input | preferred | fallback(s) |
|---|---|---|
| embeddings | `embeddings.use_for_downstream` tag (`finetuned`) | `base` → TF-IDF (1–2-grams, title+abstract) + TruncatedSVD(`tfidf_dim`), L2-normalised |
| targets / modality | `extractions.parquet` (valid rows, ≥90% coverage) | `oncopatent.textmatch` on title + abstract |
| GNN forecast | `gnn_forecast.parquet` | none (`forecast_citation_score` = null) |

A stored embedding matrix is only used if it covers ≥98% of families (a tiny gap is filled with the
mean vector and logged).

## Map, clusters, neighbours (`mapping.py`)

- **Display layout:** UMAP to 2D (`landscape.umap`, cosine, fixed seed). Used only for drawing.
- **Clustering:** HDBSCAN (`sklearn.cluster.HDBSCAN`, `landscape.hdbscan`) on a separate 10-D cosine
  UMAP with `min_dist=0` (`landscape.cluster_umap`). Clustering the 2D layout is avoided on purpose:
  2D UMAP tears and compresses neighbourhoods, and density there is a plotting artefact.
  Cluster ids are relabelled by size (0 = largest); noise is `-1`.
- **Neighbours:** top-`n_neighbors` cosine neighbours per family in the *full-dimensional*
  embedding space (exact, chunked matrix product) → `paths.neighbors`.
- **Representatives:** the `n_representatives` families closest to each cluster's mean direction.

## Cluster labels (`labels.py`)

- **`rules`** (default): dominant target(s) (≥25% share; a second target if ≥30%) + dominant modality
  (≥40%), plus a qualifier — the dominant ADC payload class ("topoisomerase payloads", "auristatin
  payloads", …) for ADC clusters, otherwise the top-2 **c-TF-IDF** title keywords (class-based TF-IDF,
  BERTopic formula) with target aliases, modality words and patent boilerplate removed. Example:
  `TROP2 · ADC (topoisomerase payloads)`. Duplicates get the next distinctive keyword, then `#2`.
- **`llm`**: the cluster profile (target/modality/payload/assignee shares, keywords) and the titles and
  abstracts of the representative patents go to Claude (`landscape.llm.model`, default
  `claude-haiku-5-5`) via the Anthropic SDK with a versioned system prompt
  (`PROMPT_VERSION = cluster-label-v1`, `cache_control` on the system block) and a JSON-schema
  structured output `{label, description}`. Responses are cached at
  `data/{ds}/cache/cluster_labels/{hash}__{prompt_version}.json` (hash of model + prompt version +
  prompt), so reruns are free. On missing credentials the labeler disables itself after the first
  failure; refusals, invalid JSON or API errors fall back to the rules label for that cluster.
  `label_source` records which path produced each label.

## Emergence (`emergence.py`)

**Counts.** Per cluster, families per priority year; the field is all families (incl. noise).

**Publication lag.** A family is only visible once it publishes (~18 months after priority), so the
latest priority years are under-counted as of `project.as_of_date` — read naively, that looks like a
decline everywhere. We estimate each priority year's *completeness*

  c(Y) = mean over priority days d in Y of F(as_of − d),

with F the empirical CDF of (earliest publication − priority) on mature families (priority ≥6 years
before as_of, so F is not itself truncated); fallback: a step at `publication_lag_months`.

- `lag_handling: exclude` (default): use only years with c(Y) ≥ `min_completeness` (0.95).
- `lag_handling: nowcast`: also use years with c(Y) ≥ `nowcast_min_completeness`, with c(Y) entering
  the model as an exposure (Poisson offset log c(Y)) — expected observed count = rate × completeness.

Years after the last priority year present in the data are never used. The report shows the
completeness estimates, the excluded years and a *naive* diagnostic (latest calendar years taken at
face value) to make the effect visible.

**Growth.** Over the last 2N analysed years (N = `emergence_recent_years`):
- `poisson_slope` (default): log-linear Poisson regression log E[n_y] = a + b(y − ȳ) + log c(y);
  `growth_rate` = b (annual log growth), SE from the Fisher information.
- `window_ratio`: log of the exposure-adjusted rate in the recent N years vs the previous N years
  (0.5 pseudo-counts) divided by N; delta-method SE.

**Score.** `emergence_score` is the empirical-Bayes (DerSimonian–Laird random-effects) posterior of
the *excess* growth over the field (`growth_rate − field growth`), shrunk towards 0 with each
cluster's own SE — "growing faster than oncology overall, relative to its size", with small noisy
clusters pulled towards the field. `emergence_rank` 1 = most emergent.

**GNN forecast.** When `gnn_forecast.parquet` exists, `forecast_citation_score` is the mean
within-dataset percentile of members' `predicted_future_citations` (0.5 = average).

## White space (`whitespace.py`, `europepmc.py`)

Per target: patent families mentioning the target (complete priority years) and publications, in two
aligned calendar windows (recent `whitespace.recent_years` vs the previous ones, ending at the last
complete patent year). Growths are annualised log ratios with 0.5 pseudo-counts, taken relative to
their own field (literature and patents grow at different base rates), and shrunk with the same
empirical-Bayes procedure so tiny counts cannot dominate:

  whitespace_score = shrunk literature excess growth − shrunk patent excess growth
                     [+ density_weight × clip(median − log patents-per-paper, ±2)]

`density_weight` defaults to 0 (see validation). `by_modality: true` adds target × modality rows
(literature stays per target). Extra diagnostic columns: `patent_excess_shrunk`, `pub_excess_shrunk`,
`growth_gap`, `thinness`.

**Literature source** (`whitespace.source`): `auto` = `synthetic` for non-real datasets
(`literature_counts.parquet`), `europepmc` for real data.

**Europe PMC client.** One request per (target, year):
`search?query=...&format=json&pageSize=1&resultType=lite`, reading `hitCount`. Query:

    (TITLE_ABS:"<symbol>" OR TITLE_ABS:"<alias>" …) AND (TITLE_ABS:cancer OR … ) AND PUB_YEAR:<y>

Aliases come from `vocab.TARGETS`; ambiguous ones (`vocab.AMBIGUOUS_ALIASES` plus English-word
symbols such as MET, KIT, AR) and non-ASCII forms are dropped. Title/abstract (not full text) keeps
passing mentions out. The client paces requests (`min_interval_s`), retries 429/5xx/network errors
with exponential backoff, sends a User-Agent (set `ONCO_CONTACT_EMAIL` to include a contact), and
caches every answer under `data/{ds}/cache/europepmc/` keyed by the query hash — interrupted runs
resume, reruns make no requests. A live **demo** for a handful of real targets
(`europepmc.demo_targets`, last `demo_years` complete years) is written to
`artifacts/{ds}/landscape/europepmc_demo.csv` on every run (`run_demo: false` to skip; never fatal).

## Validation on the synthetic world (`validation.py`)

Evaluation code only reads `truth_families.parquet`, `topic_intensity.parquet` and the generator's
`BREAKOUTS` / `DECLINES` / `LIT_BOOMS`:
- each cluster's dominant *true* topic (target, modality) and its true growth = the same estimator
  applied to the generating intensity over the same years → Spearman(emergence_score, true growth);
- precision@10 of the emergence ranking against BREAKOUTS (topics that also DECLINE are excluded),
  with the breakout base rate and an oracle ceiling for context; where the DECLINES clusters land;
- ranks / precision / AUC of the planted LIT_BOOMS targets in the white-space table;
- sensitivity over estimator × lag handling and over `density_weight`.

## Outputs

| file | content |
|---|---|
| `data/{ds}/processed/landscape_points.parquet` | family_id, x, y, cluster_id |
| `data/{ds}/processed/clusters.parquet` | contract columns + label_source, rules_label, description, keywords, top_target_shares, growth_se, excess_growth, n_recent, n_prev |
| `data/{ds}/processed/neighbors.parquet` | family_id, neighbor_family_id, rank, similarity |
| `data/{ds}/processed/whitespace.parquet` | contract columns + diagnostics |
| `artifacts/{ds}/landscape/` | `metrics.json`, `map_clusters.png`, `map_modality.png`, `emergence.png`, `whitespace.png`, `europepmc_demo.csv`, `validation_*.csv` (synthetic) |
| `reports/{ds}/08_landscape.md` | results note |

## Caveats

- Emergence is measured on priority years and relative to the whole field; it says nothing about
  commercial value. Clusters can mix topics.
- White space compares counts, not claim scope. Thin patenting can mean opportunity, a scientific
  dead end, or different vocabulary in patents vs papers. Research software — not legal or
  freedom-to-operate advice.
- Literature counts depend on alias quality; dropping ambiguous aliases under-counts some targets.
- The `density_weight` default and the emergence method were checked against the synthetic truth,
  so the synthetic validation numbers are mildly optimistic for those choices.
