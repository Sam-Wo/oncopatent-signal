# Milestone 8 — Landscape

_Generated 2026-11-19 20:58_

Dataset **real**, as of 2026-11-08: 387,355 families.

## Inputs
- Embeddings: **finetuned** (dim 384). 
- Targets/modality: **extractions.parquet (llm:claude-haiku-5-5)**
- GNN forecast: used (forecast_citation_score = mean percentile of member families)
- Cluster labels: rules (0 LLM, 326 rules)

## Map and clusters
UMAP 2D for display; HDBSCAN on a 10D cosine UMAP.
**326 clusters**, noise fraction **46.4%**, cluster size median
432 (range 201–4041).
Top-10 cosine neighbours per family (mean similarity 0.738).

Soft assignment (map and browsing only): 32.5% of families are noise points assigned to the cluster that dominates their top-10 neighbours; 13.9% stay unassigned (no clustered neighbour). Emergence and cluster sizes use core members only.

Scope (share of core members with a target or drug modality): **177 therapeutic** (≥ 50%), **47 mixed** (≥ 20%: delivery platforms, diagnostics), **102 non-therapeutic** (devices, imaging, food extracts, assays).

## Emergence
Method `poisson_slope` over complete priority years 2017–2024
(recent window 2021–2024 vs 2017–2020).
Publication lag: median 552 days from priority to first publication;
lag handling `exclude`; excluded incomplete years: [2025, 2026]
(estimated completeness {'2023': 0.9741, '2024': 0.9594, '2025': 0.5507, '2026': 0.1622}). Field growth +0.050/yr (log);
emergence_score = empirical-Bayes-shrunk excess growth over the field (tau² = 0.0107).

Lag check: with the latest calendar years taken at face value (through 2025),
66% of clusters would show a decline (field +0.000/yr);
with incomplete years handled, 40% do.

### Top-10 emerging clusters (excluding non-therapeutic clusters)
| emergence_rank | label | size | n_prev | n_recent | growth_rate | emergence_score | forecast_citation_score | scope |
|---|---|---|---|---|---|---|---|---|
| 1 | Other modalities (lipid, ionizable) | 334 | 23 | 229 | 0.492 | 0.389 | 0.730 | mixed |
| 2 | FAP · radioligand (fap, nuclide) | 253 | 33 | 166 | 0.408 | 0.312 | 0.868 | therapeutic |
| 3 | TROP2 (ptk7, govitecan) | 319 | 44 | 195 | 0.384 | 0.299 | 0.895 | therapeutic |
| 5 | MAPK14 · small molecule (p38, ck2) | 324 | 22 | 108 | 0.369 | 0.265 | 0.750 | therapeutic |
| 8 | PD-1 · small molecule / other (immune checkpoint, combined) | 237 | 33 | 111 | 0.289 | 0.206 | 0.641 | therapeutic |
| 10 | CDH17 · mAb (cdh17, cadm1) | 209 | 25 | 87 | 0.284 | 0.194 | 0.752 | therapeutic |
| 13 | B7-H3 · mAb (nanobody, b7h7) | 335 | 71 | 195 | 0.249 | 0.183 | 0.885 | therapeutic |
| 17 | Other modalities (exosome, vesicle) | 1318 | 244 | 669 | 0.224 | 0.170 | 0.651 | mixed |
| 18 | small molecule (pyrimidine, ring) | 810 | 175 | 513 | 0.226 | 0.170 | 0.776 | therapeutic |
| 19 | KRAS · small molecule (mutant, therefor) | 1426 | 325 | 960 | 0.219 | 0.166 | 0.962 | therapeutic |

Non-therapeutic clusters that rank in this range and are left out above: #4 Other modalities (electric field, electrode), #6 Other modalities (organoid, culture), #7 Other modalities (segmentation, brain), #9 Other modalities (ultrasonic, image), #11 Other modalities (image, pathological), #12 Other modalities (network, based), #14 Other modalities (image, gastric), #15 Other modalities (management, data), #16 Other modalities (thyroid, nodule).

### Least emergent
| emergence_rank | label | size | n_prev | n_recent | growth_rate | emergence_score |
|---|---|---|---|---|---|---|
| 322 | Other modalities (surgical, locally) | 1722 | 254 | 52 | -0.266 | -0.295 |
| 323 | Other modalities (tea, health) | 924 | 206 | 59 | -0.305 | -0.326 |
| 324 | Other modalities (wine, blueberry) | 773 | 161 | 36 | -0.363 | -0.365 |
| 325 | Other modalities (rice, potato) | 1471 | 256 | 60 | -0.362 | -0.381 |
| 326 | IDO1 · small molecule (dioxygenase, indoleamine) | 457 | 220 | 49 | -0.405 | -0.412 |

## White space (europepmc literature)
Windows 2020–2024 vs 2015–2019;
field growth patents +0.088/yr, literature +0.089/yr (log).
Score = shrunk literature excess growth − shrunk patent excess growth + density_weight × thinness
(density_weight = 0.0).

| topic | n_patents_prev | n_patents_recent | n_pubs_prev | n_pubs_recent | patent_growth | pub_growth | whitespace_score |
|---|---|---|---|---|---|---|---|
| HAVCR2 | 119 | 95 | 567 | 1616 | -0.045 | 0.209 | 0.235 |
| LAG3 | 150 | 172 | 414 | 1568 | 0.027 | 0.266 | 0.229 |
| TNFRSF17 | 214 | 383 | 94 | 442 | 0.116 | 0.309 | 0.173 |
| TIGIT | 84 | 232 | 182 | 1070 | 0.202 | 0.354 | 0.150 |
| PDCD1 | 1215 | 1597 | 8277 | 22397 | 0.055 | 0.199 | 0.143 |
| CTLA4 | 285 | 294 | 2504 | 5283 | 0.006 | 0.149 | 0.138 |
| CD274 | 964 | 1648 | 7625 | 23437 | 0.107 | 0.225 | 0.117 |
| BTK | 306 | 345 | 341 | 707 | 0.024 | 0.146 | 0.116 |
| CD19 | 342 | 390 | 929 | 1797 | 0.026 | 0.132 | 0.102 |
| FOLH1 | 217 | 369 | 1669 | 4371 | 0.106 | 0.193 | 0.086 |
| CDK4 | 252 | 314 | 2078 | 3861 | 0.044 | 0.124 | 0.077 |
| CD3E | 533 | 999 | 32 | 104 | 0.126 | 0.234 | 0.073 |

## Europe PMC live demo (real literature counts)
Targets TACSTD2, NECTIN4, CLDN18, FOLH1, KRAS, CDH6, publication years 2016–2025
(title/abstract mentions of the symbol or aliases AND cancer terms). 6 live requests,
54 cache hits. Totals: {'CDH6': 58, 'CLDN18': 445, 'FOLH1': 7105, 'KRAS': 17189, 'NECTIN4': 425, 'TACSTD2': 843}.
Annual log growth, second vs first half of the period: {'CDH6': 0.097, 'CLDN18': 0.39, 'FOLH1': 0.158, 'KRAS': 0.062, 'NECTIN4': 0.298, 'TACSTD2': 0.326}.
File: `C:\Users\SamWo\Desktop\projects\oncopatent signal\artifacts\real\landscape\europepmc_demo.csv`.

## Caveats
- Unclustered families: HDBSCAN leaves 46% of families as noise. Most get a *soft*
  cluster from their nearest neighbours for the map and browsing (flagged `cluster_assignment = soft`), but
  emergence, sizes and labels use core members only, so they describe the denser part of the field.
- Scope: the oncology filter keeps any family whose text is about cancer, so some clusters are not drug
  programs (diet and food extracts, surgical and imaging devices, diagnostics). They are flagged
  `non_therapeutic` from the share of members with a target or drug modality (a heuristic: a drug platform
  described without target or modality can land in `mixed` or below), and the top-10 table leaves them out.
- Clusters can mix several (target, modality) topics; the label names the dominant ones.
- Growth is measured on priority years and relative to the whole field, so "emergent" means faster
  than oncology filings overall, not merely growing.
- White space compares counts, not inventive scope: a thin patent count can mean freedom to operate,
  a scientific dead end, or simply that patents use different vocabulary than papers. Not legal advice.
- Real literature counts use title/abstract matching of symbols and aliases; ambiguous short aliases are
  dropped (`landscape.europepmc.EXCLUDE_TERMS`), which under-counts some targets (e.g. MET, KIT).
