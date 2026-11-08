# Milestone 8 — Landscape

_Generated 2026-11-08 12:47_

Dataset **synthetic**, as of 2026-11-08: 5,845 families.

## Inputs
- Embeddings: **finetuned** (dim 384). 
- Targets/modality: **extractions.parquet (rules)**
- GNN forecast: used (forecast_citation_score = mean percentile of member families)
- Cluster labels: rules (0 LLM, 75 rules)

## Map and clusters
UMAP 2D for display; HDBSCAN on a 10D cosine UMAP.
**75 clusters**, noise fraction **8.1%**, cluster size median
65 (range 40–195).
Top-10 cosine neighbours per family (mean similarity 0.971).

## Emergence
Method `poisson_slope` over complete priority years 2017–2024
(recent window 2021–2024 vs 2017–2020).
Publication lag: median 565 days from priority to first publication;
lag handling `exclude`; excluded incomplete years: [2025, 2026]
(estimated completeness {2023: 1.0, 2024: 0.9996, 2025: 0.2988, 2026: 0.0}). Field growth +0.130/yr (log);
emergence_score = empirical-Bayes-shrunk excess growth over the field (tau² = 0.0091).

Lag check: with the latest calendar years taken at face value (through 2025),
67% of clusters would show a decline (field +0.000/yr);
with incomplete years handled, 25% do.

### Top-10 emerging clusters
| emergence_rank | label | size | n_prev | n_recent | growth_rate | emergence_score | forecast_citation_score |
|---|---|---|---|---|---|---|---|
| 1 | HER3 · ADC (topoisomerase payloads) | 77 | 19 | 57 | 0.315 | 0.135 | 0.752 |
| 2 | TIGIT · mAb (dosing, regimens) | 50 | 10 | 33 | 0.359 | 0.134 | 0.745 |
| 3 | KRAS · vaccine (vaccines, epitopes) | 70 | 10 | 45 | 0.329 | 0.131 | 0.591 |
| 4 | B7-H3 · ADC (topoisomerase payloads) | 99 | 18 | 67 | 0.297 | 0.127 | 0.692 |
| 5 | GPRC5D / CD3 · bispecific (myeloma, refractory) | 91 | 16 | 74 | 0.285 | 0.119 | 0.738 |
| 6 | CDH6 · ADC (topoisomerase payloads) | 44 | 10 | 33 | 0.315 | 0.112 | 0.693 |
| 7 | SSTR2 · radioligand (imaging, ligands) | 52 | 8 | 44 | 0.296 | 0.109 | 0.784 |
| 8 | PSMA · radioligand (imaging, ligands) | 98 | 22 | 72 | 0.268 | 0.108 | 0.743 |
| 9 | CD3 / BCMA · bispecific (myeloma, acute myeloid) | 83 | 18 | 60 | 0.262 | 0.099 | 0.657 |
| 10 | CLDN18.2 · CAR-T (pancreatic, combination therapies) | 62 | 14 | 46 | 0.270 | 0.097 | 0.669 |

### Least emergent
| emergence_rank | label | size | n_prev | n_recent | growth_rate | emergence_score |
|---|---|---|---|---|---|---|
| 71 | PD-L1 · mAb (bladder, epitopes) | 59 | 20 | 14 | -0.056 | -0.115 |
| 72 | WEE1 · small molecule (platinum-resistant, ovarian) | 51 | 16 | 11 | -0.089 | -0.122 |
| 73 | Other modalities (fibroids, uterine) | 74 | 15 | 7 | -0.132 | -0.131 |
| 74 | FGFR2 · small molecule (gastroesophageal, junction) | 63 | 25 | 15 | -0.116 | -0.159 |
| 75 | PD-1 · mAb (melanoma, nsclc) | 100 | 37 | 20 | -0.156 | -0.205 |

## Validation against planted synthetic truth
Topic extraction used for labels/white space vs truth: first target 100.0%,
modality 100.0%. Mean cluster purity (share of the dominant true topic) 84.5%.

| metric | lag-handled | naive (no lag handling) |
|---|---|---|
| Spearman(emergence score, true intensity growth of dominant topic) | **0.734** | 0.698 |
| Precision@10 vs BREAKOUTS (excluding topics that also DECLINE) | **100%** | 80% |
| Mean emergence percentile of DECLINES clusters (1 = top, 0 = bottom) | **0.16** | 0.16 |

Further: Spearman of the unshrunk growth_rate 0.725;
precision@10 vs breakouts within the window 100%;
breakout base rate 37% (oracle precision@10 when ranking by true growth
100%); AUC breakout vs rest 0.919;
6 DECLINES clusters, 100% in the bottom half,
67% in the bottom quartile.
Per-cluster detail: `artifacts/synthetic/landscape/validation_emergence.csv`.

Sensitivity (estimator / lag handling; nowcast equals exclude whenever no partially published year
reaches nowcast_min_completeness = 0.5): {"poisson_slope/exclude": {"spearman_emergence_vs_true_growth": 0.734, "precision_at_10_breakouts": 1.0, "decline_mean_percentile": 0.164}, "poisson_slope/nowcast": {"spearman_emergence_vs_true_growth": 0.734, "precision_at_10_breakouts": 1.0, "decline_mean_percentile": 0.164}, "window_ratio/exclude": {"spearman_emergence_vs_true_growth": 0.727, "precision_at_10_breakouts": 1.0, "decline_mean_percentile": 0.176}, "window_ratio/nowcast": {"spearman_emergence_vs_true_growth": 0.727, "precision_at_10_breakouts": 1.0, "decline_mean_percentile": 0.176}}

White space: planted LIT_BOOMS ranks {'WEE1': 1, 'MUC1': 2, 'MAGEA4': 3, 'LAG3': 4, 'CTAG1B': 5, 'CDH6': 7, 'HAVCR2': 8, 'ROR1': 10};
precision@8 = 88%,
precision@10 = 80%, AUC = 0.989.
Density-term sensitivity (density_weight -> metrics): {'0.0': {'precision_at_8': 0.875, 'auc': 0.9891304347826086}, '0.1': {'precision_at_8': 0.875, 'auc': 0.9972826086956522}, '0.25': {'precision_at_8': 0.875, 'auc': 0.9945652173913043}, '0.5': {'precision_at_8': 0.875, 'auc': 0.9945652173913043}}
(best AUC here at density_weight = 0.1).
The default density_weight = 0 (pure growth gap) was set after a first look at this synthetic world and
because the density term rewards zero-patent targets with flat literature; differences between weights
are small, and any choice made on this validation set makes these numbers mildly optimistic.

## White space (synthetic literature)
Windows 2020–2024 vs 2015–2019;
field growth patents +0.149/yr, literature +0.179/yr (log).
Score = shrunk literature excess growth − shrunk patent excess growth + density_weight × thinness
(density_weight = 0.0).

| topic | n_patents_prev | n_patents_recent | n_pubs_prev | n_pubs_recent | patent_growth | pub_growth | whitespace_score |
|---|---|---|---|---|---|---|---|
| WEE1 | 20 | 17 | 2072 | 7395 | -0.032 | 0.254 | 0.193 |
| MUC1 | 9 | 23 | 1981 | 11464 | 0.181 | 0.351 | 0.153 |
| MAGEA4 | 6 | 10 | 1930 | 8678 | 0.096 | 0.301 | 0.145 |
| LAG3 | 24 | 22 | 2187 | 5556 | -0.017 | 0.186 | 0.124 |
| CTAG1B | 5 | 30 | 2053 | 12067 | 0.343 | 0.354 | 0.081 |
| CDK6 | 51 | 47 | 1069 | 1691 | -0.016 | 0.092 | 0.051 |
| CDH6 | 4 | 42 | 758 | 4588 | 0.449 | 0.360 | 0.045 |
| HAVCR2 | 4 | 7 | 2217 | 6222 | 0.102 | 0.206 | 0.044 |
| EZH2 | 49 | 50 | 2683 | 3917 | 0.004 | 0.076 | 0.018 |
| ROR1 | 4 | 14 | 2648 | 8231 | 0.234 | 0.227 | 0.013 |
| SLC39A6 | 9 | 12 | 2059 | 4144 | 0.055 | 0.140 | 0.010 |
| FGFR2 | 36 | 47 | 314 | 524 | 0.053 | 0.102 | 0.002 |

## Europe PMC live demo (real literature counts)
Targets TACSTD2, NECTIN4, CLDN18, FOLH1, KRAS, CDH6, publication years 2016–2025
(title/abstract mentions of the symbol or aliases AND cancer terms). 0 live requests,
60 cache hits. Totals: {'CDH6': 58, 'CLDN18': 445, 'FOLH1': 7103, 'KRAS': 17190, 'NECTIN4': 425, 'TACSTD2': 843}.
Annual log growth, second vs first half of the period: {'CDH6': 0.097, 'CLDN18': 0.39, 'FOLH1': 0.158, 'KRAS': 0.062, 'NECTIN4': 0.298, 'TACSTD2': 0.326}.
File: `C:\Users\SamWo\Desktop\projects\oncopatent signal\artifacts\synthetic\landscape\europepmc_demo.csv`.

## Caveats
- Synthetic world: the generator stops at priority year 2024, so all later years are empty; the
  "naive" row above shows what reading such truncated years at face value does to the ranking — the
  same effect the ~18-month publication lag produces on real data.
- Clusters can mix several (target, modality) topics; validation uses each cluster's dominant true topic.
- Growth is measured on priority years and relative to the whole field, so "emergent" means faster
  than oncology filings overall, not merely growing.
- White space compares counts, not inventive scope: a thin patent count can mean freedom to operate,
  a scientific dead end, or simply that patents use different vocabulary than papers. Not legal advice.
- Real literature counts use title/abstract matching of symbols and aliases; ambiguous short aliases are
  dropped (`landscape.europepmc.EXCLUDE_TERMS`), which under-counts some targets (e.g. MET, KIT).
