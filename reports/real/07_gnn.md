# Milestone 7 — Citation-graph GNN

_Generated 2026-11-18 21:37_

Dataset **real**. Temporal split at **T = 2019-01-01**: 587,241 training citations
(dated < T) among 190,660 families known (published) at T, out of 387,355 nodes.
Node features: `finetuned_pre2018` embeddings (leakage-safe: **True**, citation cutoff
2018-01-01) + log in-degree, log recent in-degree (last 3y) and log out-degree in
the training graph. The decoder also sees the priority gap between the two families.
Negatives (shared by all methods): 10 random + 10 same-CPC-main-group per positive,
earlier priority than the citing family, never linked to it. hits@k and MRR rank each positive against its own
20 negatives (expected value under random tie-breaking). Learned models: mean ± std
over 3 seeds.

`cosine_finetuned_LEAKY_reference` uses the `finetuned` embeddings (trained on all citations, including the test period). It is shown only to quantify leakage and is excluded from every comparison.

## Setting `existing`: both families known at T (173,139 test citations)

| method | auc | ap | auc_random_neg | auc_hard_neg | hits@1 | hits@5 | hits@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| cosine_finetuned_LEAKY_reference | 0.907 | 0.506 | 0.956 | 0.858 | 0.588 | 0.875 | 0.966 | 0.712 |
| graphsage | 0.891 ± 0.004 | 0.330 ± 0.013 | 0.937 ± 0.004 | 0.844 ± 0.004 | 0.422 ± 0.014 | 0.840 ± 0.009 | 0.966 ± 0.002 | 0.598 ± 0.012 |
| cosine_finetuned_pre2018 | 0.884 | 0.461 | 0.942 | 0.827 | 0.524 | 0.830 | 0.949 | 0.658 |
| mlp_no_graph | 0.878 ± 0.002 | 0.308 ± 0.006 | 0.923 ± 0.002 | 0.833 ± 0.002 | 0.392 ± 0.009 | 0.814 ± 0.003 | 0.957 ± 0.001 | 0.570 ± 0.006 |
| cosine_base | 0.791 | 0.301 | 0.857 | 0.726 | 0.369 | 0.678 | 0.859 | 0.513 |
| adamic_adar | 0.739 | 0.440 | 0.741 | 0.736 | 0.484 | 0.605 | 0.729 | 0.519 |
| common_neighbours | 0.738 | 0.413 | 0.741 | 0.735 | 0.481 | 0.605 | 0.729 | 0.515 |
| preferential_attachment | 0.720 | 0.129 | 0.761 | 0.679 | 0.262 | 0.675 | 0.882 | 0.444 |

## Setting `new_citing`: future filing cites a family known at T (491,865 test citations)
Structural heuristics have no edges for a brand-new node: CN/AA are constant and PA reduces to the cited node's degree.

| method | auc | ap | auc_random_neg | auc_hard_neg | hits@1 | hits@5 | hits@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| cosine_finetuned_LEAKY_reference | 0.919 | 0.544 | 0.962 | 0.876 | 0.632 | 0.897 | 0.973 | 0.746 |
| cosine_finetuned_pre2018 | 0.885 | 0.467 | 0.941 | 0.829 | 0.531 | 0.829 | 0.947 | 0.662 |
| graphsage | 0.879 ± 0.004 | 0.347 ± 0.008 | 0.929 ± 0.004 | 0.829 ± 0.004 | 0.414 ± 0.010 | 0.815 ± 0.007 | 0.955 ± 0.002 | 0.584 ± 0.008 |
| mlp_no_graph | 0.875 ± 0.002 | 0.341 ± 0.005 | 0.924 ± 0.002 | 0.827 ± 0.002 | 0.406 ± 0.006 | 0.806 ± 0.004 | 0.952 ± 0.001 | 0.576 ± 0.005 |
| cosine_base | 0.815 | 0.342 | 0.878 | 0.753 | 0.419 | 0.713 | 0.876 | 0.556 |
| preferential_attachment | 0.759 | 0.206 | 0.806 | 0.711 | 0.251 | 0.609 | 0.825 | 0.417 |
| adamic_adar | 0.500 | 0.048 | 0.500 | 0.500 | 0.048 | 0.238 | 0.476 | 0.091 |
| common_neighbours | 0.500 | 0.048 | 0.500 | 0.500 | 0.048 | 0.238 | 0.476 | 0.091 |

## Forecast validation (backtest)
Every forecast is made at T and scored against the citations actually received in [T, T + 3y)
by the 190,660 families known at T.
- `poisson_*`: node-level Poisson regression of new incoming citations, fitted on the graph at
  T0 = 2016-01-02 against citations received in [T0, T), then applied at T. Features: `base`
  embeddings (citation cutoff <= T0, so they do not encode the fit window) + log in-degree / recent in-degree /
  out-degree + age. `glm_counts_only` uses no embeddings and no graph.
- `link_demand_*`: summed link odds from 3,000 proxy citers (families published in the 2 years before T,
  each encoded as a brand-new node), rescaled to last period's citation volume.
- `embedding_knn_*`: how many proxies have the family among their top-50 cosine neighbours (6a only).

The headline GNN forecast is `poisson_graphsage`. Calibration: predicted total 432017
vs realised 308794 (ratio 1.40). The fit window differs from the test window, so
the level is not calibrated (it runs high, mostly in the top decile: 16.5 predicted vs 9.9 realised); the ranking is what counts.

| forecast | spearman | pearson_log1p | top10pct_capture | top10pct_mean_realised | mean_realised |
|---|---|---|---|---|---|
| poisson_graphsage | 0.617 | 0.754 | 0.612 | 9.912 | 1.620 |
| poisson_mlp_no_graph | 0.611 | 0.745 | 0.606 | 9.810 | 1.620 |
| poisson_glm_counts_only | 0.542 | 0.688 | 0.572 | 9.270 | 1.620 |
| in_degree_last_3y | 0.490 | 0.631 | 0.544 | 8.806 | 1.620 |
| in_degree_at_T | 0.418 | 0.539 | 0.480 | 7.767 | 1.620 |
| link_demand_mlp_no_graph | 0.385 | 0.483 | 0.479 | 7.757 | 1.620 |
| link_demand_graphsage | 0.366 | 0.442 | 0.438 | 7.093 | 1.620 |
| embedding_knn_finetuned_pre2018 | 0.111 | 0.135 | 0.219 | 3.551 | 1.620 |
| embedding_knn_base | 0.097 | 0.116 | 0.194 | 3.142 | 1.620 |

GraphSAGE forecast deciles (1 = lowest):

| decile | mean_pred | mean_realised |
|---|---|---|
| 1.00 | 0.05 | 0.05 |
| 2.00 | 0.11 | 0.12 |
| 3.00 | 0.19 | 0.19 |
| 4.00 | 0.28 | 0.29 |
| 5.00 | 0.41 | 0.41 |
| 6.00 | 0.58 | 0.60 |
| 7.00 | 0.82 | 0.86 |
| 8.00 | 1.27 | 1.36 |
| 9.00 | 2.41 | 2.42 |
| 10.00 | 16.55 | 9.91 |

## Does 6b add enough over 6a to justify GPU time?
6a-only = the same features without message passing (`mlp_no_graph`), or plain fine-tuned cosine.

- `existing`: GraphSAGE AUC 0.891 vs best 6a-only (`cosine_finetuned_pre2018`) 0.884: ΔAUC +0.006, ΔAP -0.131, Δhits@10 +0.017 (vs best non-GNN `cosine_finetuned_pre2018`: ΔAUC +0.006).
- `new_citing`: GraphSAGE AUC 0.879 vs best 6a-only (`cosine_finetuned_pre2018`) 0.885: ΔAUC -0.006, ΔAP -0.120, Δhits@10 +0.008 (vs best non-GNN `cosine_finetuned_pre2018`: ΔAUC -0.006).
- Forecast Spearman: `poisson_graphsage` 0.617 vs best non-GNN forecast
  `poisson_mlp_no_graph` 0.611 (Δ +0.005); vs the same
  forecaster without message passing (6a-only): Δ +0.005.

- **Link prediction: 6b does not add enough over 6a.** GraphSAGE misses the 0.02 AUC margin over the best 6a-only method in at least one setting.
- **Forecast: no meaningful gain.** The GraphSAGE forecast is ahead of `poisson_mlp_no_graph` by only Δ Spearman +0.005 (< 0.02); treat the two as equivalent.
- **GPU: not needed for training.** A GraphSAGE link-model fit takes 257s on CPU (387,355 nodes, 587,241 training edges); the whole stage took 3.9 h, mostly forecast fitting and scoring.

**Recommendation:** 6b does not earn its place on this data. The citation graph adds nothing measurable over the fine-tuned embeddings: use their cosine for link prediction and the same forecaster without message passing for ranking. Keep 6b as a documented negative result; any further GPU budget is better spent on 6a (the encoder).

## Production forecast
`gnn_forecast.parquet`: 387,355 families, method `poisson`.
GraphSAGE refitted on all data up to 2026-11-09 with `finetuned_pre2018` features,
3-seed average. `predicted_future_citations` = expected new in-subset citations over the next
3 years.

Runtime (CPU): learned models in the backtest (3 seeds × 2 models) 1592s,
production 4423s, whole stage 13985s.
