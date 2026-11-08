# Milestone 7 — Citation-graph GNN

_Generated 2026-11-08 12:37_

Dataset **synthetic**. Temporal split at **T = 2019-01-01**: 7,937 training citations
(dated < T) among 2,084 families known (published) at T, out of 5,845 nodes.
Node features: `finetuned_pre2018` embeddings (leakage-safe: **True**, citation cutoff
2018-01-01) + log in-degree, log recent in-degree (last 3y) and log out-degree in
the training graph. The decoder also sees the priority gap between the two families.
Negatives (shared by all methods): 10 random + 10 same-CPC-main-group per positive,
earlier priority than the citing family, never linked to it. hits@k and MRR rank each positive against its own
20 negatives (expected value under random tie-breaking). Learned models: mean ± std
over 3 seeds.

`cosine_finetuned_LEAKY_reference` uses the `finetuned` embeddings (trained on all citations, including the test period). It is shown only to quantify leakage and is excluded from every comparison.

## Setting `existing`: both families known at T (886 test citations)

| method | auc | ap | auc_random_neg | auc_hard_neg | hits@1 | hits@5 | hits@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| cosine_finetuned_pre2018 | 0.729 | 0.182 | 0.809 | 0.648 | 0.265 | 0.585 | 0.799 | 0.425 |
| graphsage | 0.722 ± 0.002 | 0.158 ± 0.001 | 0.728 ± 0.001 | 0.716 ± 0.002 | 0.233 ± 0.003 | 0.548 ± 0.003 | 0.763 ± 0.007 | 0.389 ± 0.001 |
| cosine_finetuned_LEAKY_reference | 0.722 | 0.181 | 0.785 | 0.659 | 0.270 | 0.582 | 0.799 | 0.429 |
| mlp_no_graph | 0.720 ± 0.001 | 0.160 ± 0.001 | 0.725 ± 0.001 | 0.715 ± 0.000 | 0.229 ± 0.002 | 0.543 ± 0.001 | 0.752 ± 0.001 | 0.387 ± 0.001 |
| cosine_base | 0.703 | 0.152 | 0.775 | 0.631 | 0.237 | 0.523 | 0.752 | 0.386 |
| preferential_attachment | 0.638 | 0.104 | 0.640 | 0.636 | 0.201 | 0.495 | 0.722 | 0.352 |
| adamic_adar | 0.547 | 0.082 | 0.552 | 0.543 | 0.117 | 0.314 | 0.529 | 0.179 |
| common_neighbours | 0.547 | 0.069 | 0.551 | 0.542 | 0.111 | 0.314 | 0.529 | 0.172 |

## Setting `new_citing`: future filing cites a family known at T (8,492 test citations)
Structural heuristics have no edges for a brand-new node: CN/AA are constant and PA reduces to the cited node's degree.

| method | auc | ap | auc_random_neg | auc_hard_neg | hits@1 | hits@5 | hits@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| graphsage | 0.716 ± 0.002 | 0.145 ± 0.001 | 0.723 ± 0.002 | 0.709 ± 0.002 | 0.212 ± 0.001 | 0.551 ± 0.002 | 0.753 ± 0.003 | 0.375 ± 0.001 |
| cosine_finetuned_pre2018 | 0.715 | 0.163 | 0.805 | 0.626 | 0.244 | 0.572 | 0.791 | 0.406 |
| cosine_finetuned_LEAKY_reference | 0.714 | 0.163 | 0.782 | 0.647 | 0.264 | 0.583 | 0.786 | 0.422 |
| mlp_no_graph | 0.704 ± 0.000 | 0.140 ± 0.001 | 0.709 ± 0.001 | 0.698 ± 0.001 | 0.206 ± 0.001 | 0.537 ± 0.002 | 0.733 ± 0.001 | 0.368 ± 0.001 |
| cosine_base | 0.701 | 0.143 | 0.782 | 0.620 | 0.221 | 0.544 | 0.764 | 0.382 |
| preferential_attachment | 0.638 | 0.099 | 0.635 | 0.642 | 0.155 | 0.445 | 0.658 | 0.304 |
| common_neighbours | 0.500 | 0.048 | 0.500 | 0.500 | 0.048 | 0.238 | 0.476 | 0.091 |
| adamic_adar | 0.500 | 0.048 | 0.500 | 0.500 | 0.048 | 0.238 | 0.476 | 0.091 |

## Forecast validation (backtest)
Every forecast is made at T and scored against the citations actually received in [T, T + 3y)
by the 2,084 families known at T.
- `poisson_*`: node-level Poisson regression of new incoming citations, fitted on the graph at
  T0 = 2016-01-02 against citations received in [T0, T), then applied at T. Features: `base`
  embeddings (citation cutoff <= T0, so they do not encode the fit window) + log in-degree / recent in-degree /
  out-degree + age. `glm_counts_only` uses no embeddings and no graph.
- `link_demand_*`: summed link odds from 457 proxy citers (families published in the 2 years before T,
  each encoded as a brand-new node), rescaled to last period's citation volume.
- `embedding_knn_*`: how many proxies have the family among their top-50 cosine neighbours (6a only).

The headline GNN forecast is `poisson_graphsage`. Calibration: predicted total 3488
vs realised 3664. Citation volume grows over time and the fit assumes
stationarity, so the level runs low; the ranking is what counts.

| forecast | spearman | pearson_log1p | top10pct_capture | top10pct_mean_realised | mean_realised |
|---|---|---|---|---|---|
| poisson_glm_counts_only | 0.524 | 0.647 | 0.431 | 7.596 | 1.758 |
| poisson_graphsage | 0.503 | 0.629 | 0.439 | 7.726 | 1.758 |
| poisson_mlp_no_graph | 0.491 | 0.620 | 0.433 | 7.635 | 1.758 |
| in_degree_last_3y | 0.414 | 0.533 | 0.405 | 7.139 | 1.758 |
| link_demand_graphsage | 0.357 | 0.513 | 0.379 | 6.673 | 1.758 |
| link_demand_mlp_no_graph | 0.335 | 0.487 | 0.361 | 6.351 | 1.758 |
| in_degree_at_T | 0.314 | 0.405 | 0.303 | 5.341 | 1.758 |
| embedding_knn_finetuned_pre2018 | 0.177 | 0.242 | 0.264 | 4.654 | 1.758 |
| embedding_knn_base | 0.136 | 0.192 | 0.227 | 3.995 | 1.758 |

GraphSAGE forecast deciles (1 = lowest):

| decile | mean_pred | mean_realised |
|---|---|---|
| 1.00 | 0.29 | 0.23 |
| 2.00 | 0.46 | 0.50 |
| 3.00 | 0.58 | 0.66 |
| 4.00 | 0.71 | 0.87 |
| 5.00 | 0.85 | 1.05 |
| 6.00 | 1.05 | 1.43 |
| 7.00 | 1.36 | 1.27 |
| 8.00 | 1.82 | 1.52 |
| 9.00 | 2.61 | 2.33 |
| 10.00 | 7.00 | 7.70 |

## Does 6b add enough over 6a to justify GPU time?
6a-only = the same features without message passing (`mlp_no_graph`), or plain fine-tuned cosine.

- `existing`: GraphSAGE AUC 0.722 vs best 6a-only (`cosine_finetuned_pre2018`) 0.729: ΔAUC -0.007, ΔAP -0.024, Δhits@10 -0.036 (vs best non-GNN `cosine_finetuned_pre2018`: ΔAUC -0.007).
- `new_citing`: GraphSAGE AUC 0.716 vs best 6a-only (`cosine_finetuned_pre2018`) 0.715: ΔAUC +0.001, ΔAP -0.018, Δhits@10 -0.038 (vs best non-GNN `cosine_finetuned_pre2018`: ΔAUC +0.001).
- Forecast Spearman: `poisson_graphsage` 0.503 vs best non-GNN forecast
  `poisson_glm_counts_only` 0.524 (Δ -0.021); vs the same
  forecaster without message passing (6a-only): Δ +0.012.

- **Link prediction: 6b does not add enough over 6a.** GraphSAGE misses the 0.02 AUC margin over the best 6a-only method in at least one setting.
- **Forecast: the GraphSAGE forecast does *not* beat `poisson_glm_counts_only`** (Δ Spearman -0.021). Use the simple one for ranking families by future citations, or blend the two.
- **GPU: not needed.** A GraphSAGE fit takes 4s on CPU (5,845 nodes, 7,937 training edges). Full-batch cost is roughly linear in edges, so even a 100× larger real graph is minutes on CPU.

**Recommendation:** spend the GPU budget on 6a (full-size fine-tuning of the best encoder). Run 6b on CPU on top of those embeddings. It is cheap, and its value is in the link-prediction lift and the graph-aware node representations, not in GPU training.

## Production forecast
`gnn_forecast.parquet`: 5,845 families, method `poisson`.
GraphSAGE refitted on all data up to 2026-11-09 with `finetuned_pre2018` features,
3-seed average. `predicted_future_citations` = expected new in-subset citations over the next
3 years.

Runtime (CPU): learned models in the backtest (3 seeds × 2 models) 27s,
production 19s, whole stage 67s.
