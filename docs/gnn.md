# Milestone 7: citation-graph GNN (spec 6b)

`python -m oncopatent run gnn` (after `embed`) · code in `src/oncopatent/gnn/` · results note
`reports/{ds}/07_gnn.md` · metrics `artifacts/{ds}/gnn/metrics.json` · forecast `data/{ds}/processed/gnn_forecast.parquet`
· backtest forecast with realised counts `artifacts/{ds}/gnn/backtest_forecast.parquet`.

## Task setup: temporal link prediction at T = `gnn.split_year`

- **Nodes** = all families. A family is **known at T** once its earliest publication date is before T.
  Unpublished filings are invisible to anyone at T, so priority date alone is not enough.
- **Training graph** = citations dated before T. A citation is dated by the citing publication, and cited
  families are always already published, so both endpoints are known at T.
- **Test citations** (dated ≥ T) fall into two settings:
  - `existing`: both families known at T (classic transductive temporal link prediction; 886 citations).
  - `new_citing`: the citing family is a *new* filing (not known at T) and the cited family is known.
    This is the forecasting question "which existing families will future filings cite?" (8,492 citations).
    GraphSAGE handles it inductively: a new node has no edges, so its representation comes from its own
    features only.
  - Citations whose cited family is also new (both endpoints unseen at T, ~9.5k) are out of scope.
- **Negatives**: 10 random + 10 hard per positive, fixed once and **shared by every method**. Each is a family
  known at T, with earlier priority than the citing family and no citation link to it at any time. Hard ones are
  in the same CPC main group as the cited family.
- **Metrics**: ROC-AUC and AP over all positives + negatives (also AUC against random-only and hard-only
  negatives). hits@{1,5,10} and MRR rank each positive against its own 20 negatives, using the *expected* value
  under random tie-breaking, so constant scores give k/21 and not a misleading 0 or 1.

## Features and leakage

Node features = embeddings + log(1 + in-degree), log(1 + in-degree over the last 3 years) and log(1 + out-degree),
all counted on the message-passing graph. The decoder also gets two pair features: the priority-year gap
(a shift-invariant form of "priority year" that captures recency decay without extrapolating for post-T
filings) and the cosine of the raw embeddings (so the learned models start from what the 6a baseline knows).

The embedding tag defaults to `leakage_safe_tag(cfg, split_year)`, which is `finetuned_pre{Y}` with Y ≤ T
(currently `finetuned_pre2018`, trained only on citations dated before 2018). Neither GraphSAGE nor the cosine
baseline has therefore seen a test citation, and `metrics.json` records `feature_tag_leakage_safe: true`. For
reference the report also shows cosine on the leaky `finetuned` tag, excluded from every comparison. On the
synthetic CPU run it is *not* higher than the safe tag (0.715 vs 0.715 AUC on `new_citing`), because the CPU
fine-tune only saw 2.7k pairs. On a full GPU fine-tune the gap will be larger, so keep using the safe tag.

## Models

- **GraphSAGE** (PyG `SAGEConv`, mean aggregation, which is pure PyTorch, so no torch_scatter/torch_sparse needed):
  Linear → 2 residual SAGEConv layers (hidden 128) over the undirected training graph → asymmetric MLP decoder
  on `[h_u ⊙ h_v, h_u, h_v, Δyear, cos(x_u, x_v)]`.
- **MLP (no message passing)**: identical, with each SAGEConv replaced by a Linear layer. Same features, decoder
  and training. The only difference is the graph, so GraphSAGE minus MLP is what message passing adds.
- **Training mimics the test setting**: each epoch, 15% of citing nodes are isolated (all their edges removed from
  message passing, degree features zeroed, like a brand-new filing) and their out-edges plus 20% of the remaining
  edges are the supervision targets. Negatives: 1 random + 1 same-CPC per positive, drawn using training-time links
  only. 50 full-batch epochs, Adam 5e-3, 3 seeds (mean ± std reported).
- **Baselines (mandatory)**: embedding cosine (`base`, `finetuned_pre2018`), common neighbours, Adamic-Adar,
  preferential attachment `(deg_u+1)(deg_v+1)`, all on the training graph. For a brand-new citing node CN/AA are
  constant (AUC 0.5) and PA reduces to the cited family's degree (popularity).

## Forecast: `predicted_future_citations`

Headline method (`gnn.forecast_method: poisson`): a **node-level Poisson regression** of new incoming citations.
It is the same encoder (GraphSAGE / MLP twin / none = GLM on the count features + age) with a log-rate head. It is
fitted on the graph at T0 = T − 3y against the citations each known family received in [T0, T), early-stopped on a
random 20% of nodes, and then applied at T. Its features must not encode the fit window, so the embedding cutoff is
≤ T0 (`base` for the backtest, `finetuned_pre2018` for production).

Alternative (`forecast_method: link_demand`): Σ_u exp(logit(u, v)) over proxy citers u (families published in the
2 years before the cutoff, each encoded as a brand-new node). Under negative-sampling training the odds are
proportional to the link rate, so the sum estimates expected counts. Summing sigmoids instead saturates and scored
worse (Spearman 0.359 vs 0.373 in a dev run).

Production: GraphSAGE Poisson model refitted with the fit window [as_of − 3y, as_of) and applied at as_of
(3-seed average) → `paths.gnn_forecast` (`family_id, predicted_future_citations, split_year`, where
`split_year` = as-of year and the value is the expected number of new in-subset citations over the next 3 years).

## Results (synthetic, CPU; `reports/synthetic/07_gnn.md`)

**Link prediction**, AUC / AP / hits@10 (learned models: mean of 3 seeds, std ≤ 0.005):

| method | `existing` AUC | AP | hits@10 | `new_citing` AUC | AP | hits@10 | AUC vs hard neg (`new_citing`) |
|---|---|---|---|---|---|---|---|
| GraphSAGE | 0.722 | 0.158 | 0.764 | **0.715** | 0.144 | 0.752 | **0.708** |
| MLP, no message passing | 0.719 | 0.160 | 0.755 | 0.702 | 0.140 | 0.731 | 0.696 |
| cosine `finetuned_pre2018` | **0.729** | **0.182** | **0.798** | **0.715** | **0.162** | **0.786** | 0.626 |
| cosine `base` | 0.703 | 0.152 | 0.752 | 0.701 | 0.143 | 0.764 | 0.620 |
| preferential attachment | 0.638 | 0.104 | 0.722 | 0.638 | 0.099 | 0.658 | 0.642 |
| Adamic-Adar | 0.547 | 0.082 | 0.529 | 0.500 | 0.048 | 0.476 | 0.500 |
| common neighbours | 0.547 | 0.069 | 0.529 | 0.500 | 0.048 | 0.476 | 0.500 |

**Forecast validation** (forecast at 2019-01-01 vs citations actually received 2019 to 2021 by the 2,084 families
known at T):

| forecast | Spearman | Pearson (log1p) | share of realised citations in top 10% |
|---|---|---|---|
| Poisson GLM, counts only (no embeddings, no graph) | **0.524** | **0.647** | 0.431 |
| Poisson GraphSAGE (headline 6b forecast) | 0.503 | 0.629 | **0.439** |
| Poisson MLP, no message passing (6a-only) | 0.491 | 0.620 | 0.433 |
| in-degree over the last 3 years | 0.414 | 0.533 | 0.405 |
| link demand, GraphSAGE | 0.357 | 0.510 | 0.377 |
| in-degree at T | 0.314 | 0.405 | 0.303 |
| embedding kNN demand (`finetuned_pre2018`) | 0.176 | 0.240 | 0.263 |

High forecasts do receive more citations: the top GraphSAGE decile averages 7.7 realised citations vs 0.2 in the
bottom decile (overall mean 1.76), and the predicted total (3.5k) is close to the realised total (3.7k).

**Does 6b add enough over 6a to justify GPU time? No.**
- Over the best 6a-only method, GraphSAGE gains ΔAUC +0.001 (`new_citing`) and −0.007 (`existing`), and *loses*
  ~0.02 AP and ~0.035 hits@10. That is below the 0.02-AUC bar in both settings. Message passing does add something
  over the identical MLP (+0.013 AUC on `new_citing`), and the GNN separates same-CPC hard negatives much better
  than cosine (0.708 vs 0.626 AUC). But fine-tuned cosine already captures most of the signal and ranks random
  negatives better.
- For forecasting, the graph model beats its no-graph twin (+0.012 Spearman) but not a 4-feature counts GLM
  (−0.021). In this synthetic world, future citations are mostly preferential attachment + recency, which degree
  counts capture directly.
- Compute is a non-issue: one GraphSAGE fit takes ~4 s on CPU (5.8k nodes, 7.9k edges) and the whole stage
  ~70 s. Full-batch cost is roughly linear in edges, so a real oncology graph (~10⁵ to 10⁶ edges) stays at minutes
  on CPU.
- **Recommendation:** put the GPU budget into 6a (full-size fine-tuning; bert-for-patents / PatentSBERTa
  comparison). Keep 6b as a cheap CPU stage that consumes those embeddings, and revisit the verdict on real data,
  where citation behaviour is less purely popularity-driven than the synthetic generator.

Runtime: backtest learned models (3 seeds × 2) 31 s, production refit 16 s, stage 69 s.
