# Milestones 4 and 6: tiered labels and the development-likelihood model

## Run

```bash
python -m oncopatent run labels                              # labels_w5 (+ class balance for 5/7/10)
python -m oncopatent run labels --set labels.window_years=7  # reruns cleanly at 7 or 10
python -m oncopatent run devmodel                            # features, models, SHAP, scores, report
python -m oncopatent run labels,devmodel --set labels.window_years=10
pytest tests/test_labels.py tests/test_devmodel.py
```

Inputs (contract paths only): `families`, `publications`, `family_citations`, `extractions`, `links`,
optional embeddings. Outputs: `labels_w{N}`, `features_w{N}`, `dev_scores_w{N}`, `shap_w{N}`
(`data/{ds}/processed/`), `artifacts/{ds}/devmodel/{metrics.json, feature_importance.json, *.png}`,
`reports/{ds}/04_labels.md`, `reports/{ds}/06_devmodel.md`.

## Labels (`oncopatent.labels.stage`)

`build_labels(families, links, as_of, N, min_conf)` is a pure function:

| tier | rule |
|---|---|
| 2 | linked **interventional** trial with start date in `[priority, priority + N years]` (both ends inclusive) |
| 1 | linked SEC filing / press mention in the window, no interventional trial in the window |
| 0 | none of the above, and `priority + N <= as_of` |
| excluded | `priority + N > as_of` (tier null), even if a trial has already happened, so that recent years do not get positive-only labels |

- Only links with `confidence >= labels.min_link_confidence` count. Links dated before the priority
  date or after `as_of` are ignored.
- Observational studies alone are not development evidence (tier 0 unless an SEC signal exists).
- `first_trial_date`, `first_sec_date`, `n_linked_*` and `max_link_confidence` all refer to in-window links.
- `labels.compare_windows` (default 5/7/10) adds a per-window class-balance table, including a
  *common cohort* (families labelled under every window) that separates the window effect from
  cohort composition.
- **Synthetic only:** the same builder runs on the true links (`labels/truth.py`, evaluation only).
  This gives a link-vs-truth confusion matrix (label noise from linking) and
  `artifacts/{ds}/labels/truth_labels_w{N}.parquet` for the dev model's upper-bound evaluation.

## Features (`oncopatent.devmodel.features`)

Everything is computed as of `t* = priority + devmodel.feature_horizon_months`. See
[`leakage_audit.md`](leakage_audit.md) for the full table of sources and as-of rules. Groups:

- **Claim breadth:** number of claims and independent claims, words in the first and shortest independent claim.
- **What it is:** modality and claim type (one-hot), number of targets.
- **Target novelty and crowding:** visible earlier families with the same target (all time and last
  3 years), same target + modality, years since the target was first seen.
- **Assignee:** portfolio size (visible prior families) and track record (prior families with a
  linked trial / any signal dated `<= t*`, trial rate), academic and co-assignee flags.
- **Family as of t*:** publications, jurisdictions, EP/WO filed, backward citations.
- **Citations:** forward citations received by t*, in-set backward citations.
- **Embedding novelty:** max / mean / top-10 cosine to visible earlier families. The encoder is
  `finetuned_pre{Y}` (Y <= `test_from_year`) when the embed stage produced one, else `base`. The plain
  `finetuned` encoder is never used (`devmodel.embedding_tag: auto`). If no embeddings exist, the
  features are skipped with a log line.

**Memory at corpus scale.** The stage never loads the claims text: `read_publications_light` reads the
publication metadata plus a `has_claims` flag (claims read one Parquet row group at a time), the
earliest claims-bearing publication by t* is chosen per family, and `streamed_claim_stats` computes
claim statistics for just those publications, again one row group at a time. On the real corpus
(1.95M publications, 3.2 GB of claims) this pass peaks at 1.9 GB and takes under 3 minutes. The
embedding-novelty pass sorts families by priority and compares each chunk only with the strictly
earlier prefix (peak ~ chunk x n float32). Tests check both against the in-memory / brute-force versions.

## Model (`oncopatent.devmodel.train`, `.stage`)

- **Split:** train = priority year < `test_from_year`, test = labelled years >= it. Early stopping and a
  small grid (`devmodel.tune_grid`) are tuned on the last `val_years` of train, ordered by time. The final
  model is refit on all of train with the chosen number of trees.
- **Variants:** `xgb_binary_weighted` (y = tier >= 1, weights `devmodel.tier_weights`) and
  `xgb_multiclass` (softprob; P(tier >= 1) = p1 + p2, P(tier = 2) = p2).
- **Baselines:** prevalence, assignee track record only (logistic on the track-record features), and
  logistic regression on all features (median imputation + missing indicators + scaling).
- **Metrics:** PR-AUC (primary, with a bootstrap 95 % CI), ROC-AUC, precision@50/100/top 10 %, lift@10 %,
  and Brier score, each for tier >= 1 and tier = 2. Also a calibration plot, PR curves, a
  deployment-realistic *embargo* variant, and rolling-origin backtests (`devmodel.rolling_origins`,
  `rolling_test_years`).
- **Leakage demo:** the same model with today's `n_jurisdictions` and all-time forward citations added
  (and, if present, embeddings from the all-citation fine-tune), plus a random split for contrast.
  Reported only; never shipped.
- **SHAP:** `shap.TreeExplainer` on the binary model, in log-odds space, for **all** families including
  `unlabeled`. The long format follows the contract, plus one `__base__` row per family holding the
  expected value, so `base + Σ shap = logit(score)` (checked: max error ~1e-6). Global importance
  = mean |SHAP|, with a beeswarm PNG.
- **Scores:** `dev_scores_w{N}`: `score` = P(tier >= 1) from the binary model and
  `score_multiclass_tier2` = P(tier = 2) from the multiclass model. Both models are trained on the
  train split only, so `test` scores are out-of-sample and `train` scores are in-sample. A production
  refit on all labelled years is a one-line change (set `test_from_year` past the last labelled year)
  but gives up the honest test set.
- **Synthetic only:** Spearman correlation of the score with `latent_quality`, ROC-AUC against program
  seeds and members, and a truth-label upper bound (train and evaluate on labels from the true links).

## Results (synthetic, N = 5, real extract/link/embed outputs)

See `reports/synthetic/06_devmodel.md` for the current numbers. At the time of writing: test PR-AUC
≈ 0.30 for XGBoost and logistic regression against 0.16 prevalence and 0.26 for the track-record baseline.
Training on truth labels lifts PR-AUC to ≈ 0.40, so label noise from linking costs about 0.07.
XGBoost does not clearly beat logistic regression here: with ~250 test positives the 95 % CIs are
about ±0.05.

## Config (`config.yaml`)

```yaml
labels:   {window_years, min_link_confidence, compare_windows}
devmodel: {feature_horizon_months, test_from_year, objective_variants, tier_weights, xgb,
           tune_grid, val_years, rolling_origins, rolling_test_years, embedding_tag}
```
