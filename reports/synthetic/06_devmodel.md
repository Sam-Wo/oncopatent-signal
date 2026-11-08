# Milestone 6 — Development-likelihood model

_Generated 2026-11-08 12:37_

Dataset **synthetic**, label window N = 5 y, features as of t* = priority + 36 months.

**Strict temporal split:** train = priority years 2000–2017 (2,243 labelled
families, 13.5% positive), test = 2018–2021 (1,589 families,
17.4% tier ≥ 1, 10.8% tier 2). Early stopping and the small depth grid use the last
2 training years as a time-ordered validation fold. 2,013 recent families (window not elapsed)
are scored as `unlabeled`.

Embedding novelty: **finetuned_pre2018** (leakage-safe fine-tuned tag (citations before 2018 <= test_from_year 2018)).

## Model comparison (test split)
PR-AUC is the primary metric (prevalence = the PR-AUC of a random ranking). `p_at_10pct` = precision in the
top-scored 10 % of test families, `lift_at_10pct` = that over prevalence. Tier-2 columns rank P(tier = 2)
(the binary models reuse their P(tier ≥ 1)). 95 % CIs are bootstrap over test families.

| model | pr_auc | pr_auc_ci95 | roc_auc | p_at_10pct | lift_at_10pct | brier | pr_auc_tier2 | roc_auc_tier2 |
|---|---|---|---|---|---|---|---|---|
| prevalence | 0.174 | 0.157–0.190 | 0.500 | 0.126 | 0.724 | 0.145 | 0.108 | 0.500 |
| track_record_only | 0.258 | 0.222–0.297 | 0.659 | 0.277 | 1.593 | 0.143 | 0.156 | 0.620 |
| logreg | 0.305 | 0.263–0.359 | 0.673 | 0.384 | 2.209 | 0.149 | 0.207 | 0.676 |
| xgb_binary_weighted | 0.326 | 0.285–0.378 | 0.705 | 0.403 | 2.317 | 0.135 | 0.210 | 0.672 |
| xgb_multiclass | 0.320 | 0.276–0.370 | 0.689 | 0.409 | 2.354 | 0.134 | 0.201 | 0.666 |
| xgb_binary_weighted (embargo: train < 2016) | 0.293 | 0.253–0.346 | 0.668 | 0.340 | 1.955 | 0.145 | 0.185 | 0.648 |

**Headline:** XGBoost (binary, tier-weighted) PR-AUC 0.326 vs 0.174 prevalence
(lift@10 % 2.32); multiclass 0.320; logistic regression 0.305.
The embargo row retrains only on families whose label window had closed by the first test family's t*
(what a model deployed at that time could actually have used).

Figures: `pr_curve_test.png`, `calibration_test.png`, `shap_beeswarm.png`,
`shap_importance.png`, `rolling_origin.png` in `artifacts/synthetic/devmodel/`.
Note the tier-weighted binary objective upweights tier-2 families, so its probabilities run slightly high;
see the calibration plot before reading scores as probabilities.

## Rolling-origin evaluation (PR-AUC, tier ≥ 1, 2-year test windows)
| test_years | n_train | n_test | test_pos_rate | logreg | prevalence | track_record_only | xgb_binary_weighted |
|---|---|---|---|---|---|---|---|
| 2010-2011 | 772 | 267 | 0.169 | 0.512 | 0.169 | 0.344 | 0.431 |
| 2012-2013 | 1039 | 313 | 0.169 | 0.241 | 0.169 | 0.287 | 0.249 |
| 2014-2015 | 1352 | 369 | 0.119 | 0.368 | 0.119 | 0.178 | 0.295 |
| 2016-2017 | 1721 | 522 | 0.134 | 0.222 | 0.134 | 0.184 | 0.249 |
| 2018-2019 | 2243 | 685 | 0.149 | 0.275 | 0.149 | 0.214 | 0.311 |

## Leakage demonstration (not shipped)
Deliberately leaky features added to the same model and the same temporal split:
`leak_n_jurisdictions_today` = `families.n_jurisdictions` (as of today) and `leak_fwd_citations_total` = all forward
citations ever received. 0.0% of families gained jurisdictions after t*;
mean forward citations are 0.59 by t* vs 4.58 in total.

| variant | pr_auc | roc_auc | pr_auc_tier2 | Δ PR-AUC vs clean |
|---|---|---|---|---|
| clean (shipped) | 0.326 | 0.705 | 0.210 | 0.000 |
| + n_jurisdictions today | 0.312 | 0.676 | 0.205 | -0.014 |
| + total forward citations | 0.363 | 0.718 | 0.219 | 0.037 |
| + both | 0.377 | 0.726 | 0.216 | 0.051 |
| swap: as-of-t* versions replaced by 'today' versions | 0.397 | 0.742 | 0.238 | 0.071 |
| embeddings fine-tuned on all citations | 0.334 | 0.702 | 0.227 | 0.008 |
| random split instead of temporal (clean features) | 0.356 | 0.738 |  | 0.030 |

Adding both leaky features inflates test PR-AUC by **+0.051** (0.326 → 0.377); total forward citations alone +0.037. Forward citations keep arriving for years after t*, and program families attract them (follow-on filings cite their seed), so the all-time count partly encodes the outcome.
Today's jurisdiction count equals the as-of-t* count for every family here (all national publications land within the horizon), so the `+ n_jurisdictions today` row adds a duplicate column: its Δ (-0.014) is the run-to-run noise floor of these comparisons (column subsampling), not leakage. On real data, national-phase entries and validations after 30–36 months make the gap real.
The `embeddings fine-tuned on all citations` row swaps the leakage-safe embedding features for ones computed with the plain `finetuned` encoder, whose contrastive training saw citations made after t* (Δ PR-AUC +0.008).
A random (non-temporal) split with the clean features gives PR-AUC 0.356 on a test set with prevalence 0.142: not comparable 1:1 (different test families), shown only to illustrate why the spec forbids it.

## Global feature importance (mean |SHAP|, log-odds, all families)
| feature | mean_abs_shap | direction |
|---|---|---|
| assignee_trial_rate | 0.133 | ↑ raises score |
| family_size_t | 0.122 | ↑ raises score |
| fwd_citations_t | 0.093 | ↑ raises score |
| emb_max_sim_prior | 0.082 | ↓ lowers score |
| assignee_prior_trial_families | 0.056 | ↑ raises score |
| target_years_since_first | 0.053 | ↓ lowers score |
| assignee_prior_families | 0.045 | ↑ raises score |
| n_jurisdictions_t | 0.043 | ↑ raises score |
| shortest_indep_claim_words | 0.037 | ↑ raises score |
| assignee_prior_signal_families | 0.030 | ↑ raises score |
| modality_adc | 0.030 | ↑ raises score |
| target_modality_prior_families | 0.029 | ↑ raises score |
| assignee_prior_families_3y | 0.027 | ↑ raises score |
| emb_mean_sim_prior | 0.024 | ↑ raises score |
| backward_inset_citations_t | 0.024 | ↑ raises score |

Per-family SHAP values for every family (train, test and unlabelled) are in `shap_w5.parquet`
(long format; the `__base__` row carries the expected value, so base + Σ SHAP = logit(score);
max additivity error 6.0e-07).

## Synthetic ground truth (evaluation only)
The synthetic world draws each family's program probability from claim type, assignee size, latent quality,
jurisdictions, topic hotness, academic status and crowding. How much of that does the score recover?

| subset | Spearman(score, latent_quality) | ROC-AUC vs program seed | ROC-AUC vs any program member |
|---|---|---|---|
| all | 0.127 | 0.730 | 0.726 |
| test | 0.171 | 0.738 | 0.716 |
| unlabeled | 0.091 | 0.703 | 0.696 |

Truth-label upper bound (same features and split, labels built from the *true* links):
trained & evaluated on truth labels PR-AUC **0.385**
(prevalence 0.176);
production model (trained on link labels) evaluated on truth labels PR-AUC 0.370.
Test-set agreement between link and truth tiers: 0.854.

## Honest caveats
- **Class imbalance:** only ~17% of test families are positive; the PR-AUC CIs are wide.
- **Label noise:** labels come from the linking engine; missed links look like tier 0 (see `04_labels.md`).
- **Synthetic data:** the world is generated by a known process whose drivers overlap with our features,
  so absolute numbers are optimistic relative to real patents. Use them to validate the pipeline and the
  leakage controls, not as a claim about real-world predictability.
- Extraction fields come from the representative publication's text; 0.0% of
  representative publications postdate t* (see `docs/leakage_audit.md`).
- Scores for train families are in-sample; only `test` scores are out-of-sample.
