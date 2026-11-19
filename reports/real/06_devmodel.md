# Milestone 6 — Development-likelihood model

_Generated 2026-11-18 22:12_

Dataset **real**, label window N = 5 y, features as of t* = priority + 36 months.

**Strict temporal split:** train = priority years 1976–2017 (190,817 labelled
families, 4.6% positive), test = 2018–2021 (89,422 families,
5.2% tier ≥ 1, 5.1% tier 2). Early stopping and the small depth grid use the last
2 training years as a time-ordered validation fold. 107,116 recent families (window not elapsed)
are scored as `unlabeled`.

Embedding novelty: **finetuned_pre2018** (leakage-safe fine-tuned tag (citations before 2018 <= test_from_year 2018)).

## Model comparison (test split)
PR-AUC is the primary metric (prevalence = the PR-AUC of a random ranking). `p_at_10pct` = precision in the
top-scored 10 % of test families, `lift_at_10pct` = that over prevalence. Tier-2 columns rank P(tier = 2)
(the binary models reuse their P(tier ≥ 1)). 95 % CIs are bootstrap over test families.

| model | pr_auc | pr_auc_ci95 | roc_auc | p_at_10pct | lift_at_10pct | brier | pr_auc_tier2 | roc_auc_tier2 |
|---|---|---|---|---|---|---|---|---|
| prevalence | 0.052 | 0.050–0.053 | 0.500 | 0.049 | 0.953 | 0.049 | 0.051 | 0.500 |
| track_record_only | 0.429 | 0.413–0.444 | 0.840 | 0.363 | 7.032 | 0.039 | 0.431 | 0.844 |
| logreg | 0.629 | 0.617–0.643 | 0.957 | 0.414 | 8.014 | 0.041 | 0.632 | 0.959 |
| xgb_binary_weighted | 0.715 | 0.704–0.727 | 0.967 | 0.435 | 8.421 | 0.029 | 0.717 | 0.968 |
| xgb_multiclass | 0.718 | 0.706–0.730 | 0.967 | 0.435 | 8.427 | 0.026 | 0.720 | 0.968 |
| xgb_binary_weighted (embargo: train < 2016) | 0.686 | 0.674–0.699 | 0.965 | 0.431 | 8.354 | 0.035 | 0.689 | 0.966 |

**Headline:** XGBoost (binary, tier-weighted) PR-AUC 0.715 vs 0.052 prevalence
(lift@10 % 8.42); multiclass 0.718; logistic regression 0.629.
The embargo row retrains only on families whose label window had closed by the first test family's t*
(what a model deployed at that time could actually have used).

Figures: `pr_curve_test.png`, `calibration_test.png`, `shap_beeswarm.png`,
`shap_importance.png`, `rolling_origin.png` in `artifacts/real/devmodel/`.
Note the tier-weighted binary objective upweights tier-2 families, so its probabilities run slightly high;
see the calibration plot before reading scores as probabilities.

## Rolling-origin evaluation (PR-AUC, tier ≥ 1, 2-year test windows)
| test_years | n_train | n_test | test_pos_rate | logreg | prevalence | track_record_only | xgb_binary_weighted |
|---|---|---|---|---|---|---|---|
| 2010-2011 | 85095 | 19049 | 0.043 | 0.556 | 0.043 | 0.329 | 0.633 |
| 2012-2013 | 104144 | 22736 | 0.046 | 0.576 | 0.046 | 0.324 | 0.664 |
| 2014-2015 | 126880 | 29711 | 0.052 | 0.659 | 0.052 | 0.377 | 0.727 |
| 2016-2017 | 156591 | 34226 | 0.049 | 0.631 | 0.049 | 0.389 | 0.700 |
| 2018-2019 | 190817 | 43413 | 0.050 | 0.647 | 0.050 | 0.410 | 0.716 |

## Leakage demonstration (not shipped)
Deliberately leaky features added to the same model and the same temporal split:
`leak_n_jurisdictions_today` = `families.n_jurisdictions` (as of today) and `leak_fwd_citations_total` = all forward
citations ever received. 25.9% of families gained jurisdictions after t*;
mean forward citations are 0.37 by t* vs 3.91 in total.

| variant | pr_auc | roc_auc | pr_auc_tier2 | Δ PR-AUC vs clean |
|---|---|---|---|---|
| clean (shipped) | 0.715 | 0.967 | 0.717 | 0.000 |
| + n_jurisdictions today | 0.716 | 0.967 | 0.718 | 0.001 |
| + total forward citations | 0.713 | 0.967 | 0.716 | -0.002 |
| + both | 0.710 | 0.967 | 0.712 | -0.006 |
| swap: as-of-t* versions replaced by 'today' versions | 0.713 | 0.967 | 0.716 | -0.003 |
| embeddings fine-tuned on all citations | 0.716 | 0.967 | 0.718 | 0.000 |
| random split instead of temporal (clean features) | 0.692 | 0.966 |  | -0.024 |

Adding both leaky features changes test PR-AUC by **-0.006** (0.715 → 0.710); total forward citations alone -0.002. Forward citations keep arriving for years after t*, and program families attract them (follow-on filings cite their seed), so the all-time count partly encodes the outcome. On this data they do not raise the score, so this leakage route does not drive the headline; they stay excluded.
The `embeddings fine-tuned on all citations` row swaps the leakage-safe embedding features for ones computed with the plain `finetuned` encoder, whose contrastive training saw citations made after t* (Δ PR-AUC +0.000).
A random (non-temporal) split with the clean features gives PR-AUC 0.692 on a test set with prevalence 0.048: not comparable 1:1 (different test families), shown only to illustrate why the spec forbids it.

## Global feature importance (mean |SHAP|, log-odds, all families)
| feature | mean_abs_shap | direction |
|---|---|---|
| target_prior_families | 1.012 | ↑ raises score |
| target_prior_families_3y | 0.948 | ↑ raises score |
| assignee_trial_rate | 0.526 | ↑ raises score |
| modality_other | 0.365 | ↓ lowers score |
| emb_mean_sim_prior | 0.313 | ↑ raises score |
| claim_type_composition_of_matter | 0.245 | ↓ lowers score |
| target_years_since_first | 0.213 | ↑ raises score |
| target_modality_prior_families | 0.213 | ↓ lowers score |
| n_jurisdictions_t | 0.168 | ↑ raises score |
| n_assignees_t | 0.129 | ↑ raises score |
| backward_inset_citations_t | 0.128 | ↑ raises score |
| assignee_prior_signal_families | 0.119 | ↑ raises score |
| assignee_prior_trial_families | 0.113 | ↑ raises score |
| n_targets | 0.109 | ↑ raises score |
| modality_small_molecule | 0.097 | ↑ raises score |

Per-family SHAP values for every family (train, test and unlabelled) are in `shap_w5.parquet`
(long format; the `__base__` row carries the expected value, so base + Σ SHAP = logit(score);
max additivity error 1.6e-05).

## Honest caveats
- **Class imbalance:** only ~5% of test families are positive; read PR-AUC against that prevalence.
- **Label noise:** labels come from the linking engine; missed links look like tier 0 (see `04_labels.md`).
- **Linkability:** a family is positive only if the linking engine ties it to a trial or deal, and the strict
  link rule needs program evidence (usually a matching target). Target-crowding features such as
  `target_prior_families` may therefore partly measure how *linkable* a family is, not only how likely it is
  to be developed. `06b_linkability.md` quantifies this: within linkable families (target or drug code) the
  model keeps most of its PR-AUC at a higher base rate, so the within-linkable numbers are the honest headline.
- Extraction fields come from the representative publication's text; 16.2% of
  representative publications postdate t* (see `docs/leakage_audit.md`).
- Scores for train families are in-sample; only `test` scores are out-of-sample.
