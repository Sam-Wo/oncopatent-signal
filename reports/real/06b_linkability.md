# Milestone 6b — Linkability check (development model)

_Generated 2026-11-19 17:14_

Dataset **real**, test split of `06_devmodel.md`, positive = tier ≥ 1.

A family can only be labelled positive if the linking engine ties it to a trial or deal, and the strict link
rule needs program evidence: an extracted target that matches, or a drug code. This note checks how much of the
model's performance is just "this family is linkable".

## Positive rate by linkability

| group | families | positives | positive_rate | share_of_positives |
|---|---|---|---|---|
| drug code only | 592 | 106 | 0.179 | 0.023 |
| neither | 61576 | 58 | 0.001 | 0.013 |
| target + drug code | 851 | 307 | 0.361 | 0.067 |
| target only | 26403 | 4145 | 0.157 | 0.898 |

The *linkable* flag alone (target or drug code, as a 0/1 score) reaches ROC-AUC 0.856 and PR-AUC
0.162: much of the headline ROC comes from easy negatives without a target.

## Model performance within linkable families

| subset | families | prevalence | model_pr_auc | pr_auc_ci95 | lift | model_roc_auc | target_prior_families_alone_pr_auc |
|---|---|---|---|---|---|---|---|
| all test families | 89422 | 0.052 | 0.715 | 0.704–0.727 | 13.858 | 0.967 | 0.260 |
| linkable (target or drug code) | 27846 | 0.164 | 0.722 | 0.711–0.737 | 4.412 | 0.895 | 0.265 |
| has a target | 27254 | 0.163 | 0.734 | 0.724–0.744 | 4.494 | 0.909 | 0.268 |

**Reading:** on all test families the model has PR-AUC 0.715 at 5.2% prevalence
(13.9× lift, ROC 0.967). Within linkable families it keeps PR-AUC 0.722 at
16.4% prevalence (4.4× lift, ROC 0.895), far above target crowding
alone (0.265). The within-linkable numbers are the honest headline; a large
part of the all-family ROC reflects linkability.

**Remaining confound:** the link rule also needs a party match (the assignee must be the trial sponsor or a
known affiliate), so assignee track-record features (e.g. `assignee_trial_rate`) mix real development
capacity with linkability. This check does not separate the two.
