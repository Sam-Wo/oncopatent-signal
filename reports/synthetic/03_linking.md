# Milestone 3 - Linking engine

_Generated 2026-11-08 12:16_

Dataset **synthetic**. 393,817 scored candidate pairs (blocked, not a cross join),
**2,811 links** at confidence >= 0.5; 3,948 true links in the synthetic world.
Candidate generation recall: **96.9%** of true links are among the candidates.

Chosen scoring model: **learned** (`assignee=+5.56, target=+5.31, modality=+2.80, drug_code=+8.24, time=+3.14, bias=-16.19`).
Learned weights are adopted only if they beat the hand-set config weights on held-out companies by >= 0.05
pair F1 at the operating threshold without losing AP or family-level F1: clearly better = **True**.

## Headline (chosen model, all synthetic families)

| level | precision | recall | F1 |
|---|---|---|---|
| pair (family, record) | 0.637 | 0.453 | 0.530 |
| family: >= 1 correct trial link | 0.658 | 0.572 | 0.612 |
| family: >= 1 correct link (any source) | 0.645 | 0.619 | 0.631 |

(For a learned model these full-data numbers are in-sample; the held-out table below is the honest estimate.)

## Hand-set vs learned weights (held out)

Weights fitted by logistic regression on train families only; evaluated on families of held-out companies
(company split, grouped by the primary assignee's core name) and, as a robustness check, on a temporal split.
`cap3` = additionally keep only the top-3 families per record (code matches always kept).

| split | model | AP | P@thr | R@thr | F1@thr | best F1 | best thr | fam P | fam R | fam F1 | F1 cap3 | fam F1 cap3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| company | hand_set | 0.483 | 0.027 | 0.951 | 0.052 | 0.451 | 0.900 | 0.115 | 0.959 | 0.205 | 0.203 | 0.262 |
| company | learned_weights | 0.480 | 1.000 | 0.164 | 0.281 | 0.462 | 0.250 | 1.000 | 0.193 | 0.324 | 0.281 | 0.324 |
| company | learned_weights+lag_prior | 0.567 | 0.697 | 0.380 | 0.492 | 0.572 | 0.200 | 0.731 | 0.476 | 0.577 | 0.492 | 0.575 |
| priority year >= 2013 | hand_set | 0.456 | 0.026 | 0.934 | 0.050 | 0.409 | 0.900 | 0.117 | 0.953 | 0.208 | 0.302 | 0.345 |
| priority year >= 2013 | learned_weights | 0.443 | 0.500 | 0.322 | 0.391 | 0.417 | 0.300 | 0.513 | 0.397 | 0.447 | 0.396 | 0.448 |
| priority year >= 2013 | learned_weights+lag_prior | 0.487 | 0.548 | 0.490 | 0.517 | 0.526 | 0.450 | 0.600 | 0.582 | 0.591 | 0.519 | 0.589 |

Weights (company split):

| model | assignee | target | modality | drug_code | time | bias |
|---|---|---|---|---|---|---|
| hand_set | 2.500 | 2.000 | 1.200 | 3.500 | 1.000 | -4.000 |
| learned_weights | 5.326 | 5.267 | 2.642 | 6.421 | 1.848 | -15.402 |
| learned_weights+lag_prior | 5.276 | 5.357 | 2.823 | 7.449 | 3.285 | -15.956 |

![PR curve](../../artifacts/synthetic/link/pr_curve.png)

## PR over thresholds (chosen model, all families)

| threshold | pair_precision | pair_recall | pair_f1 | family_precision | family_recall | family_f1 |
|---|---|---|---|---|---|---|
| 0.100 | 0.366 | 0.710 | 0.483 | 0.413 | 0.846 | 0.555 |
| 0.200 | 0.546 | 0.579 | 0.562 | 0.589 | 0.662 | 0.624 |
| 0.300 | 0.613 | 0.493 | 0.546 | 0.643 | 0.594 | 0.618 |
| 0.400 | 0.631 | 0.465 | 0.535 | 0.654 | 0.581 | 0.615 |
| 0.500 | 0.637 | 0.453 | 0.530 | 0.658 | 0.572 | 0.612 |
| 0.600 | 0.751 | 0.269 | 0.396 | 0.756 | 0.327 | 0.457 |
| 0.700 | 1.000 | 0.161 | 0.278 | 1.000 | 0.193 | 0.324 |
| 0.800 | 1.000 | 0.158 | 0.273 | 1.000 | 0.190 | 0.319 |
| 0.900 | 1.000 | 0.155 | 0.269 | 1.000 | 0.185 | 0.313 |

## Recall by true relationship (the licensing problem)

| relationship | truth_links | candidate_recall | recall | family_trial_recall |
|---|---|---|---|---|
| acquired | 86 | 0.919 | 0.128 | 0.214 |
| licensee | 328 | 0.872 | 0.287 | 0.370 |
| self | 3154 | 0.998 | 0.495 | 0.617 |
| subsidiary | 380 | 0.818 | 0.324 | 0.403 |

## Precision by predicted relation path

| relation | n_links | precision |
|---|---|---|
| self | 2581 | 0.644 |
| licensee | 93 | 0.645 |
| acquired | 55 | 0.164 |
| subsidiary | 46 | 0.500 |
| none | 36 | 1.000 |

## By source

| source | precision | recall | f1 | tp | n_pred | n_true |
|---|---|---|---|---|---|---|
| ctgov | 0.645 | 0.516 | 0.573 | 568 | 881 | 1100 |
| sec | 0.633 | 0.429 | 0.511 | 1222 | 1930 | 2848 |

## By modality (true modality of the family)

| modality | precision | recall | f1 | tp | n_pred | n_true |
|---|---|---|---|---|---|---|
| adc | 0.577 | 0.465 | 0.515 | 511 | 885 | 1099 |
| bispecific | 0.626 | 0.408 | 0.494 | 122 | 195 | 299 |
| car_t | 0.476 | 0.343 | 0.399 | 127 | 267 | 370 |
| cell_therapy | 0.733 | 0.393 | 0.512 | 11 | 15 | 28 |
| mab | 0.757 | 0.431 | 0.549 | 283 | 374 | 657 |
| radioligand | 0.644 | 0.394 | 0.489 | 67 | 104 | 170 |
| rna | 0.833 | 0.870 | 0.851 | 20 | 24 | 23 |
| small_molecule | 0.676 | 0.496 | 0.573 | 621 | 918 | 1251 |
| vaccine | 0.966 | 0.549 | 0.700 | 28 | 29 | 51 |

## Candidate blocking

| via | candidates | true | predicted |
|---|---|---|---|
| sponsor | 256356 | 1095 | 0 |
| target_modality | 128295 | 172 | 0 |
| sponsor+target_modality | 8519 | 1910 | 2170 |
| code+sponsor+target_modality | 391 | 391 | 391 |
| code+sponsor | 215 | 215 | 214 |
| code+target_modality | 32 | 32 | 32 |
| code | 9 | 9 | 4 |

## Ablation (company split): drop one component

`learned_*` = logistic regression refitted without the component; `hand_*` = hand-set weights with it zeroed.

| dropped | learned_AP | learned_best_F1 | learned_F1@thr | learned_family_F1@thr | hand_AP | hand_F1@thr |
|---|---|---|---|---|---|---|
| (none) | 0.567 | 0.572 | 0.492 | 0.577 | 0.483 | 0.052 |
| assignee | 0.234 | 0.291 | 0.291 | 0.334 | 0.209 | 0.085 |
| target | 0.289 | 0.291 | 0.290 | 0.334 | 0.258 | 0.090 |
| modality | 0.506 | 0.545 | 0.416 | 0.465 | 0.428 | 0.136 |
| drug_code | 0.396 | 0.482 | 0.321 | 0.396 | 0.285 | 0.051 |
| time | 0.375 | 0.418 | 0.285 | 0.329 | 0.377 | 0.158 |

## Error analysis

False-positive categories:

| category | n | share |
|---|---|---|
| real program, wrong family (sibling patent) | 879 | 0.861 |
| decoy program of an in-set company (in-licensed, no patent) | 132 | 0.129 |
| decoy program (record names no code) | 10 | 0.010 |

Highest-confidence false positives per category:

| family_id | source | record_id | sponsor | relation | via | assignee_score | target_score | modality_score | drug_code_score | time_score | confidence | category | assignee |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S00002520 | sec | 9976268737-25-001926 | ONDESTA SA | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | real program, wrong family (sibling patent) | ONDESTA SA |
| S00001462 | sec | 9926307017-25-001575 | QUOONIX PHARMACEUTICALS, INC. | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | real program, wrong family (sibling patent) | QUOONIX PHARMACEUTICALS |
| S00001194 | sec | 9922262923-25-001942 | ASTARA THERAPEUTICS LTD | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | real program, wrong family (sibling patent) | ASTARA THERAPEUTICS LTD |
| S00000412 | ctgov | NCT90002378 | Briolis Biopharma | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program of an in-set company (in-licensed, no patent) | BRIOLIS BIOPHARMA INC |
| S00000412 | sec | 9943278341-26-004012 | BRIOLIS BIOPHARMA, INC. | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program of an in-set company (in-licensed, no patent) | BRIOLIS BIOPHARMA INC |
| S00002132 | ctgov | NCT90002250 | Rynenta Biologics | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program of an in-set company (in-licensed, no patent) | RYNENTA BIOLOGICS LTD |
| S00005387 | sec | 9929431671-12-004160 | QUOONIX PHARMACEUTICALS, INC. | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program (record names no code) | QUOONIX PHARMACEUTICALS INC |
| S00004181 | sec | 9982614412-21-003952 | TALENA SA | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program (record names no code) | TALENA SA |
| S00000877 | sec | 9939196328-24-004192 | NOVOLIS INC | self | sponsor+target_modality | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.649 | decoy program (record names no code) | NOVOLIS |

False-negative categories:

| category | relationship | n |
|---|---|---|
| retrieved but below threshold | self | 1586 |
| retrieved but below threshold | licensee | 192 |
| retrieved but below threshold | subsidiary | 188 |
| not retrieved (no affiliation / code / target+modality block) | subsidiary | 69 |
| retrieved but below threshold | acquired | 68 |
| not retrieved (no affiliation / code / target+modality block) | licensee | 42 |
| not retrieved (no affiliation / code / target+modality block) | acquired | 7 |
| not retrieved (no affiliation / code / target+modality block) | self | 6 |

Example false negatives:

| family_id | source | record_id | relationship | category | sponsor | relation | assignee_score | target_score | modality_score | time_score | confidence | assignee |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S00005592 | ctgov | NCT90000363 | self | retrieved but below threshold | Oriorra plc | self | 1.000 | 0.000 | 0.500 | 0.313 | 0.499 | ORIORRA PLC |
| S00003643 | sec | 9959629970-15-000506 | subsidiary | retrieved but below threshold | ZALARA PLC | self | 0.970 | 1.000 | 1.000 | 0.823 | 0.473 | ZALARA RESEARCH LTD |
| S00003643 | sec | 9992673674-17-000508 | subsidiary | retrieved but below threshold | ZALARA PLC | self | 0.970 | 1.000 | 1.000 | 0.823 | 0.473 | ZALARA RESEARCH LTD |
| S00003643 | sec | 9915895028-16-000507 | subsidiary | retrieved but below threshold | ZALARA PLC | self | 0.970 | 1.000 | 1.000 | 0.823 | 0.473 | ZALARA RESEARCH LTD |
| S00000093 | ctgov | NCT90000564 | licensee | not retrieved (no affiliation / code / target+modality block) | nan | nan | nan | nan | nan | nan | nan | NERENTA IMMUNOTHERAPEUTICS INC |
| S00000093 | sec | 9974139014-24-001578 | licensee | not retrieved (no affiliation / code / target+modality block) | nan | nan | nan | nan | nan | nan | nan | NERENTA IMMUNOTHERAPEUTICS INC |
| S00000180 | sec | 9971966918-25-001934 | subsidiary | not retrieved (no affiliation / code / target+modality block) | nan | nan | nan | nan | nan | nan | nan | ERAUMEN BIOLOGICS LTD |
| S00000547 | ctgov | NCT90000310 | acquired | not retrieved (no affiliation / code / target+modality block) | nan | nan | nan | nan | nan | nan | nan | XANENTA BIO INC |

## Metrics

```json
{
  "threshold": 0.5,
  "n_candidates": 393817,
  "n_links": 2811,
  "chosen_model": "learned",
  "chosen_weights": {
    "assignee": 5.5561,
    "target": 5.3062,
    "modality": 2.7961,
    "drug_code": 8.245,
    "time": 3.1413,
    "bias": -16.1871
  },
  "learned_clearly_better": true,
  "full_data": {
    "pair": {
      "precision": 0.6368,
      "recall": 0.4534,
      "f1": 0.5297,
      "tp": 1790,
      "n_pred": 2811,
      "n_true": 3948
    },
    "family_trial": {
      "precision": 0.658,
      "recall": 0.5716,
      "f1": 0.6118,
      "tp": 379,
      "n_pred": 576,
      "n_true": 663
    },
    "candidate_recall": 0.9686,
    "average_precision": 0.5509
  }
}
```
