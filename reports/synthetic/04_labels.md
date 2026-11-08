# Milestone 4 — Labels

_Generated 2026-11-08 12:16_

Dataset **synthetic**, window **N = 5 years**, as-of 2026-11-08, links with confidence ≥ 0.5
(2,811 of 2,811 links used: {'sec': 1930, 'ctgov': 881}).

| tier | rule |
|---|---|
| 2 | linked interventional trial with start date in [priority, priority + N y] |
| 1 | linked SEC filing / press mention in the window, no trial in the window |
| 0 | no linked signal in the window and priority + N ≤ as-of |
| excluded | window not yet elapsed (tier null) |

Observational-only trials do not count as development evidence (tier 0 unless an SEC signal exists).
Excluded families still get a development score from the model (split `unlabeled`), they are just not
used for training or evaluation.

## Overall (N = 5)
3,832 labelled families, 2,013 excluded.
Tier 0 / 1 / 2 = 3,254 / 219 / 359
→ positive rate (tier ≥ 1) **15.1%**, tier-2 rate 9.4%.
This is a heavily imbalanced problem, so the model report leads with PR-AUC.

## Class balance per window
Longer windows label fewer (older) families. For a given family a longer window can only move it up
(0 → 1 → 2); the `common_cohort_*` columns isolate that effect by using only the 1,926 families
labelled under every window. The headline `pos_rate` also moves with cohort composition.

| window_years | n_labeled | n_excluded | tier0 | tier1 | tier2 | pos_rate | tier2_rate | last_labeled_priority_year | common_cohort_pos_rate | common_cohort_tier2_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 3832 | 2013 | 3254 | 219 | 359 | 0.151 | 0.094 | 2021 | 0.136 | 0.086 |
| 7 | 2875 | 2970 | 2472 | 126 | 277 | 0.140 | 0.096 | 2019 | 0.137 | 0.094 |
| 10 | 1926 | 3919 | 1662 | 77 | 187 | 0.137 | 0.097 | 2016 | 0.137 | 0.097 |

## Class balance by priority year (N = 5)
| priority_year | families | excluded | tier0 | tier1 | tier2 | pos_rate |
|---|---|---|---|---|---|---|
| 2000 | 52 | 0 | 47 | 2 | 3 | 0.096 |
| 2001 | 78 | 0 | 71 | 1 | 6 | 0.090 |
| 2002 | 46 | 0 | 41 | 1 | 4 | 0.109 |
| 2003 | 58 | 0 | 48 | 5 | 5 | 0.172 |
| 2004 | 66 | 0 | 63 | 2 | 1 | 0.045 |
| 2005 | 86 | 0 | 76 | 5 | 5 | 0.116 |
| 2006 | 102 | 0 | 90 | 8 | 4 | 0.118 |
| 2007 | 77 | 0 | 67 | 4 | 6 | 0.130 |
| 2008 | 108 | 0 | 98 | 5 | 5 | 0.093 |
| 2009 | 99 | 0 | 81 | 6 | 12 | 0.182 |
| 2010 | 128 | 0 | 106 | 13 | 9 | 0.172 |
| 2011 | 139 | 0 | 116 | 8 | 15 | 0.165 |
| 2012 | 140 | 0 | 122 | 6 | 12 | 0.129 |
| 2013 | 173 | 0 | 138 | 10 | 25 | 0.202 |
| 2014 | 187 | 0 | 165 | 7 | 15 | 0.118 |
| 2015 | 182 | 0 | 160 | 8 | 14 | 0.121 |
| 2016 | 236 | 0 | 202 | 6 | 28 | 0.144 |
| 2017 | 286 | 0 | 250 | 18 | 18 | 0.126 |
| 2018 | 325 | 0 | 282 | 13 | 30 | 0.132 |
| 2019 | 360 | 0 | 301 | 22 | 37 | 0.164 |
| 2020 | 461 | 0 | 376 | 29 | 56 | 0.184 |
| 2021 | 522 | 79 | 354 | 40 | 49 | 0.201 |
| 2022 | 608 | 608 | 0 | 0 | 0 |  |
| 2023 | 622 | 622 | 0 | 0 | 0 |  |
| 2024 | 704 | 704 | 0 | 0 | 0 |  |

## Label noise from linking (synthetic ground truth)
The same rules applied to the *true* family→record links give the noise-free labels. Rows are the
production (link-derived) tiers, columns the truth-derived tiers, labelled families only.

|  | truth tier 0 | truth tier 1 | truth tier 2 |
|---|---|---|---|
| link tier 0 | 3027 | 83 | 144 |
| link tier 1 | 64 | 98 | 57 |
| link tier 2 | 96 | 14 | 249 |

Agreement 0.880, Cohen's κ 0.573.
Positive (tier ≥ 1) precision 0.723 / recall 0.648;
tier-2 precision 0.694 / recall 0.553.
Positive rate: link labels 15.1% vs truth 16.8%
(truth tiers 0/1/2 = 3187/195/450).


## Caveats
- Labels are only as good as the links: missed links become false tier-0s, spurious links false positives.
- Tier 1 depends on whether the developer is a public SEC filer; private biotechs only show up via trials.
- Synthetic data validates the pipeline mechanics; absolute rates on real data will differ.
