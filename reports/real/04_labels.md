# Milestone 4 — Labels

_Generated 2026-11-17 20:51_

Dataset **real**, window **N = 5 years**, as-of 2026-11-08, links with confidence ≥ 0.5
(510,771 of 510,771 links used: {'ctgov': 465459, 'sec': 45312}).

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
280,239 labelled families, 107,116 excluded.
Tier 0 / 1 / 2 = 266,771 / 131 / 13,337
→ positive rate (tier ≥ 1) **4.8%**, tier-2 rate 4.8%.
This is a heavily imbalanced problem, so the model report leads with PR-AUC.

## Class balance per window
Longer windows label fewer (older) families. For a given family a longer window can only move it up
(0 → 1 → 2); the `common_cohort_*` columns isolate that effect by using only the 170,671 families
labelled under every window. The headline `pos_rate` also moves with cohort composition.

| window_years | n_labeled | n_excluded | tier0 | tier1 | tier2 | pos_rate | tier2_rate | last_labeled_priority_year | common_cohort_pos_rate | common_cohort_tier2_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 280239 | 107116 | 266771 | 131 | 13337 | 0.048 | 0.048 | 2021 | 0.046 | 0.045 |
| 7 | 230106 | 157249 | 218339 | 117 | 11650 | 0.051 | 0.051 | 2019 | 0.050 | 0.050 |
| 10 | 170671 | 216684 | 161432 | 103 | 9136 | 0.054 | 0.054 | 2016 | 0.054 | 0.054 |

## Class balance by priority year (N = 5)
| priority_year | families | excluded | tier0 | tier1 | tier2 | pos_rate |
|---|---|---|---|---|---|---|
| 1976 | 1 | 0 | 1 | 0 | 0 | 0.000 |
| 1977 | 1 | 0 | 1 | 0 | 0 | 0.000 |
| 1990 | 1 | 0 | 1 | 0 | 0 | 0.000 |
| 1991 | 2 | 0 | 2 | 0 | 0 | 0.000 |
| 1992 | 2 | 0 | 2 | 0 | 0 | 0.000 |
| 1993 | 4 | 0 | 3 | 0 | 1 | 0.250 |
| 1994 | 9 | 0 | 9 | 0 | 0 | 0.000 |
| 1995 | 12 | 0 | 11 | 0 | 1 | 0.083 |
| 1996 | 34 | 0 | 34 | 0 | 0 | 0.000 |
| 1997 | 72 | 0 | 69 | 0 | 3 | 0.042 |
| 1998 | 130 | 0 | 122 | 0 | 8 | 0.062 |
| 1999 | 173 | 0 | 169 | 0 | 4 | 0.023 |
| 2000 | 9232 | 0 | 9022 | 1 | 209 | 0.023 |
| 2001 | 7394 | 0 | 7162 | 0 | 232 | 0.031 |
| 2002 | 7576 | 0 | 7280 | 2 | 294 | 0.039 |
| 2003 | 7933 | 0 | 7567 | 2 | 364 | 0.046 |
| 2004 | 7923 | 0 | 7529 | 2 | 392 | 0.050 |
| 2005 | 8541 | 0 | 8050 | 5 | 486 | 0.057 |
| 2006 | 8746 | 0 | 8246 | 8 | 492 | 0.057 |
| 2007 | 8879 | 0 | 8448 | 6 | 425 | 0.049 |
| 2008 | 9377 | 0 | 8978 | 2 | 397 | 0.043 |
| 2009 | 9053 | 0 | 8603 | 5 | 445 | 0.050 |
| 2010 | 9166 | 0 | 8750 | 2 | 414 | 0.045 |
| 2011 | 9883 | 0 | 9482 | 4 | 397 | 0.041 |
| 2012 | 10163 | 0 | 9723 | 3 | 437 | 0.043 |
| 2013 | 12573 | 0 | 11964 | 4 | 605 | 0.048 |
| 2014 | 13596 | 0 | 12890 | 9 | 697 | 0.052 |
| 2015 | 16115 | 0 | 15288 | 10 | 817 | 0.051 |
| 2016 | 17027 | 0 | 16274 | 4 | 749 | 0.044 |
| 2017 | 17199 | 0 | 16285 | 8 | 906 | 0.053 |
| 2018 | 21268 | 0 | 20217 | 13 | 1038 | 0.049 |
| 2019 | 22145 | 0 | 21022 | 17 | 1106 | 0.051 |
| 2020 | 24304 | 0 | 23033 | 12 | 1259 | 0.052 |
| 2021 | 26388 | 4683 | 20534 | 12 | 1159 | 0.054 |
| 2022 | 25148 | 25148 | 0 | 0 | 0 |  |
| 2023 | 25703 | 25703 | 0 | 0 | 0 |  |
| 2024 | 26678 | 26678 | 0 | 0 | 0 |  |
| 2025 | 17718 | 17718 | 0 | 0 | 0 |  |
| 2026 | 7186 | 7186 | 0 | 0 | 0 |  |

## Caveats
- Labels are only as good as the links: missed links become false tier-0s, spurious links false positives.
- Tier 1 depends on whether the developer is a public SEC filer; private biotechs only show up via trials.
- Linkability: the strict link rule needs program evidence (a target or drug code), so families without one are almost never positive; see `06b_linkability.md`.
