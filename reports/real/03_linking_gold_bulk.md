# Milestone 3 - Linking: real gold-set evaluation (bulk retrieval)

_Generated 2026-11-17 20:00_

Real gold set: 77 labelled pairs (38 positive) on 16 patents.
Candidates retrieved live from ClinicalTrials.gov / EDGAR full-text search ({'mode': 'bulk', 'n_trials': 123343, 'n_sec': 1465, 'sec_code_queries': 1, 'sec_cik_queries': 276}); every response
is cached under `data/real/cache/`, so `python -m oncopatent.link.gold --offline` reproduces this note without network.
Threshold 0.5. Best variant: **hand_set | CT.gov sponsor = current owner**.

* **end-to-end**: pair predicted positive iff the record was retrieved, blocked, passed the time gate and scored >= threshold.
* **scorer-only**: the gold record is fetched directly and the pair scored without retrieval (separates retrieval from scoring).
* "CT.gov sponsor = current owner": CT.gov rewrites the lead sponsor to the current owner (Gilead on Immunomedics
  trials, BMS on the 2006 Medarex trial), so acquisition dates are evaluated at the as-of year for CT.gov sponsors.

## Variants

| variant | e2e P | e2e R | e2e F1 | scorer P | scorer R | scorer F1 | retrieval R (pos) | links (all retrieved) |
|---|---|---|---|---|---|---|---|---|
| hand_set | 0.957 | 0.579 | 0.721 | 0.957 | 0.579 | 0.721 | 0.947 | 1339 |
| hand_set | CT.gov sponsor = current owner | 0.962 | 0.658 | 0.781 | 0.962 | 0.658 | 0.781 | 0.947 | 1372 |
| learned+lag_prior (synthetic) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.947 | 22 |
| learned+lag_prior (synthetic) | CT.gov sponsor = current owner | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.947 | 22 |
| learned_weights (synthetic), hand prior | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.947 | 0 |
| learned_weights (synthetic), hand prior | CT.gov sponsor = current owner | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.947 | 0 |

## By gold case (best variant)

| case | n | label | retrieved | pred_e2e | pred_scorer |
|---|---|---|---|---|---|
| neg:before_priority | 4 | 0 | 1.000 | 0.000 | 0.000 |
| neg:competitor_mention | 4 | 0 | 0.250 | 0.000 | 0.000 |
| neg:same_sponsor_diff_program | 10 | 0 | 1.000 | 0.000 | 0.000 |
| neg:same_target_diff_modality | 4 | 0 | 1.000 | 0.250 | 0.250 |
| neg:same_target_diff_sponsor | 17 | 0 | 1.000 | 0.000 | 0.000 |
| pos:acquired | 4 | 1 | 1.000 | 1.000 | 1.000 |
| pos:licensee | 8 | 1 | 1.000 | 1.000 | 1.000 |
| pos:self | 20 | 1 | 0.950 | 0.500 | 0.500 |
| pos:subsidiary | 6 | 1 | 0.833 | 0.500 | 0.500 |

## By source (best variant)

| source | e2e P | e2e R | scorer P | scorer R | retrieval R (pos) |
|---|---|---|---|---|---|
| ctgov | 0.955 | 0.778 | 0.955 | 0.778 | 1.000 |
| sec | 1.000 | 0.364 | 1.000 | 0.364 | 0.818 |

## Window effects (best variant, scorer-only, positives)

Within 5 years of priority: {'precision': 1.0, 'recall': 0.6562, 'f1': 0.7925, 'tp': 21, 'fp': 0, 'fn': 11, 'tn': 0, 'n': 32}

Beyond: {'precision': 1.0, 'recall': 0.6667, 'f1': 0.8, 'tp': 4, 'fp': 0, 'fn': 2, 'tn': 0, 'n': 6} - pairs [{'pair_id': 'G007', 'lag_years': 10.01}, {'pair_id': 'G008', 'lag_years': 10.69}, {'pair_id': 'G009', 'lag_years': 8.38}, {'pair_id': 'G022', 'lag_years': 5.63}, {'pair_id': 'G024', 'lag_years': 5.43}, {'pair_id': 'G029', 'lag_years': 6.78}].
Excluded by `link.max_trial_lag_years`: none.

## Errors (best variant)

| pair_id | label | case | publication_number | record_id | record_sponsor | retrieved | relation | assignee_score | target_score | modality_score | drug_code_score | time_score | confidence_scorer | confidence_e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G001 | 1 | pos:self | US9808537B2 | NCT02564900 | Daiichi Sankyo Co., Ltd. | True | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.014 | 0.429 | 0.429 |
| G002 | 1 | pos:self | US9808537B2 | NCT03248492 | Daiichi Sankyo | True | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.014 | 0.429 | 0.429 |
| G004 | 1 | pos:subsidiary | US8637642B2 | NCT01409135 | Astellas Pharma Inc | True | acquired | 0.950 | 0.500 | 1.000 | 0.000 | 0.463 | 0.738 | 0.738 |
| G005 | 1 | pos:subsidiary | US8637642B2 | NCT02091999 | Astellas Pharma Global Development, Inc. | True | acquired | 0.921 | 0.500 | 1.000 | 0.000 | 0.869 | 0.798 | 0.798 |
| G006 | 1 | pos:self | US8637642B2 | 0001193125-12-088821 | SEATTLE GENETICS INC /WA | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.720 | 0.805 | 0.805 |
| G008 | 1 | pos:self | US7999083B2 | 0001193125-13-343873 | IMMUNOMEDICS INC | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.140 | 0.699 | 0.699 |
| G010 | 1 | pos:self | US8557966B2 | NCT01609556 | ImmunoGen, Inc. | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.771 | 0.813 | 0.813 |
| G011 | 1 | pos:self | US8557966B2 | 0001047469-11-007714 | IMMUNOGEN INC | False | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.771 | 0.705 | nan |
| G013 | 1 | pos:self | US10519146B2 | 0000318154-19-000008 | AMGEN INC | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.035 | 0.676 | 0.676 |
| G014 | 1 | pos:self | US10689377B2 | NCT03785249 | Mirati Therapeutics Inc. | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.553 | 0.778 | 0.778 |
| G015 | 1 | pos:self | US10689377B2 | 0001628280-19-002289 | Mirati Therapeutics, Inc. | True | self | 1.000 | 0.500 | 1.000 | 0.000 | 0.553 | 0.778 | 0.778 |
| G022 | 1 | pos:self | US9908845B2 | 0001193125-19-122479 | Peloton Therapeutics, Inc. | True | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.933 | 0.653 | 0.653 |
| G035 | 1 | pos:subsidiary | US10934363B2 | 0001193125-20-141663 | Legend Biotech Corp | False | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.980 | 0.746 | nan |
| G074 | 0 | neg:same_target_diff_modality | US10934363B2 | NCT03145181 | Janssen Research & Development, LLC | True | licensee | 0.769 | 1.000 | 0.000 | 0.000 | 0.883 | 0.691 | 0.691 |

## Patent-side features (textmatch on title + abstract + claims)

| family_id | priority_date | targets | modality | code_keys | assignee_entities |
|---|---|---|---|---|---|
| US9808537B2 | 2012-10-11 00:00:00 | CD276;CD33 | adc |  | daiichi_sankyo |
| US10227417B2 | 2013-12-25 00:00:00 | TACSTD2 | adc |  | daiichi_sankyo;sapporo_medical_university |
| US8637642B2 | 2010-09-29 00:00:00 |  | adc |  | E:AGENSYS;E:SEATTLE GENETICS |
| US7999083B2 | 2002-12-13 00:00:00 | ERBB2;CD3E;CD19;MS4A1 | bispecific |  | wd:Q30279582 |
| US8557966B2 | 2010-02-24 00:00:00 |  | adc | CC1065 | E:IMMUNOGEN |
| US10519146B2 | 2017-05-22 00:00:00 | KRAS | small_molecule |  | amgen |
| US10689377B2 | 2017-11-15 00:00:00 |  | small_molecule |  | E:ARRAY;E:MIRATI |
| US8946235B2 | 2011-07-27 00:00:00 | EGFR | small_molecule |  | astrazeneca |
| US10112942B2 | 2016-10-10 00:00:00 | RET | small_molecule |  | E:ARRAY |
| US9908845B2 | 2013-09-09 00:00:00 | EPAS1;VEGFA | small_molecule |  | E:PELOTON |
| US8354509B2 | 2007-06-18 00:00:00 | PDCD1;CD274 | mab |  | E:MSD OSS;E:ORGANON NEDERLAND (from 2013);merck_msd (from 2013) |
| US8008449B2 | 2005-05-09 00:00:00 | PDCD1;CTLA4 | adc |  | ono;E:MEDAREX;E:ER SQUIBB SONS (from 2014) |
| US9593164B2 | 2012-11-21 00:00:00 | EGFR;MET | bispecific |  | wd:Q1053653 |
| US8911993B2 | 2010-12-09 00:00:00 | CD19;CD3E | car_t |  | upenn |
| US10934363B2 | 2015-08-11 00:00:00 | TNFRSF17;CTLA4;PDCD1;CD3E | car_t |  | legend |
| US10398791B2 | 2013-10-18 00:00:00 | FOLH1 | radioligand |  | dkfz;heidelberg_univ |

## Metrics

```json
{
  "threshold": 0.5,
  "n_pairs": 77,
  "n_positive": 38,
  "best_variant": "hand_set | CT.gov sponsor = current owner",
  "best": {
    "end_to_end": {
      "precision": 0.9615,
      "recall": 0.6579,
      "f1": 0.7812,
      "tp": 25,
      "fp": 1,
      "fn": 13,
      "tn": 38,
      "n": 77
    },
    "scorer_only": {
      "precision": 0.9615,
      "recall": 0.6579,
      "f1": 0.7812,
      "tp": 25,
      "fp": 1,
      "fn": 13,
      "tn": 38,
      "n": 77
    },
    "retrieval_recall_positives": 0.9474
  }
}
```
