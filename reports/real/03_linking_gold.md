# Milestone 3 - Linking: real gold-set evaluation

_Generated 2026-11-08 12:10_

Real gold set: 77 labelled pairs (38 positive) on 16 patents.
Candidates retrieved live from ClinicalTrials.gov / EDGAR full-text search ({'ctgov_queries': 164, 'sec_queries': 52, 'n_trials': 6985, 'n_sec': 1081, 'http_requests': 31, 'cache_hits': 191}); every response
is cached under `data/real/cache/`, so `python -m oncopatent.link.gold --offline` reproduces this note without network.
Threshold 0.5. Best variant: **hand_set | CT.gov sponsor = current owner**.

* **end-to-end**: pair predicted positive iff the record was retrieved, blocked, passed the time gate and scored >= threshold.
* **scorer-only**: the gold record is fetched directly and the pair scored without retrieval (separates retrieval from scoring).
* "CT.gov sponsor = current owner": CT.gov rewrites the lead sponsor to the current owner (Gilead on Immunomedics
  trials, BMS on the 2006 Medarex trial), so acquisition dates are evaluated at the as-of year for CT.gov sponsors.

## Variants

| variant | e2e P | e2e R | e2e F1 | scorer P | scorer R | scorer F1 | retrieval R (pos) | links (all retrieved) |
|---|---|---|---|---|---|---|---|---|
| hand_set | 0.833 | 0.789 | 0.811 | 0.809 | 0.895 | 0.850 | 0.895 | 3351 |
| hand_set | CT.gov sponsor = current owner | 0.842 | 0.842 | 0.842 | 0.818 | 0.947 | 0.878 | 0.895 | 4121 |
| learned+lag_prior (synthetic) | 1.000 | 0.079 | 0.146 | 1.000 | 0.079 | 0.146 | 0.895 | 34 |
| learned+lag_prior (synthetic) | CT.gov sponsor = current owner | 1.000 | 0.079 | 0.146 | 1.000 | 0.079 | 0.146 | 0.895 | 34 |
| learned_weights (synthetic), hand prior | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.895 | 0 |
| learned_weights (synthetic), hand prior | CT.gov sponsor = current owner | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.895 | 0 |

## By gold case (best variant)

| case | n | label | retrieved | pred_e2e | pred_scorer |
|---|---|---|---|---|---|
| neg:before_priority | 4 | 0 | 0.000 | 0.000 | 0.000 |
| neg:competitor_mention | 4 | 0 | 0.250 | 0.000 | 0.000 |
| neg:same_sponsor_diff_program | 10 | 0 | 0.600 | 0.500 | 0.600 |
| neg:same_target_diff_modality | 4 | 0 | 0.500 | 0.000 | 0.250 |
| neg:same_target_diff_sponsor | 17 | 0 | 0.765 | 0.059 | 0.059 |
| pos:acquired | 4 | 1 | 1.000 | 0.500 | 0.500 |
| pos:licensee | 8 | 1 | 1.000 | 1.000 | 1.000 |
| pos:self | 20 | 1 | 0.850 | 0.850 | 1.000 |
| pos:subsidiary | 6 | 1 | 0.833 | 0.833 | 1.000 |

## By source (best variant)

| source | e2e P | e2e R | scorer P | scorer R | retrieval R (pos) |
|---|---|---|---|---|---|
| ctgov | 0.793 | 0.852 | 0.758 | 0.926 | 0.926 |
| sec | 1.000 | 0.818 | 1.000 | 1.000 | 0.818 |

## Window effects (best variant, scorer-only, positives)

Within 5 years of priority: {'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'tp': 32, 'fp': 0, 'fn': 0, 'tn': 0, 'n': 32}

Beyond: {'precision': 1.0, 'recall': 0.6667, 'f1': 0.8, 'tp': 4, 'fp': 0, 'fn': 2, 'tn': 0, 'n': 6} - pairs [{'pair_id': 'G007', 'lag_years': 10.01}, {'pair_id': 'G008', 'lag_years': 10.69}, {'pair_id': 'G009', 'lag_years': 8.38}, {'pair_id': 'G022', 'lag_years': 5.63}, {'pair_id': 'G024', 'lag_years': 5.43}, {'pair_id': 'G029', 'lag_years': 6.78}].
Excluded by `link.max_trial_lag_years`: none.

## Errors (best variant)

| pair_id | label | case | publication_number | record_id | record_sponsor | retrieved | relation | assignee_score | target_score | modality_score | drug_code_score | time_score | confidence_scorer | confidence_e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| G007 | 1 | pos:acquired | US7999083B2 | NCT01631552 | Gilead Sciences | True | acquired | 0.950 | 0.500 | 0.200 | 0.000 | 0.140 | 0.439 | 0.439 |
| G009 | 1 | pos:acquired | US7999083B2 | NCT01270698 | Gilead Sciences | True | acquired | 0.950 | 0.500 | 0.200 | 0.000 | 0.225 | 0.460 | 0.460 |
| G011 | 1 | pos:self | US8557966B2 | 0001047469-11-007714 | IMMUNOGEN INC | False | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.771 | 0.705 | nan |
| G028 | 1 | pos:self | US9593164B2 | NCT02609776 | Janssen Research & Development, LLC | False | self | 1.000 | 1.000 | 1.000 | 0.000 | 0.890 | 0.930 | nan |
| G029 | 1 | pos:self | US9593164B2 | NCT04077463 | Janssen Research & Development, LLC | False | self | 1.000 | 1.000 | 0.000 | 0.000 | 0.362 | 0.703 | nan |
| G035 | 1 | pos:subsidiary | US10934363B2 | 0001193125-20-141663 | Legend Biotech Corp | False | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.980 | 0.746 | nan |
| G042 | 0 | neg:same_sponsor_diff_program | US10227417B2 | NCT02564900 | Daiichi Sankyo Co., Ltd. | True | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.853 | 0.635 | 0.635 |
| G044 | 0 | neg:same_sponsor_diff_program | US8637642B2 | NCT01672775 | Agensys, Inc. | True | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.896 | 0.730 | 0.730 |
| G048 | 0 | neg:same_sponsor_diff_program | US8557966B2 | NCT02674763 | ImmunoGen, Inc. | True | self | 1.000 | 0.500 | 0.500 | 0.000 | 0.455 | 0.635 | 0.635 |
| G050 | 0 | neg:same_target_diff_sponsor | US10519146B2 | NCT03785249 | Mirati Therapeutics Inc. | True | none | 0.000 | 1.000 | 1.000 | 0.000 | 0.839 | 0.510 | 0.510 |
| G063 | 0 | neg:same_sponsor_diff_program | US8354509B2 | NCT01357161 | Merck Sharp & Dohme LLC | True | subsidiary | 0.950 | 0.500 | 0.500 | 0.000 | 0.477 | 0.611 | 0.611 |
| G069 | 0 | neg:same_sponsor_diff_program | US9593164B2 | NCT03399799 | Janssen Research & Development, LLC | False | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.601 | 0.575 | nan |
| G072 | 0 | neg:same_sponsor_diff_program | US8911993B2 | NCT03089203 | University of Pennsylvania | True | self | 1.000 | 0.000 | 1.000 | 0.000 | 0.425 | 0.531 | 0.531 |
| G074 | 0 | neg:same_target_diff_modality | US10934363B2 | NCT03145181 | Janssen Research & Development, LLC | False | licensee | 0.769 | 1.000 | 0.000 | 0.000 | 0.883 | 0.691 | nan |

## Patent-side features (textmatch on title + abstract + claims)

| family_id | priority_date | targets | modality | code_keys | assignee_entities |
|---|---|---|---|---|---|
| US9808537B2 | 2012-10-11 00:00:00 | CD276;CD33 | adc |  | daiichi_sankyo |
| US10227417B2 | 2013-12-25 00:00:00 | TACSTD2 | adc |  | daiichi_sankyo;sapporo_medical_university |
| US8637642B2 | 2010-09-29 00:00:00 |  | adc |  | E:AGENSYS;E:SEATTLE GENETICS |
| US7999083B2 | 2002-12-13 00:00:00 | ERBB2;CD3E;CD19;MS4A1 | bispecific |  | E:IMMUNOMEDICS |
| US8557966B2 | 2010-02-24 00:00:00 |  | adc | CC1065 | E:IMMUNOGEN |
| US10519146B2 | 2017-05-22 00:00:00 | KRAS | small_molecule |  | amgen |
| US10689377B2 | 2017-11-15 00:00:00 |  | small_molecule |  | E:ARRAY;E:MIRATI |
| US8946235B2 | 2011-07-27 00:00:00 | EGFR | small_molecule |  | astrazeneca |
| US10112942B2 | 2016-10-10 00:00:00 | RET | small_molecule |  | E:ARRAY |
| US9908845B2 | 2013-09-09 00:00:00 | EPAS1;VEGFA | small_molecule |  | E:PELOTON |
| US8354509B2 | 2007-06-18 00:00:00 | PDCD1;CD274 | mab |  | E:MSD OSS |
| US8008449B2 | 2005-05-09 00:00:00 | PDCD1;CTLA4 | adc |  | ono;E:MEDAREX |
| US9593164B2 | 2012-11-21 00:00:00 | EGFR;MET | bispecific |  | E:JANSSEN |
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
      "precision": 0.8421,
      "recall": 0.8421,
      "f1": 0.8421,
      "tp": 32,
      "fp": 6,
      "fn": 6,
      "tn": 33,
      "n": 77
    },
    "scorer_only": {
      "precision": 0.8182,
      "recall": 0.9474,
      "f1": 0.878,
      "tp": 36,
      "fp": 8,
      "fn": 2,
      "tn": 31,
      "n": 77
    },
    "retrieval_recall_positives": 0.8947
  }
}
```
