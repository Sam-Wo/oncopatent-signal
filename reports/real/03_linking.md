# Milestone 3 - Linking

_Generated 2026-11-17 20:50_

Dataset **real**: 40,523,726 scored candidates, 510,771 links (confidence >= 0.5, party match required) for 19,208 families. Model: hand_set.

No ground truth for this dataset here; see `python -m oncopatent.link.gold` for the real gold-set evaluation.

## Metrics

```json
{
  "n_candidates": 40523726,
  "n_links": 510771,
  "n_families_linked": 19208,
  "model": {
    "weights": {
      "assignee": 2.5,
      "target": 2.0,
      "modality": 1.2,
      "drug_code": 3.5,
      "time": 1.0,
      "bias": -4.0
    },
    "time_prior": {
      "median_years": 2.5,
      "sigma": 0.7,
      "followon_weight": 0.6,
      "followon_scale_years": 3.0
    },
    "source": "hand_set"
  },
  "live": {
    "mode": "bulk",
    "ctgov_years": [
      1976,
      2026
    ],
    "n_trials": 126194,
    "ctgov_http_requests": 0,
    "ctgov_cache_hits": 162,
    "sec_code_queries": 9472,
    "sec_cik_queries": 26520,
    "n_sec": 64841,
    "sec_http_requests": 2207,
    "sec_cache_hits": 34443,
    "trials_with_llm_extraction": 71052,
    "name_bridge_dropped": 1809
  }
}
```
