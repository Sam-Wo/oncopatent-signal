# Milestone 2b - Trial extraction

_Generated 2026-11-17 19:57_

Dataset **real**, prompt `trial-v1`, model `claude-haiku-5-5`.

126,194 CT.gov studies; **71,052** interventional with a drug-like intervention (in scope).
Extracted: **71,052**; not reached yet (chunk cap): 0; usage-policy refusals:
0; invalid after retries: 0. Trials without an answer keep their text-matched values.

Share of extracted trials with at least one target: **75.1%**
(text matching alone: ~18% of all real trials).

| modality | trials |
|---|---|
| small_molecule | 37,185 |
| mab | 11,861 |
| other | 6,397 |
| none | 2,811 |
| cell_therapy | 2,507 |
| adc | 2,263 |
| vaccine | 1,956 |
| car_t | 1,953 |
| radioligand | 1,917 |
| bispecific | 1,799 |
| rna | 403 |

## Metrics

```json
{
  "dataset": "real",
  "mode": "off",
  "prompt_version": "trial-v1",
  "model": "claude-haiku-5-5",
  "n_studies": 126194,
  "n_eligible": 71052,
  "n_extracted": 71052,
  "n_pending": 0,
  "n_refused": 0,
  "n_invalid": 0,
  "fraction_with_target": 0.7506,
  "modality_counts": {
    "small_molecule": 37185,
    "mab": 11861,
    "other": 6397,
    "none": 2811,
    "cell_therapy": 2507,
    "adc": 2263,
    "vaccine": 1956,
    "car_t": 1953,
    "radioligand": 1917,
    "bispecific": 1799,
    "rna": 403
  },
  "llm_usage": {
    "model": "claude-haiku-5-5",
    "overrides": null,
    "calls": 0,
    "cache_hits": 71052,
    "failures": 0,
    "retries": 0,
    "validation_retries": 0,
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "usd": 0.0,
    "families_measured": 71052,
    "mean_input_tokens_per_family": 3944.9323171761525,
    "mean_output_tokens_per_family": 405.6210381129314,
    "mean_user_tokens_per_family": 2.000225187186849
  }
}
```
