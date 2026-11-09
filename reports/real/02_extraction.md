# Milestone 2 — Extraction

_Generated 2026-11-08 20:51_

Dataset **real**, 387,355 families. Extractor mode `llm` (LLM scope: pilot; status: ran on pilot: 496/500 valid). Rules `rules-v2`, prompt `v1`, model `claude-haiku-5-5`.

Rows by extractor: `rules` 386,859, `llm:claude-haiku-5-5` 496; valid fraction 1.000.

## Hybrid routing

At confidence threshold 0.85, 95.9% of families would go to the LLM.

## Cost model

Model `claude-haiku-5-5` at $0.1/MTok input, $0.5/MTok output, cache reads $0.01/MTok (pricing as of 2026-10-06). The shared system prompt (~5519 tokens) is read from the prompt cache; each family pays its user turn plus output.

Token source: measured over 496 families (API usage, incl. cached responses).

| scenario | user tok | out tok | $/1k fam | $/1k batch | 387,355 fam | 150k | 300k | 300k batch |
|---|---|---|---|---|---|---|---|---|
| synthetic text (this dataset) | 2 | 580 | $0.3454 | $0.1727 | $133.79 | $51.81 | $103.62 | $51.81 |
| real text, low | 625 | 580 | $0.4077 | $0.2038 | - | $61.15 | $122.31 | $61.15 |
| real text, typical | 1250 | 580 | $0.4702 | $0.2351 | - | $70.53 | $141.06 | $70.53 |
| real text, high | 2500 | 580 | $0.5952 | $0.2976 | - | $89.28 | $178.56 | $89.28 |
| hybrid, real typical (96% to LLM) | 1250 | 580 | $0.4508 | $0.2254 | - | $67.63 | $135.25 | $67.63 |

Batch = Message Batches API (50% off; not implemented in the stage yet, the synchronous path is). Real-text token counts are assumptions until the pilot runs on real data: real independent claims are far longer than the synthetic templates.

## LLM run

496 API calls, 0 cache hits, 0 failures, 0 validation retries, 0 backoffs; spend this run $0.2472.

## Spot-check (hand annotation)

Sample file: `C:\Users\SamWo\Desktop\projects\oncopatent signal\data\real\annotation\extraction_spotcheck.csv` (100 rows, 0 annotated). Fill the `gold_*` columns (lists `|`-separated, empty = none), set `annotated=1`, rerun the stage.

## Caveats

- The synthetic abstracts and claims are template-generated. Phrasing, claim structure and length are far more regular than in real patents, so these numbers are an upper bound for the rules and say little about real-data accuracy. Real accuracy has to come from the hand-annotated spot-check.
- Claim type scores 1.000 only because each synthetic first claim opens with a template phrase ("A method of treating", "A pharmaceutical formulation comprising"). Real claim sets mix preambles, product-by-process and Markush claims; expect clearly lower accuracy.
- Payload/linker accuracy is capped by the text: about one ADC in five never names its payload in the abstract or independent claims (follow-on method/formulation filings). On ADCs whose text names it, accuracy is reported separately (`payload_acc_adc_mentioned`).
- About 90 remaining target false positives are PDCD1 in combination families: claim 1 recites "in combination with an anti-PD-1 antibody", but the generator leaves PDCD1 out of the truth in ~18% of combination families. That is label noise in the generator, not an extraction error, and it caps exact-set accuracy at about 0.99.
- The CD3E partner rule (a bispecific that "redirects T cells" but names one antigen gets CD3E) is a prior: unmeasured here. Inferred partners are flagged in `rules_details.parquet` (`inferred_targets`) and lower the rules confidence, so hybrid mode sends them to the LLM.
- Drug codes are rare (about 4% of families); their precision and recall rest on a few hundred codes.
