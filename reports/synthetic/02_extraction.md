# Milestone 2 — Extraction

_Generated 2026-11-08 12:14_

Dataset **synthetic**, 5,845 families. Extractor mode `llm` (LLM scope: pilot; status: fallback: no API key (cache-only)). Rules `rules-v2`, prompt `v1`, model `claude-haiku-5-5`.

Rows by extractor: `rules` 5,845; valid fraction 1.000.

## Accuracy on synthetic ground truth

Oncology families only. Accuracy for modality, claim type, payload/linker (true ADCs); micro precision/recall/F1 and exact-set match for targets, indications and drug codes. `v0 baseline` is the pre-Milestone-2 matcher run on the concatenated text; `naive` uses the improved matchers without context handling; `rules v2` adds position weighting, negation/contrast/background cues, biomarker qualifiers and the bispecific CD3 partner rule.

| metric | v0 baseline | naive (new matchers) | rules v2 | final output |
|---|---|---|---|---|
| n | 5,771 | 5,771 | 5,771 | 5,771 |
| modality_acc | 0.984 | 1.000 | 1.000 | 1.000 |
| claim_type_acc | 1.000 | 1.000 | 1.000 | 1.000 |
| payload_acc_adc | 0.790 | 0.790 | 0.790 | 0.790 |
| payload_acc_adc_mentioned | 1.000 | 1.000 | 1.000 | 1.000 |
| linker_acc_adc | 0.790 | 0.790 | 0.790 | 0.790 |
| targets_p | 0.844 | 0.846 | 0.982 | 0.982 |
| targets_r | 0.971 | 0.984 | 0.993 | 0.993 |
| targets_f1 | 0.903 | 0.910 | 0.987 | 0.987 |
| targets_exact | 0.777 | 0.788 | 0.976 | 0.976 |
| any_target | 0.987 | 1.000 | 1.000 | 1.000 |
| indications_p | 0.989 | 0.998 | 0.999 | 0.999 |
| indications_r | 0.964 | 1.000 | 1.000 | 1.000 |
| indications_f1 | 0.976 | 0.999 | 0.999 | 0.999 |
| indications_exact | 0.943 | 0.998 | 0.998 | 0.998 |
| codes_p | 0.967 | 1.000 | 1.000 | 1.000 |
| codes_r | 0.951 | 0.984 | 0.984 | 0.984 |
| codes_f1 | 0.959 | 0.992 | 0.992 | 0.992 |

### Modality confusion (rules v2; rows = truth)

| true \ pred | small_molecule | mab | adc | bispecific | car_t | cell_therapy | vaccine | rna | radioligand | other |
|---|---|---|---|---|---|---|---|---|---|---|
| small_molecule | 2041 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mab | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| adc | 0 | 0 | 1327 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| bispecific | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 0 | 0 | 0 |
| car_t | 0 | 0 | 0 | 0 | 577 | 0 | 0 | 0 | 0 | 0 |
| cell_therapy | 0 | 0 | 0 | 0 | 0 | 56 | 0 | 0 | 0 | 0 |
| vaccine | 0 | 0 | 0 | 0 | 0 | 0 | 103 | 0 | 0 | 0 |
| rna | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 52 | 0 | 0 |
| radioligand | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 199 | 0 |

### Rules confidence vs correctness (modality and exact target set both correct)

| conf_bin | n | frac | core_fields_correct |
|---|---|---|---|
| [0.0,0.5) | 1 | 0.000 | 0.000 |
| [0.7,0.8) | 26 | 0.005 | 0.692 |
| [0.8,0.9) | 226 | 0.039 | 0.912 |
| [0.9,1.0) | 5518 | 0.956 | 0.980 |

## Hybrid routing

At confidence threshold 0.85, 2.9% of families would go to the LLM.
Rules exact-target accuracy on synthetic text: 0.981 on the kept families (n=5,675) vs 0.698 on the routed ones (n=96).
Most remaining synthetic errors are generator label noise (see caveats), which no confidence score can detect, so on this dataset the router mainly picks up inferred CD3E partners and claims with no recognised claim-type phrase.

## Cost model

Model `claude-haiku-5-5` at $0.1/MTok input, $0.5/MTok output, cache reads $0.01/MTok (pricing as of 2026-10-06). The shared system prompt (~2576 tokens) is read from the prompt cache; each family pays its user turn plus output.

Token source: estimated (no API key): chars/3.2 for input, 200 output tokens assumed (JSON ~110-150 tokens + low-effort thinking); replace with the pilot's measured numbers.

| scenario | user tok | out tok | $/1k fam | $/1k batch | 5,845 fam | 150k | 300k | 300k batch |
|---|---|---|---|---|---|---|---|---|
| synthetic text (this dataset) | 236 | 200 | $0.1494 | $0.0747 | $0.8700 | $22.40 | $44.81 | $22.40 |
| real text, low | 625 | 200 | $0.1883 | $0.0941 | - | $28.24 | $56.48 | $28.24 |
| real text, typical | 1250 | 200 | $0.2508 | $0.1254 | - | $37.61 | $75.23 | $37.61 |
| real text, high | 2500 | 200 | $0.3758 | $0.1879 | - | $56.36 | $112.73 | $56.36 |
| hybrid, real typical (3% to LLM) | 1250 | 200 | $0.0073 | $0.0036 | - | $1.09 | $2.19 | $1.09 |

Batch = Message Batches API (50% off; not implemented in the stage yet, the synchronous path is). Real-text token counts are assumptions until the pilot runs on real data: real independent claims are far longer than the synthetic templates.

## Spot-check (hand annotation)

Sample file: `C:\Users\SamWo\Desktop\projects\oncopatent signal\data\synthetic\annotation\extraction_spotcheck.csv` (100 rows, 0 annotated). Fill the `gold_*` columns (lists `|`-separated, empty = none), set `annotated=1`, rerun the stage.

Tooling self-test on synthetic data (gold filled from truth): n=100, modality 1.000 (95% CI 0.96-1.00), targets F1 0.987. A 100-record sample gives roughly ±5-10 points of uncertainty.

## Caveats

- The synthetic abstracts and claims are template-generated. Phrasing, claim structure and length are far more regular than in real patents, so these numbers are an upper bound for the rules and say little about real-data accuracy. Real accuracy has to come from the hand-annotated spot-check.
- Claim type scores 1.000 only because each synthetic first claim opens with a template phrase ("A method of treating", "A pharmaceutical formulation comprising"). Real claim sets mix preambles, product-by-process and Markush claims; expect clearly lower accuracy.
- Payload/linker accuracy is capped by the text: about one ADC in five never names its payload in the abstract or independent claims (follow-on method/formulation filings). On ADCs whose text names it, accuracy is reported separately (`payload_acc_adc_mentioned`).
- About 90 remaining target false positives are PDCD1 in combination families: claim 1 recites "in combination with an anti-PD-1 antibody", but the generator leaves PDCD1 out of the truth in ~18% of combination families. That is label noise in the generator, not an extraction error, and it caps exact-set accuracy at about 0.99.
- The CD3E partner rule (a bispecific that "redirects T cells" but names one antigen gets CD3E) is a prior: right for 67% of 86 inferences on synthetic data. Inferred partners are flagged in `rules_details.parquet` (`inferred_targets`) and lower the rules confidence, so hybrid mode sends them to the LLM.
- Drug codes are rare (about 4% of families); their precision and recall rest on a few hundred codes.
