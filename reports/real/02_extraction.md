# Milestone 2 — Extraction

_Generated 2026-11-15 11:46_

Dataset **real**, 387,355 families. Extractor mode `llm` (LLM scope: full; status: ran on full: 386273/387355 valid). Rules `rules-v2`, prompt `v1`, model `claude-haiku-5-5`.

Rows by extractor: `llm:claude-haiku-5-5` 386,273, `rules` 1,082; valid fraction 1.000.

## Hybrid routing

At confidence threshold 0.85, 95.9% of families would go to the LLM.

## Cost model

Model `claude-haiku-5-5` at $0.1/MTok input, $0.5/MTok output, cache reads $0.01/MTok (pricing as of 2026-10-06). The shared system prompt (~5385 tokens) is read from the prompt cache; each family pays its user turn plus output.

Token source: measured over 387355 families (API usage, incl. cached responses).

| scenario | user tok | out tok | $/1k fam | $/1k batch | 387,355 fam | 150k | 300k | 300k batch |
|---|---|---|---|---|---|---|---|---|
| synthetic text (this dataset) | 2 | 508 | $0.3085 | $0.1543 | $119.52 | $46.28 | $92.56 | $46.28 |
| real text, low | 625 | 508 | $0.3709 | $0.1854 | - | $55.63 | $111.26 | $55.63 |
| real text, typical | 1250 | 508 | $0.4334 | $0.2167 | - | $65.00 | $130.01 | $65.00 |
| real text, high | 2500 | 508 | $0.5584 | $0.2792 | - | $83.75 | $167.50 | $83.75 |
| hybrid, real typical (96% to LLM) | 1250 | 508 | $0.4155 | $0.2078 | - | $62.33 | $124.65 | $62.33 |

Batch = Message Batches API (50% off; not implemented in the stage yet, the synchronous path is). Real-text token counts are assumptions until the pilot runs on real data: real independent claims are far longer than the synthetic templates.

## LLM run

0 API calls, 387355 cache hits, 0 failures, 0 validation retries, 0 backoffs; spend this run $0.0000.

## Usage-policy refusals

The model's usage-policy classifier declined 1,082 families (0.28% of those the LLM answered). A refusal is cached once and never resent; those families keep their rules extraction (`extractor = rules`). The refused set is not a random sample: it is concentrated in toxin and virus engineering (dual-use biology), much of it only loosely oncology.

Share of refused families whose title or abstract mentions: toxin 23%; virus or viral vector 36%; vaccine 19%; oncolytic 2%; mentions cancer or tumour 39%.

Rules modality of the refused families: `other` 639, `vaccine` 190, `mab` 128, `small_molecule` 85, `rna` 14, `adc` 10.

Consequence: LLM coverage is thinner for immunotoxins, toxin payloads and oncolytic or vector-based products, so modality and target counts in those classes lean on the rules. Tightening the oncology filter would remove most refusals at the source (many are non-oncology toxins and veterinary vaccines).

Examples: "Preparation method and application of hairyvein agrimony exosome carrying miR-20a-5p inhibitor"; "FcRn high-expression M1 type macrophage and preparation method and application thereof"; "Engineering bacterium, construction method, engineering bacterium drug delivery system and application thereof"; "Administration of vaccines to sites of temporally induced cell-mediated hypersensitivity reactions, to facilitate the development of protective sensitization against infectious diseases and cancers"; "Tertiary structure stabilizing domain for chimeric receptor binding protein"; "Method for production of enhanced traceable immunizing drinking water and other liquid and gas products, devices for production and use thereof, and use of the enhanced products for immunizing living beings".

## Spot-check (hand annotation)

Sample file: `C:\Users\SamWo\Desktop\projects\oncopatent signal\data\real\annotation\extraction_spotcheck.csv` (100 rows, 0 annotated). Fill the `gold_*` columns (lists `|`-separated, empty = none), set `annotated=1`, rerun the stage.

## Caveats

- The synthetic abstracts and claims are template-generated. Phrasing, claim structure and length are far more regular than in real patents, so these numbers are an upper bound for the rules and say little about real-data accuracy. Real accuracy has to come from the hand-annotated spot-check.
- Claim type scores 1.000 only because each synthetic first claim opens with a template phrase ("A method of treating", "A pharmaceutical formulation comprising"). Real claim sets mix preambles, product-by-process and Markush claims; expect clearly lower accuracy.
- Payload/linker accuracy is capped by the text: about one ADC in five never names its payload in the abstract or independent claims (follow-on method/formulation filings). On ADCs whose text names it, accuracy is reported separately (`payload_acc_adc_mentioned`).
- About 90 remaining target false positives are PDCD1 in combination families: claim 1 recites "in combination with an anti-PD-1 antibody", but the generator leaves PDCD1 out of the truth in ~18% of combination families. That is label noise in the generator, not an extraction error, and it caps exact-set accuracy at about 0.99.
- The CD3E partner rule (a bispecific that "redirects T cells" but names one antigen gets CD3E) is a prior: unmeasured here. Inferred partners are flagged in `rules_details.parquet` (`inferred_targets`) and lower the rules confidence, so hybrid mode sends them to the LLM.
- Drug codes are rare (about 4% of families); their precision and recall rest on a few hundred codes.
