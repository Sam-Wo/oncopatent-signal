# Extraction (Milestone 2)

Stage `extract` turns each patent family's abstract and independent claims into structured facts:
target, modality, ADC payload/linker, indications, claim type and drug codes. There are two
extractors behind one output contract:

- **rules**: dictionary/regex matchers (`oncopatent.textmatch`) plus context rules (`extract/rules.py`). Free, deterministic, always available.
- **llm**: Claude Haiku 5.5 through the Anthropic Messages API (`extract/llm.py`), with a versioned prompt, structured output, Pydantic validation, an on-disk cache and cost accounting.

```
python -m oncopatent run extract                                  # mode from config (default: llm pilot, rules fallback)
python -m oncopatent run extract --set extract.extractor=rules    # rules only
python -m oncopatent run extract --set extract.extractor=hybrid   # rules, LLM for low-confidence records
python -m oncopatent run extract --set extract.allow_full_run=true  # after reviewing the pilot cost
```

Outputs:

| path | content |
|---|---|
| `data/{ds}/processed/extractions.parquet` | the contract table (below) |
| `data/{ds}/cache/extraction/{family_id}__{prompt_version}__{model}.json` | every raw LLM response, with usage and cost |
| `data/{ds}/annotation/extraction_spotcheck.csv` | 100-record hand-annotation sample (never overwritten) |
| `artifacts/{ds}/extract/metrics.json` | all metrics, the cost model and LLM usage |
| `artifacts/{ds}/extract/rules_details.parquet` | rules confidence, target/modality scores, inferred targets |
| `reports/{ds}/02_extraction.md` | results note |
| `docs/spend_log.csv` | one appended line per run that spent real money |

## Schema

`schemas.PatentExtraction` (Pydantic) is the single schema for both extractors. Rows in `extractions.parquet`:

| column | type | notes |
|---|---|---|
| family_id | str | |
| targets | list[str] | HGNC symbols via `vocab.normalize_target`, ordered by first mention (claims first) |
| modality | str | one of `vocab.MODALITIES` |
| payload, linker | str or null | ADC only (the schema clears them for every other modality) |
| indications | list[str] | `vocab.INDICATIONS` keys where possible, otherwise the lower-case name |
| claim_type | str | one of `vocab.CLAIM_TYPES`, decided from the first independent claim |
| drug_codes | list[str] | upper case; salt or form letters dropped (`DS-8201a` becomes `DS-8201`) |
| extractor | str | `rules` or `llm:<model>` |
| prompt_version | str | `rules-v2` for rules rows, `extract.prompt_version` (e.g. `v1`) for LLM rows |
| valid | bool | False only when the LLM answered but its output never validated. The row then carries the rules values. |

Schema conventions, which the rules and the prompt share:

- Both arms of a bispecific are targets (BCMA x CD3 gives `TNFRSF17`, `CD3E`).
- The target of a *claimed* combination partner is a target ("in combination with an anti-PD-1 antibody" gives `PDCD1`).
- Genes mentioned only as background or prior art, as patient-population biomarkers ("HER2-low breast cancer"), or in hedged combinations ("... is contemplated") are not targets.

## Rules extractor

`textmatch` finds mentions. `rules.py` decides which mentions describe the claimed invention:

1. **Segmentation and position weights.** Claim 1 (2.5) > first abstract sentence (2.0) > title (1.5) > other abstract sentences and independent claims (1.0). Repetition within one segment doesn't add up: the extractor takes the maximum per segment and sums over segments.
2. **Context multipliers per mention.**
   - Contrast or negation drops the mention while the cue is in scope, up to the next clause boundary: "unlike", "rather than", "does not bind", "do not require", "irrespective of".
   - Background is weighted ×0.1: "prior", "existing", "resistance to", "after progression on", "standard of care".
   - Hedged combinations are weighted ×0.3: "contemplated", "may be combined".
   - A biomarker qualifier followed by a disease word is weighted ×0.15: "HER2-low breast cancer", "EGFR-mutant NSCLC".
   - Role cues are weighted ×1.5: "binds X", "anti-X", "X inhibitor", "X x CD3", "specific for X".
3. **Selection.** A target is kept if its score is ≥ 1.0 and ≥ 10% of the top score. A gene that only ever appears in discounted contexts can't reach 1.0 by repetition, but it can still be the single fallback target when nothing else is named.
4. **Bispecific CD3 partner** (`extract.rules.infer_cd3_partner`). A bispecific that "redirects T cells" but names a single antigen gets `CD3E`. This is a prior: it is flagged in `inferred_targets` and lowers the confidence.
5. **Known drugs.** INN and brand names resolve to targets (trastuzumab gives ERBB2, sacituzumab gives TACSTD2). ADC INN suffixes resolve to payload and linker per their INN definitions: vedotin = MMAE + valine-citrulline, deruxtecan = DXd + GGFG, govitecan = SN-38 + CL2A, and so on.
6. **Modality.** Position-weighted phrase evidence from every non-distractor sentence, with combination-partner clauses ("with an anti-PD-1 antibody") removed. Specific modalities (ADC, bispecific, CAR-T, radioligand, cell therapy) win over generic antibody evidence.
7. **Confidence** = 0.4·modality margin + 0.4·target clarity + 0.2·claim-type evidence. Hybrid mode routes on it.

Matcher fixes in `textmatch.py` (public signatures unchanged; additions: `modality_scores`, `decide_modality`, `find_known_drugs`, `adc_inn_parts`, `claim_type_detail`):

- Plurals for indications ("solid tumours"). No "lymphoma" inside "anaplastic lymphoma kinase".
- The aliases `B4` and `neu` are accepted only in a binding context.
- In ALL-CAPS text, `MET`, `KIT` and `AR` need a role context ("KIT COMPRISING ..." is not KIT).
- Extra cell-therapy, ADC and small-molecule cues, plus INN stems (-tamab, -cabtagene, -tinib, ...).
- Drug codes:
  - excluded: cell lines (HCT116, BT474), deposit numbers (PTA-, NCIMB), conference years (ESMO2020), antigen aliases (GA733-1);
  - accepted: radiolabelled codes (177Lu-PSMA-617 gives PSMA-617), and hyphenated codes whose prefix is a gene family but whose number is outside that family's range (TLR-240).
- Extra payload and linker spellings (vcMMAE, sulfo-SPDB, mc-vc-PABC).
- "A kit comprising X and instructions" is no longer a combination claim.

## LLM extractor

**Model.** `extract.llm.model`, default `claude-haiku-5-5`, the current cheap bulk model. Request settings:

- `output_config.effort: low`, adaptive thinking (`thinking: disabled` is allowed and cuts output tokens).
- No `temperature`: Haiku 5.5 rejects non-default sampling parameters with HTTP 400, so the old `temperature: 0.0` config key was removed.

**Input.** The abstract plus the independent claims, in XML tags. Per spec 4.2 the extractor never sends the description, and it sends the title only with `extract.llm.include_title: true`. The patent text is declared to be data, not instructions.

**Prompt** (`extract/prompts/v1.md`):

- The system prompt holds the field definitions and inclusion/exclusion rules (the same conventions as the rules extractor), alias normalisation and the INN payload/linker table.
- Vocabulary lists are filled in deterministically from `oncopatent.vocab`.
- Two worked examples follow: an ADC with a contrast distractor, and a KRAS G12C combination with a drug code.
- The system prompt is identical for every patent and is sent as a text block with `cache_control: {type: ephemeral}`. Every request after the first reads it from the prompt cache at 0.1× the input price. It is ~2.6k tokens; Haiku 5.5 needs ≥ 512 tokens to cache.
- To warm the cache, the extractor makes requests one at a time until the first real API call, then fans out.
- Any prompt change must bump `extract.prompt_version`, because the version is part of the cache key.

**Structured output.** `output_config.format` carries a JSON schema with all seven fields required, `additionalProperties: false`, and enums for modality and claim type. Every answer is then validated again:

- the exact field set must be present (`PatentExtraction` has defaults, so `{}` would otherwise "validate");
- the values must pass Pydantic;
- the values are mapped onto the vocabulary (aliases to HGNC, "HER2-low breast cancer" to `breast cancer`, "deruxtecan" to `DXd`).

Retries:

- Invalid output (bad JSON, wrong enum, missing field, truncation at `max_tokens`) is retried up to `max_validation_retries` times with the error appended to the user turn. A truncated answer doubles `max_tokens`.
- `stop_reason: refusal` is not retried.

**Concurrency and backoff.** A thread pool of `max_concurrency` (8) workers. The SDK client is built with `max_retries=0` so the extractor owns retries:

- 429, 529, 5xx and connection errors get exponential backoff with jitter (and honour `retry-after`), up to `max_backoff_retries`.
- Authentication, permission, not-found and bad-request errors abort the run; the remaining families fall back to rules.

**Cache.** One JSON file per family at `cfg.paths.extraction_cache / f"{family_id}__{prompt_version}__{model}.json"`. The file holds:

- every raw response, stop reason, request id and token usage;
- the cost of the call;
- a hash of the rendered input, so changed text counts as a cache miss.

Reruns cost nothing. Cached failures are reused too (no repeated spend) unless `retry_invalid_cached: true`. Without an API key the extractor runs cache-only.

**Fallback.** If `extract.extractor` is `llm` or `hybrid` and neither `ANTHROPIC_API_KEY` nor `ANTHROPIC_AUTH_TOKEN` is set, the stage logs:

```
WARNING ... extract.extractor=llm but no ANTHROPIC_API_KEY is set: falling back to the rules extractor ...
```

It then writes rules output for every family, reusing any cached LLM responses.

**Budget guards.**

- `extract.allow_full_run: false` (default) limits the LLM to `extract.pilot_size` (500) families, sampled with `project.seed`.
- `extract.llm.max_usd` (default $25) stops API calls in a run once real spend reaches the cap; the remaining families fall back to rules.
- Each run with real spend appends one line to `docs/spend_log.csv` (category `llm`) with calls, token counts and USD. The file is append-only.

## Providers: Claude subscription (CLI) or API

`extract.llm.provider` selects how the LLM is called; everything else (prompt, schema, cache, validation retries,
normalisation, pilot gate, budget guard) is shared.

| provider | how | billing | throughput (measured) |
|---|---|---|---|
| `claude_code` (default) | `claude -p --model claude-haiku-5-5 --json-schema <schema> --system-prompt-file <prompt> --tools ""` per family, via `ClaudeCodeClient` (`extract/claude_cli.py`), a drop-in for the SDK client | counts against the Claude plan's usage limits; `$0` logged, API-equivalent cost recorded as notional | 11 families in 18 s at concurrency 3 (≈ 2k/hour if limits allow) |
| `anthropic` | Anthropic SDK `messages.create` with structured outputs and prompt caching | per token (`ANTHROPIC_API_KEY`) | bounded by API rate limits |

Notes on the CLI backend:
- The subprocess environment drops `ANTHROPIC_API_KEY`, so CLI calls can never silently bill API credits.
- The system prompt goes through a file: on Windows `claude` is a `.cmd` shim, and cmd.exe caps command lines at
  8,191 characters.
- The CLI runs in an empty temp directory with `--strict-mcp-config`, so no project `CLAUDE.md` or MCP servers are
  loaded.
- A usage-limit response raises `UsageLimitReached`, which stops the run; remaining families keep their rules
  extraction, and the on-disk cache means the next run resumes. Authentication problems raise `ClaudeCLIUnavailable`.
- Headless machines (e.g. a homelab container): run `claude setup-token` once and pass `CLAUDE_CODE_OAUTH_TOKEN`.
- Smoke test on 11 synthetic families with the real CLI: 11/11 valid; vs truth, modality 11/11, targets 10/11,
  claim type 10/11; the rerun made zero calls (cache).

Subscription usage limits make the CLI suited to the 500-family pilot, the spot-check and hybrid mode (LLM only
for low-confidence rules records, ~3% of families on synthetic data). A full LLM pass over 150k+ families is better
done through the API, ideally with the Batch API.

## Costs

Haiku 5.5 pricing used (Anthropic API, as of 2026-10-06, prompts ≤ 100K tokens):

- $0.10 per MTok input, $0.50 per MTok output;
- cache reads $0.01 per MTok, 5-minute cache writes $0.125 per MTok;
- Message Batches 50% off.

Re-check current pricing before budgeting; override it with `extract.llm.pricing`. Per family, the cost is the uncached user turn plus the cached system prompt read plus the output.

Until the pilot runs, token counts are estimates. Input is estimated as characters ÷ 3.2; the Claude 5 tokenizer yields about 30% more tokens than older models. Output is assumed at 200 tokens (JSON ~110–150 tokens plus low-effort thinking).

| scenario | user tokens | $/1k families | 150k families | 300k families | 300k, batch |
|---|---|---|---|---|---|
| synthetic text (5,845 families: ~$0.87) | 236 | $0.15 | $22 | $45 | $22 |
| real text, low | 625 | $0.19 | $28 | $56 | $28 |
| real text, typical | 1,250 | $0.25 | $38 | $75 | $38 |
| real text, high | 2,500 | $0.38 | $56 | $113 | $56 |

The 500-family pilot costs about $0.08 on synthetic text and about $0.13 on typical real text. Real independent claims are much longer than the synthetic templates, so the real-text rows are assumptions; the pilot measures the actual tokens per family and the stage re-extrapolates from those (`metrics.json → cost_model`).

Output tokens are the largest cost component, so the levers are, in order:

1. Message Batches (−50%);
2. hybrid routing (only low-confidence rules records go to the LLM);
3. `thinking: disabled` (fewer output tokens).

The stage currently uses the synchronous API; batch submission is a planned extension.

## Evaluation

**Synthetic data** (`evaluate.evaluate_synthetic`, truth read only there). Scope is oncology families only. Metrics:

- accuracy for modality and claim type;
- accuracy for payload and linker on true ADCs, plus accuracy restricted to ADCs whose text names the payload;
- micro precision, recall and F1, plus exact-set match, for targets, indications and drug codes;
- a modality confusion matrix;
- a confidence-vs-correctness table for the rules confidence.

The `v0 baseline` column was measured once with the pre-Milestone-2 `textmatch` (context-free matchers on title + abstract + independent claims concatenated) and is kept as a constant in `stage.py`. The `naive` column reruns that approach live with the improved matchers.

Results on synthetic data (5,771 oncology families):

| metric | v0 baseline | naive (new matchers) | rules v2 |
|---|---|---|---|
| modality accuracy | 0.984 | 1.000 | 1.000 |
| claim type accuracy | 1.000 | 1.000 | 1.000 |
| payload accuracy (ADC) | 0.790 | 0.790 | 0.790 |
| payload accuracy (ADC, payload named in text) | 1.000 | 1.000 | 1.000 |
| targets P / R / F1 | 0.844 / 0.971 / 0.903 | 0.846 / 0.984 / 0.910 | 0.982 / 0.993 / 0.987 |
| targets exact set | 0.777 | 0.788 | 0.976 |
| indications P / R / F1 | 0.989 / 0.964 / 0.976 | 0.998 / 1.000 / 0.999 | 0.999 / 1.000 / 0.999 |
| indications exact set | 0.943 | 0.998 | 0.998 |
| drug codes P / R / F1 | 0.967 / 0.951 / 0.959 | 1.000 / 0.984 / 0.992 | 1.000 / 0.984 / 0.992 |

Measured ablation: without the CD3 partner rule, exact-set target accuracy is 0.966 (0.976 with it). The rule is right for 67% of its 86 inferences.

**Real data** (spot-check tooling):

1. On the first run the stage writes `data/real/annotation/extraction_spotcheck.csv`: `extract.spot_check_size` (100) families, stratified by predicted modality and seeded. Each row has the title, the abstract, the independent claims, the `pred_*` fields and empty `gold_*` columns. List fields are `|`-separated; an empty gold cell on an annotated row means "none".
2. The annotator fills `gold_*` and sets `annotated=1`.
3. The next `run extract` scores the annotated rows (`evaluate.score_spotcheck`). It reports modality accuracy with a 95% Wilson interval and set metrics for targets, indications and codes, and normalises free-text gold values the same way as predictions.

The stage never overwrites the file. On synthetic data the stage also fills a copy from the truth and scores it, as a self-test of the tooling.

## Limitations

- **Synthetic text is template text.** Phrasing, claim structure and length are far more regular than in real patents. The synthetic scores are an upper bound for the rules and say little about real-data accuracy, which must come from the hand-annotated spot-check (and from the LLM pilot on real data).
- **Claim type scores 1.000 only because the synthetic templates are easy.** Every synthetic first claim opens with a stock phrase. Real claim sets mix preambles, product-by-process claims, Markush groups and "use" claims, so expect clearly lower accuracy.
- **Payload/linker accuracy is capped by the input.** About one ADC in five never names its payload in the abstract or independent claims (follow-on method and formulation filings). The description would contain it, but spec 4.2 excludes the description to save cost.
- **Generator label noise caps target accuracy.** About 90 of the remaining target false positives are PDCD1 in combination families: claim 1 recites "in combination with an anti-PD-1 antibody", but the generator omits PDCD1 from the truth in ~18% of combination families. That caps exact-set target accuracy near 0.99. No confidence score can detect this noise, so on synthetic data the hybrid router mostly picks up inferred CD3 partners and claims without a recognised claim-type phrase.
- **The rules vocabulary is closed.** Targets outside `vocab.TARGETS` are invisible to the rules; the LLM can return other HGNC symbols. The supplementary phrase lists in `textmatch.py` (`_EXTRA_MODALITY_PHRASES`, `_EXTRA_INDICATIONS`, `_EXTRA_PAYLOADS`, `_EXTRA_LINKERS`) are candidates to move into `vocab.py`.
- **The LLM path is unmeasured.** No API key was available while building it; it is fully unit-tested against a fake client. The first real pilot should be checked for:
  - the cache hit rate (`cache_read_input_tokens` > 0 after the first call);
  - measured tokens per family;
  - LLM accuracy versus rules on the same 500 synthetic families (`llm_subset` vs `rules_on_llm_subset` in `metrics.json`).
