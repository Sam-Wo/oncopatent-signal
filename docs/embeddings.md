# Milestone 5: citation-trained patent embeddings (spec 6a)

`python -m oncopatent run embed` · code in `src/oncopatent/embed/` · results note `reports/{ds}/05_embeddings.md`
· metrics `artifacts/{ds}/embed/metrics.json` · GPU runs: `scripts/gpu/README.md`.

## What it does

1. **Held-out citation retrieval split** (`embed/split.py`). Citing families that cite at least one
   earlier-priority family are eligible queries. The pool is the latest `eval_pool_fraction` (30%) of them by
   priority date, and `eval_holdout_fraction` (10%) of all eligible citing families is drawn from that pool with
   the project seed. A query's relevant set is its outgoing in-subset citations. Its corpus is **every family with
   an earlier priority date** (the query itself and anything later are masked).
2. **No leakage.** No training pair touches a held-out query on either side (citing *or* cited). This is
   asserted at runtime (`assert_no_leakage`) and in the tests. Hard negatives never come from held-out queries.
3. **Baselines** (zero-shot). TF-IDF (word 1-2-grams, sanity baseline) and every `embeddings.candidates`
   encoder, plus `gpu_candidates` (bert-for-patents) when CUDA is available. The base model is the candidate with
   the best `selection_metric` (recall@10), "by baseline performance, not by name".
4. **Contrastive fine-tuning** (`embed/finetune.py`). sentence-transformers `MultipleNegativesRankingLoss` over
   (citing, cited, hard negative) triplets. Other in-batch pairs are negatives, and batches never contain the
   same family twice, so an in-batch negative is never an accidental positive. Hard negative = a family in the
   **same CPC main group** as the cited one, with earlier priority than the citing one, no citation link to it
   in either direction, and not a query. Text = `text_fields` (title + abstract). A small explicit training
   loop is used because the HF Trainer path needs `datasets`/`accelerate`, which are not dependencies.
   Linear warm-up/decay, grad-clip 1.0, bf16 autocast on CUDA.
5. **Evaluation**: recall@{1,5,10,50} and MRR before vs after fine-tuning on the *same* queries, plus a
   synthetic-truth sanity check (do neighbours share the true target/modality more often?) and a
   **topic-oracle ceiling** (ranking by the true topic itself).

On CPU, training uses all pairs of `cpu_sample_families` sampled citing families (600 ≈ 2.8k pairs), one
epoch, with a `cpu_max_minutes` guard. On GPU the sample is `gpu_sample_families` (null = all).

## Tags and leakage: which embedding to use where

The fine-tuned models learn from citation links, so their vectors *encode citations*. Any downstream task
that predicts something after a date must not use vectors trained on citations made after that date.

| tag | trained on | `citation_cutoff` (meta.json) | use it for |
|---|---|---|---|
| `base` | nothing (zero-shot) | `null`, `citation_signal: none` | anything; the safe fallback |
| `finetuned` | all citations except held-out retrieval queries | `null` | map, neighbours, search, clustering (6d), the production GNN forecast. **Not** temporal evaluation |
| `finetuned_pre{YEAR}` | only citations dated before YEAR-01-01 (minus held-out queries); hard negatives limited to families published before the cutoff, and "no link" is judged on pre-cutoff citations | `"YEAR-01-01"` | temporal tasks whose prediction cutoff is ≥ YEAR: GNN backtest (6b, `gnn.split_year`), dev model (6c, `devmodel.test_from_year`) |

`embeddings.temporal_cutoffs: auto` trains one model at `min(devmodel.test_from_year, gnn.split_year)`
(currently 2018). A model trained only on citations before 2018 is leakage-safe for both the dev model's 2018
test split and the GNN's 2019 split, and costs one fine-tune instead of two. Set an explicit list
(e.g. `[2018, 2019]`) to train one model per cutoff.

Downstream helpers (`oncopatent.embed.store`):

```python
from oncopatent.embed.store import load_embeddings, resolve_tag, leakage_safe_tag, aligned
ids, vecs, meta = load_embeddings(cfg.paths, resolve_tag(cfg))           # map / neighbours (finetuned, else base)
tag = leakage_safe_tag(cfg, cfg.get("devmodel.test_from_year"))           # finetuned_pre{Y<=year}, else base
ids, vecs, meta = load_embeddings(cfg.paths, tag)
X = aligned(ids, vecs, families.family_id)                                 # reorder to your rows
```

Contract (docs/data_contracts.md §5): `vectors.npy` float32 [n, d], L2-normalised; `ids.parquet` (one column
`family_id`, same row order as `families.parquet`); `meta.json` with `model_name`, `base_model`, `dim`, `n`,
`created`, `text_fields`, `citation_cutoff`, `citation_signal`, `leakage_safe_for`, `train_info`.
Fine-tuned models: `artifacts/{ds}/embed/model/` (`finetuned`) and `.../model_pre{YEAR}/`.

## Results (synthetic, CPU)

Full numbers: `reports/synthetic/05_embeddings.md`. 575 held-out queries (priority 2022-04 to 2024-12),
2,841 relevant citations, corpus = all earlier-priority families (~5k).

**Zero-shot baselines** (base model picked by recall@10):

| model | recall@1 | recall@5 | recall@10 | recall@50 | MRR |
|---|---|---|---|---|---|
| TF-IDF | 0.007 | 0.034 | 0.057 | 0.192 | 0.110 |
| **all-MiniLM-L6-v2** (selected) | 0.006 | 0.037 | **0.061** | 0.221 | 0.111 |
| PatentSBERTa | 0.008 | 0.030 | 0.059 | 0.183 | 0.103 |
| bert-for-patents | GPU only | | | | |

**Headline: before vs after fine-tuning** (same queries):

| model | recall@1 | recall@5 | recall@10 | recall@50 | MRR |
|---|---|---|---|---|---|
| MiniLM zero-shot | 0.006 | 0.037 | 0.061 | 0.221 | 0.111 |
| `finetuned` (2.7k pairs, 1 epoch) | 0.005 | 0.040 | **0.070** | **0.270** | 0.115 |
| `finetuned_pre2018` (2.4k pairs dated < 2018) | 0.007 | 0.035 | 0.067 | 0.250 | 0.112 |
| topic oracle (true target/modality; reference) | 0.006 | 0.033 | 0.069 | 0.258 | 0.116 |

Fine-tuning lifts recall@10 by +15% relative and recall@50 by +22% relative, on only ~12% of the available
training pairs and one CPU epoch. Neighbour sanity check (truth): the share of top-10 neighbours with the
same true target *and* modality rises from 0.845 (MiniLM) to 0.956 (`finetuned`). Fine-tuning makes the
space topic-pure. Absolute recall is low because, in the synthetic world, citations *within* a topic are
driven by popularity, latent quality and recency, which text cannot see. Even ranking by the true topic only
reaches recall@10 ≈ 0.07, and fine-tuned text retrieval now matches that ceiling.

Runtime (CPU, 8 threads, shared box): TF-IDF 1 s, MiniLM encode of 5.8k families 50 s, PatentSBERTa encode
5 min, fine-tune 9.0 min (`finetuned`, hit the time guard at step 79/83) + 6.7 min (`finetuned_pre2018`),
stage total 23.3 min.

Caveats: on real data, rerun the candidate selection. PatentSBERTa / bert-for-patents may win on real patent
language, which the synthetic templates don't reflect. The CPU sample is small, so the GPU run (all pairs,
3 epochs) is where 6a's real headline number will come from.
