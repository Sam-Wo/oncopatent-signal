# Milestone 5 — Citation-trained embeddings

_Generated 2026-11-17 23:59_

Dataset **real**, device **cuda**. Held-out citation retrieval: 21598 query
families (latest 30% of citing families by priority date, 10% sampled,
seed 42; priority 2021-02-03 to 2026-07-14),
120767 relevant citations. Corpus per query = all families with an earlier priority date. No training
pair touches a held-out query (asserted).

## Baselines (zero-shot)
Base model picked by **recall@10**: **sentence-transformers/all-MiniLM-L6-v2**.

| model | recall@1 | recall@5 | recall@10 | recall@50 | mrr |
|---|---|---|---|---|---|
| tfidf | 0.057 | 0.123 | 0.158 | 0.261 | 0.223 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.055 | 0.125 | 0.164 | 0.280 | 0.226 |
| AI-Growth-Lab/PatentSBERTa | 0.052 | 0.114 | 0.148 | 0.240 | 0.209 |
| anferico/bert-for-patents | 0.031 | 0.062 | 0.079 | 0.127 | 0.124 |

## Headline: before vs after fine-tuning (same queries)

| model | recall@1 | recall@5 | recall@10 | recall@50 | mrr |
|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 (zero-shot) | 0.055 | 0.125 | 0.164 | 0.280 | 0.226 |
| finetuned (cutoff none) | 0.062 | 0.146 | 0.195 | 0.335 | 0.260 |
| finetuned_pre2018 (cutoff 2018-01-01) | 0.060 | 0.136 | 0.181 | 0.312 | 0.246 |

Change from fine-tuning (`finetuned` minus zero-shot): recall@1 +0.007, recall@5 +0.021, recall@10 +0.031, recall@50 +0.055, mrr +0.034.

`finetuned_pre*` models only see citations dated before the cutoff, so they are weaker on these
(later) queries. That is the price of being leakage-safe for temporal downstream tasks (GNN backtest, dev model).

## Training runs (wall-clock)

| tag | pairs_used | pairs_available | steps | train_s | wall_clock_s | stopped_early |
|---|---|---|---|---|---|---|
| finetuned | 350404 | 1376324 | 16278 | 2682.800 | 4471.600 | False |
| finetuned_pre2018 | 270563 | 503015 | 12684 | 2095.000 | 3296.200 | False |



Stage wall-clock: 216.6 min.
