# Milestone 5 — Citation-trained embeddings

_Generated 2026-11-08 12:36_

Dataset **synthetic**, device **cpu**. Held-out citation retrieval: 575 query
families (latest 30% of citing families by priority date, 10% sampled,
seed 42; priority 2022-04-18 to 2024-12-29),
2841 relevant citations. Corpus per query = all families with an earlier priority date. No training
pair touches a held-out query (asserted).

## Baselines (zero-shot)
Base model picked by **recall@10**: **sentence-transformers/all-MiniLM-L6-v2**.

| model | recall@1 | recall@5 | recall@10 | recall@50 | mrr |
|---|---|---|---|---|---|
| tfidf | 0.007 | 0.034 | 0.057 | 0.192 | 0.110 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.006 | 0.037 | 0.061 | 0.221 | 0.111 |
| AI-Growth-Lab/PatentSBERTa | 0.008 | 0.030 | 0.059 | 0.183 | 0.103 |

## Headline: before vs after fine-tuning (same queries)

| model | recall@1 | recall@5 | recall@10 | recall@50 | mrr |
|---|---|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 (zero-shot) | 0.006 | 0.037 | 0.061 | 0.221 | 0.111 |
| finetuned (cutoff none) | 0.006 | 0.040 | 0.072 | 0.269 | 0.116 |
| finetuned_pre2018 (cutoff 2018-01-01) | 0.007 | 0.036 | 0.071 | 0.253 | 0.116 |

Change from fine-tuning (`finetuned` minus zero-shot): recall@1 -0.000, recall@5 +0.003, recall@10 +0.012, recall@50 +0.048, mrr +0.005.

`finetuned_pre*` models only see citations dated before the cutoff, so they are weaker on these
(later) queries. That is the price of being leakage-safe for temporal downstream tasks (GNN backtest, dev model).

## Training runs (wall-clock)

| tag | pairs_used | pairs_available | steps | train_s | wall_clock_s | stopped_early |
|---|---|---|---|---|---|---|
| finetuned | 2719 | 23667 | 86 | 437.200 | 483.800 | False |
| finetuned_pre2018 | 2415 | 6952 | 83 | 352.200 | 398.900 | False |

## Sanity check against synthetic truth

Share of (query, top-10 neighbour) pairs whose true targets overlap / whose true modality matches. The last row is the same rate for the queries' actual citations.

| neighbours from | share_target | same_modality | target_and_modality |
|---|---|---|---|
| tfidf | 0.856 | 0.967 | 0.826 |
| sentence-transformers/all-MiniLM-L6-v2 | 0.865 | 0.976 | 0.845 |
| finetuned | 0.965 | 0.990 | 0.957 |
| finetuned_pre2018 | 0.936 | 0.997 | 0.935 |
| true_citations (reference) | 0.534 | 0.737 | 0.449 |

**Topic-oracle reference** (ranks each query's corpus by the *true* target/modality, random within ties; synthetic only): recall@1 0.006, recall@5 0.033, recall@10 0.069, recall@50 0.258, mrr 0.116. Within a topic the synthetic citations follow popularity, latent quality and recency, which text cannot see, so topic similarity alone tops out near this level. Fine-tuned recall at large k can exceed it because citation training also picks up weaker cues correlated with being cited.

Stage wall-clock: 20.2 min.
