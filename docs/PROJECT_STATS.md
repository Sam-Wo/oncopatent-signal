# Project stats

_Generated 2026-11-08T21:25:59 by `scripts/project_stats.py`. Rerun to refresh._

## At a glance

| | |
|---|---|
| Code (non-blank lines) | 21,694 |
| Tests | 199 |
| Git commits | 3 |
| Real patent publications | 1,949,379 |
| Real oncology patent families | 387,355 |
| Family citation edges | 1,513,346 |
| Families with LLM extraction | 496 (0.1%) |
| Claude Code build time (active / wall) | 5.0 h / 10.33 h |
| Claude Code tokens processed | 182,175,780 |
| BigQuery scanned | 440.5 GB |
| Money billed | $0.00 |

## Code

| Language | Files | Lines | Non-blank |
|---|---:|---:|---:|
| Python | 95 | 19,628 | 16,812 |
| TypeScript | 28 | 3,745 | 3,511 |
| Markdown | 28 | 3,592 | 2,937 |
| CSV (data) | 7 | 2,539 | 1,898 |
| JSON | 5 | 1,438 | 1,438 |
| CSS | 1 | 1,322 | 1,276 |
| YAML | 4 | 352 | 339 |
| Shell | 3 | 57 | 53 |
| JavaScript | 2 | 45 | 42 |
| TOML | 1 | 35 | 28 |
| Notebook | 1 | 25 | 24 |
| JSONL (data) | 1 | 16 | 16 |

Code lines (non-blank) by top-level folder: `src` 12,242, `web` 4,829, `tests` 2,791, `scripts` 1,069, `data` 739, `deploy` 24

## Build effort (Claude Code)

1 session(s), 16 human prompts, 847 model requests from 8 transcript files. Subagents produced 75% of output tokens.

| Model | Requests | Input | Output | Cache read | Cache write |
|---|---:|---:|---:|---:|---:|
| claude-opus-5-5 | 847 | 1,792 | 1,375,605 | 177,615,733 | 3,182,650 |

`/cost` snapshots (pasted from Claude Code, API-equivalent; covered by the subscription):

| Date | Session | API-equivalent USD | Note |
|---|---|---:|---|
| 2026-11-08 | 0151669e (initial build + real-data run) | 81.65 | /cost at ~21:10: 3h50m API time, 10h02m wall; Opus 5.5 $81.43 + Haiku 5.5 $0.22 |

## Data

| | real | synthetic |
|---|---:|---:|
| raw publications | 1,949,379 | 26,497 |
| publications | 1,949,379 | 26,497 |
| families | 387,355 | 5,845 |
| family citation edges | 1,513,346 | 26,799 |
| extractions | 387,355 | 5,845 |
| trials | - | 2,643 |
| patent trial links | - | 2,811 |
| llm cached families | 496 | 0 |

Disk (real): `annotation` 0.4 MB, `cache` 0.41 GB, `processed` 1.72 GB, `raw` 2.25 GB

Disk (synthetic): `annotation` 0.1 MB, `cache` 0.0 MB, `processed` 16.4 MB, `raw` 9.7 MB

## Spend

- Billed: **$0.00** (3 spend-log entries)
- BigQuery scanned: 440.5 GB (sandbox free tier: 1 TB/month)
- LLM extraction calls logged: 496, API-equivalent $0.25 (run on the Claude subscription)

## Pipeline timings (minutes)

- `real_extract_pilot`: extract 53.6
- `real_ingest`: ingest 20.6

## Homelab extraction

- LLM-extracted families cached: 496
- Successful chunks: 0
- Last cron line: ``
