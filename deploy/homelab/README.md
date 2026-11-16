# Homelab: scheduled LLM extraction

The full LLM pass over the real corpus (~390k oncology families) is far more than one Claude subscription
usage window. It runs as capped chunks started by cron on the homelab. Every LLM answer is cached under
`data/real/cache/extraction/`, so each chunk skips what is done and continues with the next families.

Subscription limits are shared with your own Claude use (Claude Code, claude.ai). Chunks are sized to stop
well short of the limit, and they run at night.

## Layout on the homelab

```
~/oncopatent-signal/          code (pushed from the dev PC, not a git clone)
  data/real/processed/         families.parquet etc. (copied once from the dev PC)
  data/real/cache/extraction/   LLM answer cache = resume state (keep it!)
  deploy/homelab/.env          CLAUDE_CODE_OAUTH_TOKEN, chunk size (gitignored)
  logs/extract_YYYY-MM-DD.log  one log per day, plus logs/extract_cron.log
```

## One-time setup

1. On a machine where you are logged in to Claude: `claude setup-token`. Put the token in
   `deploy/homelab/.env` (copy `env.example`). It is a subscription token, never an API key.
2. Build the worker image: `docker compose -f deploy/homelab/compose.yml build`
3. Smoke test, one small chunk: `ONCO_CHUNK_CALLS=20 docker compose -f deploy/homelab/compose.yml run --rm -e ONCO_CHUNK_CALLS=20 extract`
4. Schedule it: `crontab -e` and add
   ```
   0 0,3 * * * $HOME/oncopatent-signal/deploy/homelab/cron_extract.sh   # host clock is UTC: 01:00 + 04:00 Zurich
   ```

`cron_extract.sh` takes a lock (never two chunks at once) and logs each run. The container is capped at
12 GB RAM and 4 CPUs so the other services on the box keep their headroom. It exposes no ports.

## Behaviour

- A chunk stops after `ONCO_CHUNK_CALLS` new LLM calls (cache hits are free and do not count).
- If the CLI reports a usage limit anyway, the chunk stops cleanly. Already-cached answers are kept and the
  next scheduled chunk resumes.
- Families the LLM has not reached yet fall back to the rules extractor, so the outputs are always complete.
- Progress: `grep -h "LLM" logs/extract_*.log | tail` and `ls data/real/cache/extraction | wc -l`.

## Trials (`ONCO_STAGE=extract_trials`)

The same worker extracts trial targets for the linker (docs/linking.md §1.5b). Its input is
`data/real/processed/trial_llm_inputs.parquet`, built on the dev PC by a cache-only run of the stage, so the
homelab needs no CT.gov cache. Copy that file over, then schedule with the stage set:
```
0 0,3 * * * ONCO_STAGE=extract_trials $HOME/oncopatent-signal/deploy/homelab/cron_extract.sh
```
Both stages share one lock. Answers land in `data/real/cache/trial_extraction/`. Copy that folder back to the dev
PC and run `extract_trials` there (cache-only) to write `trial_extractions.parquet`, then rerun `link`.
Progress: `ls data/real/cache/trial_extraction | wc -l` (about 71k when done).
