#!/bin/sh
# One capped chunk of LLM extraction (runs inside the worker container).
# Already-extracted families come from the on-disk cache, so each run continues where the last one stopped.
set -eu
: "${CLAUDE_CODE_OAUTH_TOKEN:?set CLAUDE_CODE_OAUTH_TOKEN in deploy/homelab/.env (claude setup-token)}"
CHUNK="${ONCO_CHUNK_CALLS:-10000}"
MODE="${ONCO_EXTRACT_MODE:-llm}"   # llm | hybrid
CONC="${ONCO_CONCURRENCY:-5}"      # parallel claude -p processes
echo "[$(date -Is)] extract chunk: mode=$MODE max_calls=$CHUNK concurrency=$CONC"
exec python -m oncopatent run extract \
  --set project.dataset=real \
  --set extract.extractor="$MODE" \
  --set extract.allow_full_run=true \
  --set extract.llm.max_new_per_run="$CHUNK" \
  --set extract.llm.claude_code.max_concurrency="$CONC"
