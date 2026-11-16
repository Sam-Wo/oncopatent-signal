#!/bin/sh
# One capped chunk of LLM extraction (runs inside the worker container).
# Already-extracted items come from the on-disk cache, so each run continues where the last one stopped.
#   ONCO_STAGE=extract         patent families (data/real/processed/families.parquet)
#   ONCO_STAGE=extract_trials  CT.gov trials (data/real/processed/trial_llm_inputs.parquet, built on the dev PC)
set -eu
: "${CLAUDE_CODE_OAUTH_TOKEN:?set CLAUDE_CODE_OAUTH_TOKEN in deploy/homelab/.env (claude setup-token)}"
STAGE="${ONCO_STAGE:-extract}"
CHUNK="${ONCO_CHUNK_CALLS:-10000}"
MODE="${ONCO_EXTRACT_MODE:-llm}"   # llm | hybrid (patents only)
CONC="${ONCO_CONCURRENCY:-5}"      # parallel claude -p processes
echo "[$(date -Is)] $STAGE chunk: mode=$MODE max_calls=$CHUNK concurrency=$CONC"
case "$STAGE" in
  extract)
    exec python -m oncopatent run extract \
      --set project.dataset=real \
      --set extract.extractor="$MODE" \
      --set extract.allow_full_run=true \
      --set extract.llm.max_new_per_run="$CHUNK" \
      --set extract.llm.claude_code.max_concurrency="$CONC" ;;
  extract_trials)
    exec python -m oncopatent run extract_trials \
      --set project.dataset=real \
      --set extract.trials.extractor=llm \
      --set extract.trials.max_new_per_run="$CHUNK" \
      --set extract.llm.claude_code.max_concurrency="$CONC" ;;
  *)
    echo "unknown ONCO_STAGE=$STAGE (extract | extract_trials)" >&2; exit 2 ;;
esac
