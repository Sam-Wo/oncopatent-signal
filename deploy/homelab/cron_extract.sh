#!/usr/bin/env bash
# Host-side wrapper for cron: one extraction chunk, never two at once, logged per day.
#   crontab -e  ->  0 0,3 * * * $HOME/oncopatent-signal/deploy/homelab/cron_extract.sh
#   trials:         0 0,3 * * * ONCO_STAGE=extract_trials $HOME/oncopatent-signal/deploy/homelab/cron_extract.sh
#   (cron uses the host clock: on a UTC host 0,3 = 01:00 and 04:00 in Zurich in winter)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
STAGE="${ONCO_STAGE:-extract}"
exec 9>/tmp/oncopatent-extract.lock   # one lock for both stages: they share the subscription
flock -n 9 || { echo "[$(date -Is)] $STAGE: previous chunk still running, skipping" >> logs/extract_cron.log; exit 0; }
docker compose -f deploy/homelab/compose.yml run --rm -T -e ONCO_STAGE="$STAGE" extract >> "logs/${STAGE}_$(date +%F).log" 2>&1 \
  && echo "[$(date -Is)] $STAGE chunk ok" >> logs/extract_cron.log \
  || echo "[$(date -Is)] $STAGE chunk exited $?" >> logs/extract_cron.log
