#!/usr/bin/env bash
# Box-side fail-safe: if the PC watcher (collect_and_destroy.sh) has not destroyed the instance 90 min after
# the run ends, STOP it (halts GPU billing, keeps the disk and the outputs for later collection).
#   tmux new-session -d -s failsafe ./box_failsafe.sh
# CONTAINER_ID and CONTAINER_API_KEY are set by vast.ai inside every instance (instance-scoped key).
cd /workspace/oncopatent
until grep -q "^done" embed_status.txt 2>/dev/null; do sleep 60; done
sleep 5400
echo "failsafe stop $(date -Is)" >> embed_status.txt
/opt/instance-tools/bin/vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> failsafe.log 2>&1
