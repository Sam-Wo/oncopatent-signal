#!/usr/bin/env bash
# PC-side watcher for a rented Vast.ai box (ssh host "gpu"): wait for the embed run to finish, copy the
# output tarball back, verify it (sha256 + tar listing + expected folders), and only then DESTROY the
# instance. On a failed run or a failed copy the instance is only STOPPED (GPU billing halts, the disk and
# the outputs stay for inspection). The box itself runs box_failsafe.sh, which stops it 90 min after the run
# if nothing else did.
#   bash scripts/gpu/collect_and_destroy.sh   (keep the PC awake while it runs)
set -uo pipefail
cd "$(dirname "$0")/../.."
REMOTE=/workspace/oncopatent
TGZ=oncopatent_gpu_outputs_real.tgz
DEST=artifacts/real/gpu_outputs
LOG=logs/gpu_watch.log
mkdir -p "$DEST" logs
say() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }
rsh() { timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=30 gpu "$@" 2>/dev/null; }
vast() { rsh "/opt/instance-tools/bin/vastai $1 instance \$CONTAINER_ID --api-key \$CONTAINER_API_KEY"; }

say "watching $REMOTE/embed_status.txt"
fails=0
while true; do
  st=$(rsh "cat $REMOTE/embed_status.txt") && fails=0 || fails=$((fails + 1))
  if grep -q "^done" <<<"$st"; then break; fi
  if [ "$fails" -ge 6 ]; then say "box unreachable for 1 h - giving up (box_failsafe.sh on the box stops it)"; exit 2; fi
  sleep 600
done
rc=$(grep -o "^done rc=[0-9]*" <<<"$st" | cut -d= -f2)
say "run finished, rc=$rc"

ok=0
for attempt in 1 2 3; do
  timeout 1800 scp -q -o BatchMode=yes gpu:"$REMOTE/$TGZ" "$DEST/$TGZ" || { say "scp attempt $attempt failed"; sleep 60; continue; }
  remote_sum=$(rsh "sha256sum $REMOTE/$TGZ" | cut -d' ' -f1)
  local_sum=$(sha256sum "$DEST/$TGZ" | cut -d' ' -f1)
  listing=$(tar --force-local -tzf "$DEST/$TGZ" 2>/dev/null)
  if [ -n "$remote_sum" ] && [ "$remote_sum" = "$local_sum" ] && grep -q "^artifacts/real/embeddings/" <<<"$listing" \
     && grep -q "^artifacts/real/embed/metrics.json" <<<"$listing"; then ok=1; break; fi
  say "verification failed (attempt $attempt): remote=$remote_sum local=$local_sum"
done

if [ "$rc" = "0" ] && [ "$ok" = "1" ]; then
  say "outputs verified ($(du -h "$DEST/$TGZ" | cut -f1), sha256 $local_sum) - destroying the instance"
  if vast destroy; then say "instance destroyed"; exit 0; fi
  # the container may die before the API reply reaches us: unreachable afterwards = gone
  sleep 90
  if ! rsh true; then say "instance unreachable after destroy - treated as destroyed (check the console)"; exit 0; fi
  say "destroy failed - stopping instead"
else
  say "run rc=$rc, copy verified=$ok - stopping (not destroying) so the disk can be inspected"
fi
if vast stop; then say "instance stopped (storage still billed until destroyed in the console)"; else say "STOP FAILED - stop it in the console"; fi
exit 1
