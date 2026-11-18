#!/usr/bin/env bash
# Box-side runner used for the 2026-11-17 real embed run (vast.ai, 1x A100 80GB). Start it in tmux on the
# box from /workspace/oncopatent:  tmux new-session -d -s embed ./box_run_embed_real.sh
# It writes embed_status.txt ("start ..." then "done rc=N ..."), which collect_and_destroy.sh polls.
set -uo pipefail
cd /workspace/oncopatent
source /venv/main/bin/activate
echo "start $(date -Is)" > embed_status.txt
python -m oncopatent run embed --set project.dataset=real \
  --set embeddings.gpu_sample_families=50000 \
  --set "embeddings.gpu_candidates=[anferico/bert-for-patents]" \
  --set embeddings.epochs=3 --set embeddings.lr=2e-5 --set embeddings.batch_size=64 \
  > embed_gpu_real.log 2>&1
rc=$?
tar czf oncopatent_gpu_outputs_real.tgz artifacts/real/embeddings artifacts/real/embed reports/real embed_gpu_real.log
echo "done rc=$rc $(date -Is)" >> embed_status.txt
