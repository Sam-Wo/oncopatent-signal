#!/usr/bin/env bash
# Full-size embed (6a) + GNN (6b) run on a rented CUDA box. See scripts/gpu/README.md.
#   DS=real EPOCHS=3 SAMPLE=null bash scripts/gpu/run_gpu.sh
set -euo pipefail

DS="${DS:-real}"
EPOCHS="${EPOCHS:-3}"
BATCH="${BATCH:-64}"
SAMPLE="${SAMPLE:-null}"          # embeddings.gpu_sample_families (null = all pairs)
cd "$(dirname "$0")/../.."

nvidia-smi
python -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', ok); sys.exit(0 if ok else 1)"
test -f "data/$DS/processed/families.parquet" || { echo "missing data/$DS/processed/families.parquet"; exit 1; }

start=$(date +%s)
python -m oncopatent run embed \
  --set project.dataset="$DS" \
  --set embeddings.device=cuda \
  --set embeddings.cpu_sample_families=null \
  --set embeddings.gpu_sample_families="$SAMPLE" \
  --set "embeddings.gpu_candidates=[anferico/bert-for-patents]" \
  --set embeddings.epochs="$EPOCHS" --set embeddings.lr=2e-5 --set embeddings.batch_size="$BATCH" \
  2>&1 | tee "embed_gpu_$DS.log"
mid=$(date +%s)
python -m oncopatent run gnn --set project.dataset="$DS" --set gnn.epochs=200 2>&1 | tee "gnn_gpu_$DS.log"
end=$(date +%s)
echo "embed: $(( (mid - start) / 60 )) min, gnn: $(( (end - mid) / 60 )) min" | tee -a "embed_gpu_$DS.log"

tar czf "oncopatent_gpu_outputs_$DS.tgz" \
  "artifacts/$DS/embeddings" "artifacts/$DS/embed" "artifacts/$DS/gnn" \
  "data/$DS/processed/gnn_forecast.parquet" "reports/$DS" "embed_gpu_$DS.log" "gnn_gpu_$DS.log"
echo "done -> oncopatent_gpu_outputs_$DS.tgz (copy it back, then STOP the instance)"
