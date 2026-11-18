# GPU runbook: full-size embeddings (6a) and GNN (6b)

The CPU runs on the dev box train on a sample (`embeddings.cpu_sample_families`, about 2.8k pairs, one
epoch, MiniLM only). This runbook does the real run on one rented GPU: every candidate encoder including
`anferico/bert-for-patents` (340M), all training pairs, and several epochs.

Only stage `embed` really needs the GPU. The GNN (`gnn`) trains in seconds to minutes on CPU and
`docs/gnn.md` explains why it is not a GPU line item. Run it on the box anyway, since the data is
already there.

## 0. Before you rent

1. Finish everything upstream on your own machine: `python -m oncopatent run ingest` (and, for the real
   dataset, extract/link/labels if you want them). The GPU box only needs
   `data/{ds}/processed/families.parquet` and `family_citations.parquet`.
2. Do a CPU smoke run first (`python -m oncopatent run embed`). It catches config/data bugs for free.
3. **Check current rental prices.** They change often and differ a lot between providers (Lambda,
   RunPod, vast.ai, Paperspace, the big clouds). Pick one A100 40/80 GB, or an L40S/A6000/H100. 40 GB is
   enough with bf16 autocast (on by default: `embeddings.amp: true`).
4. Write the start time and hourly price in your spend log (spec §8).

## 1. Environment (on the box)

```bash
# code + data (from your machine)
rsync -avz --exclude .venv --exclude artifacts --exclude 'data/*/raw' --exclude web/node_modules \
  "./oncopatent signal/" gpu:~/oncopatent/
ssh gpu
cd ~/oncopatent
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# CUDA build of torch first (pick the wheel index that matches the driver: `nvidia-smi` -> CUDA version;
# see https://pytorch.org/get-started/locally/). Example for CUDA 12.8:
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt          # torch is already satisfied, the rest is pure Python wheels
pip install -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# optional: pre-fetch weights so the timed run is not network-bound
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2
huggingface-cli download AI-Growth-Lab/PatentSBERTa
huggingface-cli download anferico/bert-for-patents
```

## 2. Config overrides for the full-size run

With `embeddings.device: auto`, the stage detects CUDA and automatically
- adds `embeddings.gpu_candidates` (bert-for-patents) to the zero-shot comparison,
- uses `embeddings.gpu_sample_families` (null = all pairs) instead of `cpu_sample_families`,
- drops the CPU time guard and turns on bf16 autocast.

Recommended overrides (spelled out so the run is self-documenting):

| key | CPU dev | GPU run | why |
|---|---|---|---|
| `embeddings.cpu_sample_families` | 600 | `null` | train on every non-held-out pair |
| `embeddings.gpu_candidates` | – | `[anferico/bert-for-patents]` | 340M patent BERT, GPU only |
| `embeddings.epochs` | 1 | 3 | |
| `embeddings.lr` | 5e-5 | 2e-5 | longer schedule |
| `embeddings.batch_size` | 32 | 64 | more in-batch negatives for MNRL (bert-for-patents: 32 on a 40 GB card) |
| `embeddings.max_seq_length` | 256 | 256 (384 if you add `claims` to `text_fields`) | |
| `gnn.epochs` | 50 | 200 | cheap either way |

## 3. Commands

```bash
DS=real   # or synthetic
nohup python -m oncopatent run embed \
  --set project.dataset=$DS \
  --set embeddings.cpu_sample_families=null \
  --set "embeddings.gpu_candidates=[anferico/bert-for-patents]" \
  --set embeddings.epochs=3 --set embeddings.lr=2e-5 --set embeddings.batch_size=64 \
  > embed_gpu.log 2>&1 &
tail -f embed_gpu.log

python -m oncopatent run gnn --set project.dataset=$DS --set gnn.epochs=200 > gnn_gpu.log 2>&1
```

Or run `bash scripts/gpu/run_gpu.sh` (same commands plus a tarball of the outputs). Use `tmux` so
a dropped SSH session doesn't kill the run.

The stage fine-tunes **two** models: `finetuned` (all citations except the held-out retrieval queries)
and `finetuned_pre{YEAR}` (only citations dated before `min(devmodel.test_from_year, gnn.split_year)`,
which is leakage-safe for the GNN backtest and the dev model). See `docs/embeddings.md`.

## 4. Expected runtime (A100 40 GB, bf16)

Rough guide. Measure on the first epoch and extrapolate from the per-step log lines. For calibration, the
CPU dev box (8 of 16 threads, shared) measured: MiniLM encode of 5.8k families 50 s, PatentSBERTa 5 min,
MiniLM fine-tune ~6.5 s per step of 32 triplets, whole embed stage 23 min, gnn stage 70 s.

| step | MiniLM-L6 (22M) | PatentSBERTa (110M) | bert-for-patents (340M) |
|---|---|---|---|
| encode 100k families (seq 256) | ~1 min | ~3 min | ~8 min |
| fine-tune, per 100k triplets per epoch | ~3 min | ~10 min | ~30 min |

The stage encodes every candidate once (zero-shot), fine-tunes the winner twice and re-encodes everything
twice. Example: a real subset of 150k families with ~1M citation pairs, where bert-for-patents wins.
Uncapped, that is 2 models × 3 epochs × ~5 h ≈ 30 h, which is too expensive for a first run. Cap the pairs
with `--set embeddings.gpu_sample_families=50000` (≈ 250k pairs): ≈ 2 × 3 × 1.2 h ≈ 7 h for
bert-for-patents, ≈ 2–3 h if PatentSBERTa or MiniLM wins. `--set embeddings.temporal_cutoffs=[]` skips
the leakage-safe model and halves fine-tuning time, but then the GNN backtest and the dev model fall back
to `base` features. Synthetic data (5.8k families, 26.8k pairs) takes ≈ 10–20 min end to end on one A100.
The GNN stage takes minutes.

## 5. Cost estimate

`cost ≈ GPU hours × hourly price`. At the time of writing, single-A100 marketplace prices were roughly
low single-digit USD per hour (check today's price, see §0). A capped first run (3–8 h) therefore costs
roughly **$5–30**, well inside the spec §8 budget. Stop the instance as soon as you have copied the
artifacts back, because idle time is billed too.

## 6. Copy the artifacts back

```bash
# on your machine
DS=real
rsync -avz gpu:~/oncopatent/artifacts/$DS/embeddings/ "./artifacts/$DS/embeddings/"   # vectors + ids + meta (all tags)
rsync -avz gpu:~/oncopatent/artifacts/$DS/embed/      "./artifacts/$DS/embed/"        # metrics.json + fine-tuned models
rsync -avz gpu:~/oncopatent/artifacts/$DS/gnn/        "./artifacts/$DS/gnn/"
rsync -avz gpu:~/oncopatent/data/$DS/processed/gnn_forecast.parquet "./data/$DS/processed/"
rsync -avz gpu:~/oncopatent/reports/$DS/              "./reports/$DS/"
# or: scp gpu:~/oncopatent/oncopatent_gpu_outputs_$DS.tgz . && tar xzf oncopatent_gpu_outputs_$DS.tgz
```

The downstream stages (devmodel, landscape, export) then run on CPU as usual and pick the tags up through
`oncopatent.embed.store` (`resolve_tag`, `leakage_safe_tag`).

## Unattended run with automatic teardown (vast.ai)

Used for the real embed run on 2026-11-17 (1x A100 80GB, 4.3 h, $3.82; see `docs/spend_log.csv`).

1. On the box: copy `box_run_embed_real.sh` and `box_failsafe.sh` to `/workspace/oncopatent`, start both in tmux.
2. On the PC (with a `Host gpu` entry in `~/.ssh/config`): `bash scripts/gpu/collect_and_destroy.sh`. It polls
   `embed_status.txt` every 10 min, copies the output tarball to `artifacts/real/gpu_outputs/`, checks the
   sha256 and the expected folders, and only then destroys the instance. On a failed run or copy it only stops it.
3. If the PC watcher is gone, `box_failsafe.sh` stops the instance 90 min after the run ends (storage stays billed).
