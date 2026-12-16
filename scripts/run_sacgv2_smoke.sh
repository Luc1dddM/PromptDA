#!/usr/bin/env bash
# Small real-data training/validation smoke test; override settings via environment.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-scannetpp}"
DATA_ROOT="${DATA_ROOT:-/media/naeem/4TB/datasets/scannetpp_ours}"
ENCODER="${ENCODER:-vitl}"
RUN_NAME="${RUN_NAME:-sacgv2_smoke_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./checkpoints/sacgv2_smoke_runs}"
extra=()
if [[ -n "${PROMPTDA_CKPT:-}" ]]; then
  extra+=(--promptda_ckpt "$PROMPTDA_CKPT")
fi
printf 'Run: %s\nOutput root: %s\n' "$RUN_NAME" "$OUTPUT_ROOT"
"$PYTHON_BIN" training/train_sacg.py \
  --refiner sacgv2 --dataset "$DATASET" --data_root "$DATA_ROOT" \
  --encoder "$ENCODER" --run_name "$RUN_NAME" --checkpoint_dir "$OUTPUT_ROOT" \
  --max_samples 4 --max_val_samples 2 --num_iter 2 --eval_freq 2 --log_freq 1 \
  --batch_size 1 --num_workers 0 --use_wandb False --num_visuals 0 \
  "${extra[@]}" "$@"
