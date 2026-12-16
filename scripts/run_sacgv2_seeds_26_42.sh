#!/usr/bin/env bash
# Sequential ScanNet++ SACGv2 runs matched to the existing per-seed baselines.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-/home/naeem/clear/envs/env_promptda/bin/python}"
CURRENT_COMPARE_PID="${CURRENT_COMPARE_PID:-1516621}"
seed10_results="results/sacgv2_scannetpp_fair_v1_seed_10_compare/comparison_results.json"
if [[ -e /proc/$CURRENT_COMPARE_PID ]]; then
  if ! tr '\0' ' ' < "/proc/$CURRENT_COMPARE_PID/cmdline" | grep -Fq 'compare_inference.py'; then
    echo "PID $CURRENT_COMPARE_PID is not the expected comparison; refusing to wait." >&2
    exit 1
  fi
  echo "Waiting for seed-10 comparison PID $CURRENT_COMPARE_PID"
  while kill -0 "$CURRENT_COMPARE_PID" 2>/dev/null; do sleep 30; done
fi
if [[ ! -s "$seed10_results" ]]; then
  echo "Seed-10 comparison did not produce $seed10_results; stopping queue." >&2
  exit 1
fi
for seed in 26 42; do
  run="sacgv2_scannetpp_fair_v1_vitl_legacy_${seed}_sacgv2"
  checkpoint_dir="checkpoints/sacgv2_runs/$run"
  results_dir="results/sacgv2_scannetpp_fair_v1_seed_${seed}_compare"
  if [[ -e "$checkpoint_dir" || -e "$results_dir" ]]; then
    echo "Output already exists for seed $seed; refusing to overwrite." >&2
    exit 1
  fi
  echo "Starting seed $seed at $(date -Is)"
  "$PYTHON_BIN" training/train_sacg.py \
    --refiner sacgv2 --dataset scannetpp --data_root /media/naeem/4TB/datasets/scannetpp_ours \
    --encoder vitl --dpt_variant legacy --image_height 756 --image_width 1008 --depth_scale 1000 \
    --max_samples 20000 --max_val_samples 2000 --seed "$seed" --data_seed "$seed" \
    --batch_size 2 --num_workers 4 --lr_sacg 0.0001 --weight_decay 0.0001 --num_iter 10000 \
    --eval_freq 2000 --save_freq 5000 --visual_freq 5000 --run_name sacgv2_scannetpp_fair_v1 \
    --checkpoint_dir ./checkpoints/sacgv2_runs --use_wandb False
  "$PYTHON_BIN" compare_inference.py \
    --refiner sacgv2 --dataset scannetpp --data_root /media/naeem/4TB/datasets/scannetpp_ours \
    --encoder vitl --dpt_variant legacy --split val --max_samples 2000 --seed "$seed" --data_seed "$seed" \
    --batch_size 1 --num_workers 4 --sacg_ckpt "$checkpoint_dir/best.pth" --output_dir "$results_dir" --save_visuals
  echo "Finished seed $seed at $(date -Is)"
done
