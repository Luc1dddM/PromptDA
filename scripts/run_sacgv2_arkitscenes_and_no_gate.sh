#!/usr/bin/env bash
# Full ARKitScenes runs: gated SACGv2 for all seeds, then no-gate ablation.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-/home/naeem/clear/envs/env_promptda/bin/python}"
DATA_ROOT="${DATA_ROOT:-/media/naeem/T7/ArKitScene/ARKitScenes-main/data/upsampling}"
[[ -d "$DATA_ROOT/Training" && -d "$DATA_ROOT/Validation" ]] || { echo "ARKitScenes dataset unavailable: $DATA_ROOT" >&2; exit 1; }
for variant in gated no_gate; do
  for seed in 10 26 42; do
    run_name="sacgv2_arkitscenes_${variant}_fair_v1"
    checkpoint_dir="checkpoints/sacgv2_runs/${run_name}_vitl_legacy_${seed}_sacgv2"
    results_dir="results/${run_name}_seed_${seed}_compare"
    if [[ -e "$checkpoint_dir" || -e "$results_dir" ]]; then
      echo "Output exists, refusing to overwrite: $checkpoint_dir or $results_dir" >&2; exit 1
    fi
  done
done
for variant in gated no_gate; do
  for seed in 10 26 42; do
    run_name="sacgv2_arkitscenes_${variant}_fair_v1"
    checkpoint_dir="checkpoints/sacgv2_runs/${run_name}_vitl_legacy_${seed}_sacgv2"
    results_dir="results/${run_name}_seed_${seed}_compare"
    gate=True
    [[ "$variant" == no_gate ]] && gate=False
    echo "Starting $variant seed $seed at $(date -Is)"
    "$PYTHON_BIN" -u training/train_sacg.py \
      --refiner sacgv2 --dataset arkitscenes --data_root "$DATA_ROOT" \
      --encoder vitl --dpt_variant legacy --seed "$seed" --data_seed "$seed" \
      --image_height 756 --image_width 1008 --batch_size 2 --num_workers 4 \
      --lr_sacg 0.0001 --weight_decay 0.0001 --num_iter 10000 --eval_freq 1000 \
      --save_freq 5000 --visual_freq 5000 --v2_gated "$gate" \
      --run_name "$run_name" --checkpoint_dir ./checkpoints/sacgv2_runs --use_wandb False
    "$PYTHON_BIN" -u compare_inference.py \
      --refiner sacgv2 --dataset arkitscenes --data_root "$DATA_ROOT" --encoder vitl \
      --dpt_variant legacy --split val --seed "$seed" --data_seed "$seed" \
      --batch_size 1 --num_workers 4 --sacg_ckpt "$checkpoint_dir/best.pth" \
      --output_dir "$results_dir" --save_visuals
    echo "Finished $variant seed $seed at $(date -Is)"
  done
done
