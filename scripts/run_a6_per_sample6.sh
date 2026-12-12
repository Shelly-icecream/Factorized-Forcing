#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export NPROC_PER_NODE=7
env_bin=/root/autodl-fs/conda-envs/causal_forcing/bin
export PATH="$env_bin:$PATH"
stamp=$(date +%Y%m%d_%H%M%S)

run_experiment() {
  local config=$1 name=$2
  local logdir="$PWD/logs/$name" output="$PWD/outputs/$name"
  local checkpoint="$logdir/generator_step50.pt"
  local path archive
  for path in "$logdir" "$output"; do
    if [[ -e "$path" ]]; then
      archive="$path.previous.$stamp"
      [[ ! -e "$archive" ]]
      mv -T -- "$path" "$archive"
      printf 'Archived %s to %s\n' "$path" "$archive"
    fi
  done
  printf '\n[%s] Training %s\n' "$(date -Is)" "$name"
  bash scripts/train_factorized_rtx4090.sh --config_path "$config" --logdir "$logdir"
  test -s "$checkpoint"
  printf '\n[%s] Inferring %s\n' "$(date -Is)" "$name"
  "$env_bin/python" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" inference.py \
    --config_path "$config" --checkpoint_path "$checkpoint" \
    --data_path prompts/prompts.txt --num_output_frames 12 \
    --use_ema --no_lora --output_folder "$output"
}

trap 'code=$?; printf "\n[%s] Pipeline exit %s\n" "$(date -Is)" "$code"' EXIT
run_experiment configs/A.yaml A6
run_experiment configs/baseline.yaml per_sample6
