#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /root/miniconda3/etc/profile.d/conda.sh
env_path=/root/autodl-fs/conda-envs/causal_forcing
conda activate "$env_path"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export NPROC_PER_NODE=7
run_id=$(date +%Y%m%d_%H%M%S)
run_dir="$PWD/logs/per_sample_timestep_ema_$run_id"
output_dir="$PWD/outputs/per_sample_timestep_ema_$run_id"
mkdir -- "$run_dir"

for method in per_sample timestep_ema; do
    config="configs/$method.yaml"
    if [[ $method == per_sample ]]; then
        config=configs/baseline.yaml
    fi
    logdir="$run_dir/$method"

    printf '\n[%s] Training\n' "$method"
    bash scripts/train_factorized_rtx4090.sh \
        --config_path "$config" \
        --logdir "$logdir"

    shopt -s nullglob
    checkpoints=("$logdir"/generator_step*.pt)
    shopt -u nullglob
    if (( ${#checkpoints[@]} != 1 )); then
        printf 'Expected one exported generator checkpoint in %s, found %s\n' \
            "$logdir" "${#checkpoints[@]}" >&2
        exit 1
    fi

    printf '\n[%s] Inference using %s\n' "$method" "${checkpoints[0]}"
    "$env_path/bin/python" -m torch.distributed.run \
        --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" inference.py \
        --config_path "$config" \
        --checkpoint_path "${checkpoints[0]}" \
        --data_path prompts/prompts.txt \
        --num_output_frames 12 \
        --no_lora \
        --output_folder "$output_dir/$method"
done

printf '\nTraining logs: %s\nVideos: %s\n' "$run_dir" "$output_dir"
