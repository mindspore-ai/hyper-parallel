#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

asset_args=()
if [[ -n "${HP_MODEL_DIR:-}" ]]; then
    asset_args+=(--model.pretrained_model_name_or_path="$HP_MODEL_DIR")
fi
if [[ -n "${HP_DATA_PATH:-}" ]]; then
    asset_args+=(--dataset.data_path="$HP_DATA_PATH")
fi

# No checkpoint specified: fall back to the generated tiny job (1 card, 100 steps).
if [[ -z "${HP_MODEL_DIR:-}" && "$*" != *pretrained_model_name_or_path* ]]; then
    tiny_dir="${HP_TINY_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/hyper_parallel/qwen3_5_moe_tiny}"
    "${PYTHON:-python}" "$SCRIPT_DIR/make_tiny_assets.py" --out-dir "$tiny_dir"
    asset_args+=(--model.pretrained_model_name_or_path="$tiny_dir/model")
    if [[ -z "${HP_DATA_PATH:-}" ]]; then
        asset_args+=(--dataset.data_path="$tiny_dir/train.jsonl")
    fi
    if [[ "$*" != *max_steps* && "$*" != *train_iters* ]]; then
        asset_args+=(--training.max_steps=100)
    fi
fi

if [[ "${1:-}" == --single ]]; then
    shift
    nproc="${NPROC_PER_NODE:-1}"
    parallel_args=()
else
    if [[ "${1:-}" == --distributed ]]; then
        shift
    fi
    nproc="${NPROC_PER_NODE:-8}"
    # FSDP=4 x EP=2: routed experts are split per EP group, then sharded
    # across the four expert-data-parallel ranks. global_batch_size=8 is the
    # smallest valid value: it must be a multiple of dp_world_size (8).
    parallel_args=(--accelerator.ep_size=2 --fsdp_config.dp_shard_size=4
                   --training.global_batch_size=8)
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    examples/training_demo/train_text.py "$SCRIPT_DIR/qwen3_5_moe.yaml" \
    "${parallel_args[@]}" "${asset_args[@]}" "$@"
