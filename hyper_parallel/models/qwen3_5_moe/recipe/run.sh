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

# Vision-language mode: one conversation per batch row, so the global batch must
# equal the data-parallel world size. Requires real assets; the tiny text
# fallback below cannot serve the vision processor.
if [[ "${1:-}" == --vlm ]]; then
    shift
    if [[ -z "${HP_MODEL_DIR:-}" || -z "${HP_DATA_PATH:-}" ]]; then
        echo "--vlm requires HP_MODEL_DIR and HP_DATA_PATH" >&2
        exit 1
    fi
    nproc="${NPROC_PER_NODE:-1}"
    if [[ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
        # Expose exactly as many dies as ranks unless the caller pinned a list.
        export ASCEND_RT_VISIBLE_DEVICES=$(seq -s, 0 $((nproc - 1)))
    fi
    exec torchrun --standalone --nproc_per_node="$nproc" -m scripts.train_vl \
        "$SCRIPT_DIR/qwen3_5_moe_vlm.yaml" \
        --model.pretrained_model_name_or_path="$HP_MODEL_DIR" \
        --dataset.model_assets.pretrained_model_name_or_path="$HP_MODEL_DIR" \
        --dataset.data_path="$HP_DATA_PATH" \
        --training.global_batch_size="$nproc" --training.micro_batch_size=1 \
        --fsdp_config.dp_shard_size="$nproc" "$@"
fi

# Training requires a checkpoint and a corpus; no assets are generated here.
if [[ -z "${HP_MODEL_DIR:-}" && "$*" != *pretrained_model_name_or_path* ]]; then
    echo "set HP_MODEL_DIR (text checkpoint) and HP_DATA_PATH (jsonl corpus) before launching" >&2
    exit 1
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
    # FSDP=8 with EP=1 by default. global_batch_size=8 is the smallest valid
    # value: it must be a multiple of dp_world_size (8). Expert parallelism is
    # available by overriding --accelerator.ep_size and --fsdp_config.dp_shard_size.
    parallel_args=(--accelerator.ep_size=1 --fsdp_config.dp_shard_size=8
                   --training.global_batch_size=8)
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    examples/training_demo/train_text.py "$SCRIPT_DIR/qwen3_5_moe.yaml" \
    "${parallel_args[@]}" "${asset_args[@]}" "$@"
