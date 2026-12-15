#!/usr/bin/env bash
set -euo pipefail

recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$recipe_dir/../../../.."

config="$recipe_dir/kimi_k3_crop.yaml"
overrides=()
case "${1:-}" in
    --single)
        launch=(--standalone --nproc-per-node=1)
        ;;
    --distributed)
        launch=(--standalone --nproc-per-node=8)
        overrides=(--accelerator.tp_size=2 --accelerator.cp_size=2 --accelerator.ep_size=4
                   --accelerator.sequence_parallel=true --model.config_overrides.text_config.moonep=true
                   --fsdp_config.dp_shard_size=4 --fsdp_config.edp_shard_size=2
                   --training.global_batch_size=8 --checkpoint.checkpoint_dir=./outputs/kimi_k3/crop_8p)
        ;;
    --full)
        config="$recipe_dir/kimi_k3.yaml"
        launch=(--nnodes="${NNODES:?Set NNODES}" --nproc-per-node="${NPROC_PER_NODE:-8}"
                --node-rank="${NODE_RANK:?Set NODE_RANK}" --master-addr="${MASTER_ADDR:?Set MASTER_ADDR}"
                --master-port="${MASTER_PORT:-29500}")
        ;;
    *)
        echo "Usage: $0 --single|--distributed|--full [--field=value ...]" >&2
        exit 2
        ;;
esac
shift

export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ -n "${K3_SOURCE:-}" ]]; then
    overrides+=(--model.pretrained_model_name_or_path="$K3_SOURCE"
                --dataset.model_assets.pretrained_model_name_or_path="$K3_SOURCE")
fi
if [[ -n "${K3_DATA:-}" ]]; then
    overrides+=(--dataset.data_path="$K3_DATA")
fi
exec torchrun "${launch[@]}" scripts/train_vl.py "$config" "${overrides[@]}" "$@"
