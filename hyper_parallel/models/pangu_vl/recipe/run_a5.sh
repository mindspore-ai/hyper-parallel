#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
case "${1:-}" in
    8) launch=(--standalone) ;;
    64|256) launch=(--nnodes="$(( $1 / 8 ))" --node-rank="${NODE_RANK:?Set NODE_RANK}"
                --master-addr="${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
                --master-port="${MASTER_PORT:-29500}") ;;
    *) echo "Usage: bash run_a5.sh {8|64|256} [--steps N] [--multimodal]" >&2; exit 2 ;;
esac
config="hyper_parallel/models/pangu_vl/recipe/a5_${1}p.yaml"
shift
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
exec python -m torch.distributed.run "${launch[@]}" --nproc-per-node=8 \
    -m hyper_parallel.models.pangu_vl.recipe.a5 --config "$config" "$@"
