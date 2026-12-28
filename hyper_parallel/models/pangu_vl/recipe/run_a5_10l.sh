#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../../.."
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
exec python -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m hyper_parallel.models.pangu_vl.recipe.parallel \
    --ten --fsdp --cp 8 --ep 8 --embedding-tp 8 --sink-fa "$@"
