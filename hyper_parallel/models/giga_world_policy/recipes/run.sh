#!/usr/bin/env bash
set -euo pipefail
HP_ROOT="${HP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
GWP_ROOT="${GWP_ROOT:?set GWP_ROOT to the giga-world-policy checkout}"
PYTHON="${PYTHON:-python3}"
cd "$HP_ROOT"
export PYTHONPATH="$GWP_ROOT:$GWP_ROOT/third_party/giga-datasets:$GWP_ROOT/third_party/giga-models:$GWP_ROOT/third_party/giga-train:$HP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export GIGA_MODELS_LIGHT_IMPORT=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CPU_AFFINITY_CONF=1 TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p output
export TRAIN_CONFIG="${TRAIN_CONFIG:-hyper_parallel/models/giga_world_policy/recipes/train.yaml}"
printf 'config: %s\npython: %s\n' "$TRAIN_CONFIG" "$PYTHON"
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="${NPROC:-8}" \
  scripts/train_dit.py "$TRAIN_CONFIG" "$@"
