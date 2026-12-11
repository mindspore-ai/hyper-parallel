#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"
export CPU_AFFINITY_CONF=1 TASK_QUEUE_ENABLE=2
export TRAIN_CONFIG="${TRAIN_CONFIG:-hyper_parallel/models/wall_wm/recipes/train.yaml}"
mkdir -p output
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1

printf 'config: %s\nlog: output/hyper.log\n' "$TRAIN_CONFIG"
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  scripts/train_dit.py "$TRAIN_CONFIG" "$@" \
  > output/hyper.log 2>&1
