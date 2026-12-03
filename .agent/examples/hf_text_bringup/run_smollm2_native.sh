#!/bin/bash
# Single-card full-depth SmolLM2 training. Activate the Python environment first.
# Usage: bash run_smollm2_native.sh MODEL_DIR DATA_JSONL TRAIN_ITERS [trainer overrides...]
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
MODEL_DIR=$1
DATA_JSONL=$2
TRAIN_ITERS=$3
shift 3
source "${CANN_SETENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export PYTHONPATH="${EXTRA_PYTHONPATH:+${EXTRA_PYTHONPATH}:}${PROJECT_ROOT}/.agent/examples:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HCCL_DETERMINISTIC=true
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
cd "${PROJECT_ROOT}"
exec "${PYTHON_BIN:-python}" -m torch.distributed.run \
    --standalone --nproc-per-node=1 \
    --module examples.training_demo.train_text "${SCRIPT_DIR}/smollm2_native.yaml" \
    --model.config_path="${MODEL_DIR}" \
    --dataset.model_assets.tokenizer.pretrained_model_name_or_path="${MODEL_DIR}" \
    --dataset.data_path="${DATA_JSONL}" \
    --training.train_iters="${TRAIN_ITERS}" "$@"
