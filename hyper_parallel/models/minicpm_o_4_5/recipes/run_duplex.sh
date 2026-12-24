#!/bin/bash

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>&1

export OUTPUT_DIR=/xxx/output/minicpm_duplex/
export RUN_NAME=minicpm_duplex

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO_ROOT"

python -c "import torch, torch_npu, transformers, hyper_parallel; print('env-ok tf', transformers.__version__, 'hp', hyper_parallel.__file__)" || exit 1

PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    timeout 5400 \
    torchrun --standalone --nnodes=1 --nproc_per_node=8 \
    scripts/train_vl.py \
    hyper_parallel/models/minicpm_o_4_5/recipes/train_duplex_interleaved.yaml \
    > "${OUTPUT_DIR}/${RUN_NAME}.log" 2>&1
echo "TRAIN_EXIT=$?" >> "${OUTPUT_DIR}/${RUN_NAME}.log"
