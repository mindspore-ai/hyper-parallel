#!/bin/bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

export WALL_WM_SRC="${WALL_WM_SRC:-/home/s00816710/wall-wm-src}"
export WALL_WM_FAMILY="${WALL_WM_FAMILY:-${PROJECT_ROOT}/hyper_parallel/models/wall_wm}"
export WAN_ROOT="${WAN_ROOT:-/home/s00816710/weights}"
export XDATASET_PATH="${XDATASET_PATH:-/home/s00816710/xDataset}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export WALLX_NPU_PORT=1
export WALLX_DIST_TIMEOUT_MINUTES="${WALLX_DIST_TIMEOUT_MINUTES:-60}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-120}"
export PYTHONPATH="${WALL_WM_SRC}/npu_port:${XDATASET_PATH}:${WALL_WM_SRC}:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_PORT="${MASTER_PORT:-29571}"
OUTPUT_DIR="${PROJECT_ROOT}/output/training_demo/wall_wm"
mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${WAN_ROOT}/Wan-AI/Wan2.2-TI2V-5B" ]]; then
    echo "Wan2.2-TI2V-5B weights not found under ${WAN_ROOT}/Wan-AI" >&2
    exit 1
fi
if [[ ! -d "${XDATASET_PATH}" ]]; then
    echo "xDataset not found: ${XDATASET_PATH}" >&2
    exit 1
fi

# The wall-wm config uses paths relative to its source tree.
cd "${WALL_WM_SRC}"

exec torchrun --standalone \
    --master_addr=127.0.0.1 --master_port="${MASTER_PORT}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    "${SCRIPT_DIR}/train_fsdp.py" \
    --config "${SCRIPT_DIR}/train_fsdp.yaml" \
    "$@" 2>&1 | tee "${OUTPUT_DIR}/run_fsdp.log"
