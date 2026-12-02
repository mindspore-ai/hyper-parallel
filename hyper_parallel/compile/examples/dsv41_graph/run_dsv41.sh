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

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DSV41_CALLER_DIR="$PWD"
cann_env="${CANN_ENV_SCRIPT:-/data/cann/set_env.sh}"
if [[ "${1:-}" != "--help" && "${1:-}" != "-h" ]]; then
    if [[ ! -r "$cann_env" ]]; then
        printf 'Cannot read CANN environment script: %s\nSet CANN_ENV_SCRIPT to the compatible CANN set_env.sh.\n' \
            "$cann_env" >&2
        exit 1
    fi

    # The container can already have an older toolkit on these search paths.
    for key in LD_LIBRARY_PATH PYTHONPATH PATH CMAKE_PREFIX_PATH; do
        filtered="$(printf '%s' "${!key-}" | tr ':' '\n' |
            awk 'NF && $0 !~ "^/usr/local/Ascend/(cann|ascend-toolkit)" && $0 !~ "^/data/cann(/|$)"' |
            paste -sd:)"
        export "$key=$filtered"
    done
    unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_TOOLKIT_LATEST_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH
    # CANN's env script reads variables that may be unset on a fresh shell.
    set +u
    source "$cann_env"
    set -u
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-HOST}"
export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-600}"

cd "$script_dir/../../../.."
exec python -m hyper_parallel.compile.examples.dsv41_graph.launch_dsv41 "$@"
