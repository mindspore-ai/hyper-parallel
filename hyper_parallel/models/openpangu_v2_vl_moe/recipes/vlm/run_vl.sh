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

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../../../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
OUTPUT_DIR=${OUTPUT_DIR:-"${PROJECT_ROOT}/output/training_demo/openpangu_vl/run-$(date +%Y%m%d-%H%M%S)"}

cd "${PROJECT_ROOT}"
VENDOR_DIR=""
for candidate in "${OMNI_VENDOR_PATH:-}" \
    "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/../vendors/omni_training_custom_ops" \
    /usr/local/Ascend/ascend-toolkit/vendors/omni_training_custom_ops; do
    if [[ -n "${candidate}" && -f "${candidate}/op_api/lib/libcust_opapi.so" ]]; then
        VENDOR_DIR=$(cd "${candidate}" && pwd)
        break
    fi
done
if [[ -z "${VENDOR_DIR}" ]]; then
    echo "Omni CANN vendor library is missing; set OMNI_VENDOR_PATH to its installation directory." >&2
    exit 1
fi
export ASCEND_CUSTOM_OPP_PATH="${VENDOR_DIR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="${VENDOR_DIR}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

"${PYTHON_BIN}" - "${PROJECT_ROOT}" <<'PY'
from pathlib import Path
import sys

import torch
import torch_npu
import transformers
import hyper_parallel
import omni_training_custom_ops
from hyper_parallel.models.openpangu_v2_vl_moe.video_data import prepare_small_video_data

if not transformers.__version__.startswith("5.11."):
    raise RuntimeError("This example requires Transformers 5.11.x in the selected Python environment")
if not torch.npu.is_available():
    raise RuntimeError("This example requires an available Ascend NPU")
if not Path(hyper_parallel.__file__).resolve().is_relative_to(Path.cwd()):
    raise RuntimeError("Run pip install -e . so hyper_parallel imports this checkout")
print(f"Python dependencies ready: torch={torch.__version__}, transformers={transformers.__version__}")
prepare_small_video_data(str(Path(sys.argv[1]) / "output/training_demo/openpangu_vl/data"))
PY

mkdir -p "${OUTPUT_DIR}"
export HYPER_PARALLEL_MODEL_INTEGRATION_OUTPUT_DIR="${OUTPUT_DIR}/model_integration"
"${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE}" \
    --module scripts.train_vl "${SCRIPT_DIR}/train_vl.yaml" "$@" \
    2>&1 | tee "${OUTPUT_DIR}/train.log"
