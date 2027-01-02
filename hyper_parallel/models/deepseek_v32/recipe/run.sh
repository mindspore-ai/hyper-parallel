#!/usr/bin/env bash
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
# Usage: bash run.sh [--single|--distributed] [--full | MODEL_DIR DATA_PATH] [trainer overrides...]
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../../.." && pwd)
FAMILY=deepseek_v32

if [[ "${1:-}" == --single ]]; then
    shift
    nproc="${NPROC_PER_NODE:-1}"
else
    if [[ "${1:-}" == --distributed ]]; then
        shift
    fi
    nproc="${NPROC_PER_NODE:-8}"
fi
case "${nproc}" in
    1) parallel_args=() ;;
    8) parallel_args=(--accelerator.tp_size=2 --accelerator.cp_size=2
                      --accelerator.ep_size=4 --accelerator.loss_parallel=true
                      --fsdp_config.dp_shard_size=2 --fsdp_config.edp_shard_size=2
                      --training.global_batch_size=4) ;;
    *) echo "The launcher requires NPROC_PER_NODE=1 or 8; received ${nproc}" >&2; exit 2 ;;
esac
recipe="${FAMILY}_crop"
source_path=${DEEPSEEK_SOURCE:-}
data_path=${DEEPSEEK_DATA:-}
assets=()
if [[ "${1:-}" == --full ]]; then
    recipe="$FAMILY"
    shift
elif [[ $# -gt 0 && "$1" != --* ]]; then
    # Load a local checkpoint with online text and preserve its model dimensions.
    if [[ $# -lt 2 || -z "$1" || -z "$2" || "$2" == --* ]]; then
        echo "Supply both MODEL_DIR and DATA_PATH for checkpoint training." >&2
        exit 2
    fi
    recipe="$FAMILY"
    source_path=$1
    data_path=$2
    shift 2
    assets+=(--model.load_base_model=true)
fi
if [[ -n "$source_path" ]]; then
    if [[ ! -s "$source_path/config.json" ]]; then
        echo "Missing model config: $source_path/config.json" >&2
        exit 2
    fi
    source_path=$(cd "$source_path" && pwd)
    assets+=("--model.pretrained_model_name_or_path=$source_path"
             "--dataset.model_assets.tokenizer.pretrained_model_name_or_path=$source_path")
fi
OUTPUT_DIR=${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/${recipe}/${nproc}p}
if [[ -n "$data_path" ]]; then
    if [[ ! -f "$data_path" || ! -s "$data_path" ]]; then
        echo "Missing Online JSONL dataset or Parquet file: $data_path" >&2
        exit 2
    fi
    data_path="$(cd "$(dirname "$data_path")" && pwd)/$(basename "$data_path")"
    assets+=("--dataset.data_path=$data_path" --dataset.data_config.config_name=null)
fi
export HCCL_DETERMINISTIC=${HCCL_DETERMINISTIC:-true}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
COMMAND=(torchrun --standalone "--nproc_per_node=${nproc}"
    "${PROJECT_ROOT}/scripts/train_lm.py" "${SCRIPT_DIR}/${recipe}.yaml"
    "${assets[@]}"
    "--checkpoint.checkpoint_dir=${OUTPUT_DIR}/checkpoints"
    "--monitor.output_dir=${OUTPUT_DIR}/metrics"
    "${parallel_args[@]}" "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_DIR}"
"${COMMAND[@]}" 2>&1 | tee "${OUTPUT_DIR}/train.log"
