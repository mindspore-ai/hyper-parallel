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
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

mode="distributed"
nproc="${NPROC_PER_NODE:-4}"
recipe="qwen4_exp.yaml"
task="auto"
encoder_parallel=false
model_dir="${QWEN4_EXP_MODEL_DIR:-${MODEL_DIR:-}}"
data_path="${QWEN4_EXP_DATA:-${DATA:-}}"
passthrough=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --single)
            mode="single"
            nproc="${NPROC_PER_NODE:-1}"
            shift
            ;;
        --distributed)
            mode="distributed"
            nproc="${NPROC_PER_NODE:-4}"
            shift
            ;;
        --recipe)
            recipe="${2:?--recipe requires a YAML path or file name}"
            shift 2
            ;;
        --recipe=*)
            recipe="${1#*=}"
            shift
            ;;
        --cropped)
            recipe="qwen4_exp_cropped.yaml"
            shift
            ;;
        --task)
            task="${2:?--task requires auto, multimodal or text}"
            shift 2
            ;;
        --task=*)
            task="${1#*=}"
            shift
            ;;
        --encoder-parallel)
            encoder_parallel=true
            shift
            ;;
        --nproc-per-node)
            nproc="${2:?--nproc-per-node requires an integer}"
            shift 2
            ;;
        --nproc-per-node=*)
            nproc="${1#*=}"
            shift
            ;;
        --model-dir)
            model_dir="${2:?--model-dir requires a path}"
            shift 2
            ;;
        --model-dir=*)
            model_dir="${1#*=}"
            shift
            ;;
        --data)
            data_path="${2:?--data requires a path}"
            shift 2
            ;;
        --data=*)
            data_path="${1#*=}"
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: run.sh [--single|--distributed] [options] [--field=value ...]

Options:
  --recipe PATH_OR_NAME     Recipe file; default qwen4_exp.yaml
  --task auto|multimodal|text
                            Trainer selection; auto infers text recipes
  --encoder-parallel        Enable accelerator.encoder_parallel.enabled=true
  --nproc-per-node N        Number of ranks; default 1 for --single, 4 for --distributed
  --model-dir PATH          Override model.pretrained_model_name_or_path
  --data PATH               Override dataset.data_path

Environment:
  QWEN4_EXP_MODEL_DIR / MODEL_DIR
  QWEN4_EXP_DATA / DATA
  NPROC_PER_NODE
EOF
            exit 0
            ;;
        *)
            passthrough+=("$1")
            shift
            ;;
    esac
done

if [[ "$recipe" != */* ]]; then
    recipe="$SCRIPT_DIR/$recipe"
fi
if [[ ! -f "$recipe" ]]; then
    echo "Recipe not found: $recipe" >&2
    exit 2
fi

if [[ "$task" == "auto" ]]; then
    if [[ "$(basename "$recipe")" == *text* ]]; then
        task="text"
    else
        task="multimodal"
    fi
fi

if [[ "$task" != "multimodal" && "$task" != "text" ]]; then
    echo "--task must be auto, multimodal or text" >&2
    exit 2
fi

parallel_args=()
if [[ "$mode" == "single" ]]; then
    parallel_args+=(--accelerator.cp_size=1 --accelerator.ep_size=1
                   --fsdp_config.dp_shard_size=1 --fsdp_config.edp_shard_size=1)
    if [[ "$task" == "multimodal" ]]; then
        parallel_args+=(--accelerator.encoder_parallel.enabled=false)
    fi
    if [[ "$encoder_parallel" == true ]]; then
        echo "Encoder parallel requires distributed mode; disabling it for --single" >&2
    fi
elif [[ "$encoder_parallel" == true ]]; then
    if [[ "$task" != "multimodal" ]]; then
        echo "--encoder-parallel is only valid for multimodal recipes" >&2
        exit 2
    fi
    parallel_args+=(--accelerator.encoder_parallel.enabled=true)
fi

export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

overrides=()
if [[ -n "$model_dir" ]]; then
    overrides+=(--model.pretrained_model_name_or_path="$model_dir")
    if [[ "$task" == "text" ]]; then
        overrides+=(--dataset.model_assets.tokenizer.pretrained_model_name_or_path="$model_dir")
    else
        overrides+=(--dataset.model_assets.pretrained_model_name_or_path="$model_dir")
    fi
fi
if [[ -n "$data_path" ]]; then
    overrides+=(--dataset.data_path="$data_path")
fi

if [[ "$task" == "text" ]]; then
    entry=scripts/train_lm.py
else
    entry=scripts/train_vl.py
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    "$entry" "$recipe" "${parallel_args[@]}" "${overrides[@]}" "${passthrough[@]}"
