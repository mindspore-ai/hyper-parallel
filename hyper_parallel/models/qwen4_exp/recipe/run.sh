#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

single=false
recipe="qwen4_exp.yaml"
encoder_parallel=false
nproc=""
passthrough=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --single)
            single=true
            shift
            ;;
        --distributed)
            single=false
            shift
            ;;
        --cropped)
            recipe="qwen4_exp_cropped.yaml"
            shift
            ;;
        --encoder-parallel)
            encoder_parallel=true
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
        --nproc-per-node)
            nproc="${2:?--nproc-per-node requires an integer}"
            shift 2
            ;;
        --nproc-per-node=*)
            nproc="${1#*=}"
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: run.sh [--single|--distributed] [options] [--field=value ...]

Options:
  --recipe PATH_OR_NAME     Recipe file; default qwen4_exp.yaml
  --cropped                 Use qwen4_exp_cropped.yaml
  --encoder-parallel        Enable accelerator.encoder_parallel.enabled=true
  --nproc-per-node N        Number of ranks; default 1 for --single, 8 for the cropped
                            recipe, 4 otherwise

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

if [[ -z "$nproc" ]]; then
    if [[ "$single" == true ]]; then
        nproc="${NPROC_PER_NODE:-1}"
    elif [[ "$(basename -- "$recipe")" == "qwen4_exp_cropped.yaml" ]]; then
        nproc="${NPROC_PER_NODE:-8}"
    else
        nproc="${NPROC_PER_NODE:-4}"
    fi
fi

if [[ "$recipe" != */* ]]; then
    recipe="$SCRIPT_DIR/$recipe"
fi
if [[ ! -f "$recipe" ]]; then
    echo "Recipe not found: $recipe" >&2
    exit 2
fi

parallel_args=()
if [[ "$single" == true ]]; then
    parallel_args+=(--accelerator.cp_size=1 --accelerator.ep_size=1
                   --fsdp_config.dp_shard_size=1 --fsdp_config.edp_shard_size=1
                   --accelerator.encoder_parallel.enabled=false)
    if [[ "$encoder_parallel" == true ]]; then
        echo "Encoder parallel requires distributed mode; disabling it for --single" >&2
    fi
elif [[ "$encoder_parallel" == true ]]; then
    parallel_args+=(--accelerator.encoder_parallel.enabled=true)
fi

export HCCL_DETERMINISTIC="${HCCL_DETERMINISTIC:-true}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

overrides=()
model_dir="${QWEN4_EXP_MODEL_DIR:-${MODEL_DIR:-}}"
if [[ -n "$model_dir" ]]; then
    overrides+=(--model.pretrained_model_name_or_path="$model_dir"
                --dataset.model_assets.pretrained_model_name_or_path="$model_dir")
fi
data_path="${QWEN4_EXP_DATA:-${DATA:-}}"
if [[ -n "$data_path" ]]; then
    overrides+=(--dataset.data_path="$data_path")
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    scripts/train_vl.py "$recipe" "${parallel_args[@]}" "${overrides[@]}" "${passthrough[@]}"
