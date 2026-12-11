#!/usr/bin/env bash
# Four-NPU comparison using existing local installations and complete model weights.
set -euo pipefail
comparison_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
hyper_root="$(cd "$comparison_dir/../../.." && pwd)"
reference_root="${REFERENCE_ROOT:-/home/ma-user/work/l00603389/shishupei/wall-wm}"
reference_python="${REFERENCE_PYTHON:-$reference_root/.venv-npu/bin/python}"
hyper_python="${HYPER_PYTHON:-/cache/l00603389-wall-wm/hp-env/bin/python}"
assets="${1:?Usage: bash run.sh /absolute/path/to/fresh/prepared/assets}"
[[ "$assets" = /* ]] || { echo 'Use an absolute assets path.' >&2; exit 2; }
for file in common.json common.safetensors reference.yaml hyper.yaml; do
  [[ -f "$assets/$file" ]] || { echo "Missing $assets/$file" >&2; exit 2; }
done
for engine in reference hyper; do
  [[ ! -e "$assets/$engine.log" && ! -e "$assets/$engine" ]] || {
    echo "Existing $engine evidence found. Use a fresh assets directory." >&2; exit 2;
  }
done
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export HCCL_DETERMINISTIC=true PYTHONHASHSEED=42
export CLOSE_MATMUL_K_SHIFT=1 FLASH_ATTENTION_DETERMINISTIC=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONUNBUFFERED=1 WANDB_MODE=disabled HCCL_CONNECT_TIMEOUT=120

"$reference_python" "$comparison_dir/record_environment.py" "$reference_root" "$assets/reference-environment.json"
"$hyper_python" "$comparison_dir/record_environment.py" "$hyper_root" "$assets/hyper-environment.json"

run_engine() {
  local engine="$1" status=0
  if [[ "$engine" = reference ]]; then
    (cd "$reference_root" && WALLX_NPU_PORT=1 \
      PYTHONPATH="$reference_root/npu_port:${XDATASET_PATH:-$reference_root/../xDataset}:$reference_root" \
      "$reference_python" -m torch.distributed.run --standalone --nproc_per_node=4 \
      "$comparison_dir/worker.py" --engine reference --assets "$assets" \
      --output "$assets/reference" --config "$assets/reference.yaml") \
      > "$assets/reference.log" 2>&1 || status=$?
  else
    (cd "$hyper_root" && env -u PYTHONPATH -u WALLX_NPU_PORT "$hyper_python" \
      -m torch.distributed.run --standalone --nproc_per_node=4 \
      "$comparison_dir/worker.py" --engine hyper --assets "$assets" \
      --output "$assets/hyper" --config "$assets/hyper.yaml") \
      > "$assets/hyper.log" 2>&1 || status=$?
  fi
  printf '%s\n' "$status" > "$assets/$engine.exitcode"
  return "$status"
}
run_engine reference
run_engine hyper
"$hyper_python" "$comparison_dir/compare.py" "$assets"
"$hyper_python" "$comparison_dir/plot.py" "$assets"
