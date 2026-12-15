#!/usr/bin/env bash

set -euo pipefail
if [[ $# < 1 || $# > 2 ]]; then
    echo "用法：$0 <实验目录> [源码目录]" >&2
    exit 2
fi
algorithm_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=$(realpath -m -- "$1")
source_root=${2:-/home/hzk/rsi-1130/hyper-parallel}
source_root=$(realpath -m -- "$source_root")
docker exec -i \
    -e HF_MFU_TIME_BUDGET_MINUTES -e HF_MFU_TARGET_PERCENT \
    -e HF_MFU_GBS -e HF_MFU_MBS -e HF_MFU_SEQ \
    hzk-1201 bash --noprofile --norc -s -- "$algorithm_dir" "$output" "$source_root" <<'CONTAINER'
set -eo pipefail
algorithm_dir=$1
output=$2
source_root=$3
root=/home/hzk/rsi-1130
corsi_dir=$root/co/co-rsi
# CANN 运行时需要加载真实驱动库。
export LD_LIBRARY_PATH=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | sed '/devlib/d; /^$/d' | paste -sd:)
export PATH="$root:$root/env/bin:$PATH"
export CODEX_HOME="$root/codex-home"
export HTTP_PROXY=http://127.0.0.1:4780 HTTPS_PROXY=http://127.0.0.1:4780
export NO_PROXY=localhost,127.0.0.1,::1
export PYTHONPATH="$algorithm_dir:$corsi_dir:$corsi_dir/src:$corsi_dir/.venv/lib/python3.13/site-packages:$root/hyper-parallel:$root/env"
# 编排器使用 Python 3.13，训练进程单独使用现有的 Python 3.10 环境。
export HF_MFU_ADAPTER_PYTHON=/tmp/hf-mfu-python313/bin/python3.13
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PIP_NO_INDEX=1
training_python=/usr/local/python3.10.20/bin/python
test -x "$training_python" || { echo "训练解释器不可用：$training_python" >&2; exit 1; }
cd "$corsi_dir"
options=()
if [[ -n ${HF_MFU_TIME_BUDGET_MINUTES:-} ]]; then
    options+=(--time-budget-minutes "$HF_MFU_TIME_BUDGET_MINUTES")
fi
exec "$HF_MFU_ADAPTER_PYTHON" -u "$algorithm_dir/main.py" \
    --training-python "$training_python" \
    --training-env "$root/env" \
    --preferred-fsdp-size 4 \
    --device "Ascend 910B4" --peak-tflops-per-device 280 \
    --peak-source "Atlas 300I A2 的 FP16 规格为 280 TFLOPS，按 910B4 同 Cube 估算 BF16，仅作实验参考" \
    --model-dir "$root/data/SmolLM2-360M" \
    --source-root "$source_root" \
    "${options[@]}" \
    --output "$output" \
    --gbs "${HF_MFU_GBS:-36}" --mbs "${HF_MFU_MBS:-9}" --seq "${HF_MFU_SEQ:-4096}" \
    --target-mfu-percent "${HF_MFU_TARGET_PERCENT:-20}"
CONTAINER
