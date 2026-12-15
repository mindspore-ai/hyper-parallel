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
    -e HF_MFU_CONSTRAINTS -e HF_MFU_CONSTRAINTS_FILE \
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
export HF_MFU_ADAPTER_PYTHON=/tmp/hf-mfu-python313/bin/python3.13
cd "$corsi_dir"
options=()
if [[ -n ${HF_MFU_TIME_BUDGET_MINUTES:-} ]]; then
    options+=(--time-budget-minutes "$HF_MFU_TIME_BUDGET_MINUTES")
fi
if [[ -n ${HF_MFU_CONSTRAINTS:-} ]]; then
    options+=("--constraints=$HF_MFU_CONSTRAINTS")
fi
if [[ -n ${HF_MFU_CONSTRAINTS_FILE:-} ]]; then
    options+=(--constraints-file "$HF_MFU_CONSTRAINTS_FILE")
fi
unset HF_MFU_CONSTRAINTS HF_MFU_CONSTRAINTS_FILE
exec "$HF_MFU_ADAPTER_PYTHON" -u "$algorithm_dir/main.py" \
    --model-dir "$root/data/SmolLM2-360M" \
    --source-root "$source_root" \
    "${options[@]}" \
    --output "$output" \
    --gbs "${HF_MFU_GBS:-8}" --mbs "${HF_MFU_MBS:-1}" --seq "${HF_MFU_SEQ:-2048}" \
    --target-mfu-percent "${HF_MFU_TARGET_PERCENT:-15}"
CONTAINER
