#!/usr/bin/env bash

set -euo pipefail
set -x

algorithm_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace_root=$(realpath -- "$algorithm_dir/../../../..")
model_dir="$workspace_root/data/SmolLM2-360M"
source_root="$workspace_root/hyper-parallel"
output_dir="$workspace_root/exp/my-$(date +%Y%m%d-%H%M%S)"

# 直接运行使用以下默认参数；额外的 main.py 参数可覆盖默认值。
experiment_args=(
    --model-dir "$model_dir"
    --source-root "$source_root"
    --output "$output_dir"
    --gbs 36
    --mbs 9
    --seq 4096
    --target-mfu-percent 20
    "$@"
)

# 提示使用最终的输出目录，包括命令行覆盖的 --output。
for ((i = 0; i < ${#experiment_args[@]}; i++)); do
    case "${experiment_args[i]}" in
        --output) output_dir="${experiment_args[i + 1]}" ;;
        --output=*) output_dir="${experiment_args[i]#--output=}" ;;
    esac
done
printf '\n实验日志与产物目录：%s\n' "$output_dir"
printf '请另开终端观察进展：tail -f "%s/progress.jsonl"\n' "$output_dir"
printf 'Agent 详细日志位于：%s/chat/<会话 ID>/chat.jsonl\n\n' "$output_dir"

# 以下环境和 Python 均属于容器，避免读取宿主机的 Python 配置。
exec docker exec -i --workdir "$workspace_root/co/co-rsi" hzk-1201 \
    bash --noprofile --norc -s -- "$algorithm_dir" "$workspace_root" "${experiment_args[@]}" <<'CONTAINER_SCRIPT'
set -euo pipefail

algorithm_dir=$1
workspace_root=$2
shift 2

python_bin=/tmp/hf-mfu-python313/bin/python3.13
framework_dir="$workspace_root/co/co-rsi"
dependency_dir="$framework_dir/.venv/lib/python3.13/site-packages"

# Agent 使用本地 Codex 和代理；保留容器已有的设备运行环境。
export PATH="$workspace_root:$PATH"
export CODEX_HOME="${CODEX_HOME:-$workspace_root/codex-home}"
export http_proxy=http://127.0.0.1:4780
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy"
export no_proxy=localhost,127.0.0.1,::1
export NO_PROXY="$no_proxy"

# 编排代码与依赖使用同一 Python 版本，防止 Adapter 启动时混用标准库。
export PYTHONPATH="$algorithm_dir:$framework_dir:$framework_dir/src:$dependency_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$algorithm_dir/main.py" "$@"
CONTAINER_SCRIPT
