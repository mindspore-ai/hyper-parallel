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
    --time-budget-minutes 300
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

python_env="$workspace_root/envs/co-rsi-py312"
python_bin="$python_env/bin/python"
framework_dir="$workspace_root/co/co-rsi"

# CANN 环境脚本会读取可选变量，加载期间暂时关闭未定义变量检查。
set +u
source /usr/local/Ascend/cann-9.0.0/set_env.sh
set -u

# Agent 与训练共用 Python 环境；Codex 和代理沿用本地配置。
export VIRTUAL_ENV="$python_env"
export PATH="$python_env/bin:$workspace_root:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
# 复用工作区的 Codex 环境脚本，统一配置 CODEX_HOME 和网络代理。
# 必须 source，使配置在当前进程及后续 Agent 子进程中生效。
source "$workspace_root/env_codex.sh"

# 编排代码与依赖使用同一 Python 版本，防止 Adapter 启动时混用标准库。
export PYTHONPATH="$algorithm_dir:$framework_dir:$framework_dir/src"
export PYTHONDONTWRITEBYTECODE=1

exec "$python_bin" -u "$algorithm_dir/main.py" "$@"
CONTAINER_SCRIPT
