#!/usr/bin/env bash
set -euo pipefail

package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -d "$package_dir/runtime" ]]; then
    python="$package_dir/runtime/bin/python3"
    unset PYTHONHOME PYTHONPATH
    export PYTHONNOUSERSITE=1
    if [[ ! -x "$python" ]] || ! "$python" -V >/dev/null 2>&1; then
        echo "无法启动包内 Python。请核对 Linux 架构（uname -m）、glibc 版本和解压目录的执行权限。" >&2
        exit 126
    fi
else
    python=python3
    if ! command -v "$python" >/dev/null; then
        echo "需要 Python 3.10+。请使用服务器上已经准备好的 Python 环境。" >&2
        exit 127
    fi
fi

export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
exec "$python" -u "$package_dir/scripts/launch_offline.py" "$@"
