# Copyright 2026 HyperInsight contributors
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
"""Start an offline profiling report from a server terminal."""

from importlib import import_module
import argparse
from hashlib import sha256
from pathlib import Path
import sys


def default_output(source):
    """Default output."""
    identify_export = import_module("flat_export").identify_export

    protected = identify_export(source) or (source if source.is_dir() else source.parent)
    # A selected child may still be inside a profiler-owned rank directory.
    for ancestor in protected.parents:
        if ancestor.name.endswith(("_ascend_ms", "_ascend_pt")):
            protected = ancestor
    name = protected.name[:80] or "profiling"
    identity = sha256(str(source).encode("utf-8")).hexdigest()[:12]
    return protected.parent / "profiling-results" / f"{name}-{identity}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="在 Linux 终端生成离线 Profiling HTML 报告。",
        epilog="服务器端打印报告路径，可将 report.html 下载到本机浏览器查看。",
    )
    parser.add_argument("profiling", type=Path, help="采集目录，或算子 CSV/DB 文件")
    parser.add_argument("--output-dir", type=Path, help="报告与缓存所在目录")
    parser.add_argument("--work-dir", type=Path, help="Agent 工作目录，默认使用采集输入目录")
    parser.add_argument("--agent-cli", choices=["local", "codex"], help="启用本机 Agent 服务")
    parser.add_argument("--port", type=int, help="本机服务端口")
    parser.add_argument(
        "--features",
        choices=("all", "overview", "parallel", "operator"),
        help="默认分析全部功能。直接传入文件时默认仅分析算子详情。",
    )
    parser.add_argument("--step", help="仅分析指定 Step")
    parser.add_argument("--workers", type=int, help="逐卡并发数")
    parser.add_argument("--resource-plan", action="store_true", help="只读预检逐卡资源预算")
    parser.add_argument("--log-dir", type=Path, help="单独保存的训练日志目录")
    parser.add_argument("--framework", choices=("auto", "hyper-parallel", "xy-train"))
    parser.add_argument("--launch-script", type=Path, help="只读启动脚本，静态解析引用的配置")
    parser.add_argument(
        "--training-source", type=Path, action="append", default=[], help="只读训练源码，可重复指定"
    )
    parser.add_argument("--stack-reference", type=Path, help="同配置采集的 Python 栈参考文件")
    args = parser.parse_args(argv)

    if sys.version_info < (3, 10):
        parser.error("需要 Python 3.10+")
    source = args.profiling.expanduser().resolve()
    if not source.exists():
        parser.error(f"输入不存在 {source}")
    features = args.features or ("operator" if source.is_file() else "all")
    if source.is_file() and features != "operator":
        parser.error("单个 CSV/DB 文件仅支持 --features operator")
    output = (args.output_dir or default_output(source)).expanduser().resolve()
    print(f"采集输入 {source}\n解析输出 {output}", flush=True)
    command = ["--profiling", str(source), "--output-dir", str(output), "--features", features]
    if args.resource_plan:
        command.append("--resource-plan")
    for name in (
        "step",
        "workers",
        "log_dir",
        "stack_reference",
        "work_dir",
        "agent_cli",
        "port",
        "framework",
        "launch_script",
    ):
        value = getattr(args, name)
        if value is not None:
            command.extend(("--" + name.replace("_", "-"), str(value)))
    for training_file in args.training_source:
        command.extend(("--training-source", str(training_file)))
    analyze = import_module("run_analysis").main

    try:
        return analyze(command)
    except OSError as error:
        print(f"无法访问文件 {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
