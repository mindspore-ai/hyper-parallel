#!/usr/bin/env python3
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
"""Generate the profiling overview, parallel timeline and operator details in one offline HTML.

Runs the isolated feature CLIs in separate processes. No original research
repository, sample HTML, cached profiling or LLM service is required.
"""

from importlib import import_module
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from assemble_report import assemble
from flat_export import identify_export, prepare_export
from offline_checks import evaluate
from report_lock import output_lock
from verify_package import verify
from worker_budget import choose as choose_workers, enabled

SCRIPTS = Path(__file__).resolve().parent
FEATURES = {
    "overview": ("全局总览", SCRIPTS / "features/overview/script/run_overview.py"),
    "parallel": ("训练并行时间轴", SCRIPTS / "features/parallel/script/run_parallel.py"),
}
if not FEATURES["overview"][1].is_file():
    FEATURES = {
        "overview": ("全局总览", SCRIPTS.parent / "功能01_每卡Step耗时统计/script/run_overview.py"),
        "parallel": ("5D并行通信图", SCRIPTS.parent / "功能02_5D并行通信图/script/run_parallel.py"),
    }
FEATURES["operator"] = ("算子详情", SCRIPTS / "features/operator/script/run_operator.py")


def _previous_run(out, canonical, parser, cached_mode, args):
    """Previous run."""
    previous = read_json(out / "workflow.json") if (out / "workflow.json").exists() else {}
    # Protect prior reports across skill renames using their recorded input.
    if _other_profile(canonical, previous):
        parser.error("该输出目录已绑定另一个profiling；请为本次输入使用独立输出目录")
    _remind_agent_choice(cached_mode, previous, args)
    return previous


def _analysis_error(report, exc, started, out):
    """Analysis error."""
    report.update(
        status="error",
        error=str(exc),
        agent_required=True,
        wall_seconds=round(time.perf_counter() - started, 3),
    )
    summarize(out, report)
    print(str(exc), file=sys.stderr)
    return 2


def _check_resource_plan(args, parser):
    """Check resource plan."""
    if not args.profiling:
        parser.error("--resource-plan 需要 --profiling")
    try:
        plan = input_helper().normalize_input(args.profiling, args.log_dir)
    except ValueError as error:
        root = identify_export(args.profiling.expanduser().resolve())
        if root is None:
            parser.error(str(error))
        plan = {"ranks": [{"trace": str(root / "ASCEND_PROFILER_OUTPUT" / "trace_view.json")}]}
    print(json.dumps(choose_workers(plan, args.workers), ensure_ascii=False))
    return 0


def _start_background_operator(jobs, budget, cached_mode, args, out):
    """Start background operator."""
    if (
        enabled("PIPELINE")
        and budget["mode"] == "adaptive"
        and "operator" in jobs
        and "parallel" in jobs
        and not cached_mode
        and not args.browser_check
        and budget["limits"]["cpu"] > args.workers
        and budget["available_memory_bytes"] > budget["reserve_bytes"] * 3 + sum(budget["rank_bytes"]) * 6
    ):
        background = ThreadPoolExecutor(max_workers=1)
        operator_job = background.submit(run_child, jobs["operator"], out / "operator.log")
        return background, operator_job
    return None, None


def _validate_training_inputs(args, parser):
    """Validate training inputs."""
    if args.launch_script:
        if args.launch_script.suffix != ".sh":
            parser.error("--launch-script 只接受 .sh")
        args.training_source.append(args.launch_script)
    if args.framework != "auto" and (args.render_only or args.validate_only or args.features == "operator"):
        parser.error("--framework 仅用于重新分析总览或时间轴")
    if args.training_source and (args.render_only or args.validate_only or args.features == "operator"):
        parser.error("--training-source 需要正常解析总览或时间轴")


def _validate_stack_reference(args, parser):
    """Validate stack reference."""
    if args.stack_reference and (
        args.features not in ("all", "parallel")
        or args.communication_only
        or args.render_only
        or args.validate_only
    ):
        parser.error("--stack-reference 需要正常运行完整训练并行时间轴")


def _set_worker_budget(args, probe):
    """Set worker budget."""
    budget = choose_workers(probe, args.workers)
    args.workers = budget["workers"]
    print(json.dumps({"event": "worker_budget", **budget}, ensure_ascii=False), flush=True)
    return budget


def _record_preprocessing(report, code, elapsed, out, report_failure):
    """Record preprocessing."""
    if code == 75:
        raise MemoryError("资源不足，见 ingest.log，资源恢复后使用原输出目录续跑")
    report["preprocessing"] = {
        "returncode": code,
        "wall_seconds": elapsed,
        "summary": str(out / "ingest.json"),
    }
    report_failure(code)


def _validate_analysis_options(args, parser):
    """Validate analysis options."""
    _validate_training_inputs(args, parser)
    if (args.source_root or args.analysis_skill) and args.agent_cli not in ("auto", "codex", "web"):
        parser.error("源码和 Skill 授权仅适用于 Codex Agent")
    if args.agent_cli is not None and (
        args.validate_only or args.features not in ("all", "parallel") or not 1 <= args.port <= 65535
    ):
        parser.error("--agent-cli 需要生成包含时间轴的 HTML 并指定有效端口")
    if args.workers is not None and args.workers < 1:
        parser.error("workers必须大于0")
    if not args.profiling and not (args.render_only or args.validate_only):
        parser.error("首次分析需要--profiling")
    _validate_stack_reference(args, parser)


def _should_check_browser(args, code):
    """Should check browser."""
    return code == 0 and args.render_only and args.browser_check


def _remind_agent_choice(cached_mode, previous, args):
    """Remind agent choice."""
    if not cached_mode and not previous and args.agent_cli is None:
        print(
            json.dumps(
                {
                    "event": "ai_choice_reminder",
                    "default": "offline",
                    "message": "如尚未确认，请询问：本次是否开启 AI 分析？可选仅离线报告、当前对话 AI 复核、网页 AI 问答。未授权仅离线执行。",
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def input_helper():
    spec = importlib.util.spec_from_file_location(
        "_hyperinsight_input_support", FEATURES["overview"][1].parent / "workflow_support.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("无法加载输入校验模块 workflow_support.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_child(command, log_path, evidence=None):
    """Run a feature process and collect its output."""
    started = time.perf_counter()
    with Path(log_path).open("w", encoding="utf-8") as log:
        environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        environment["HYPERINSIGHT_RUN_EVIDENCE"] = str(evidence) if evidence else ""
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
        ) as process:
            try:
                assert process.stdout is not None
                with process.stdout as stream:
                    for line in stream:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
    return code, round(time.perf_counter() - started, 3)


def check_consistency(out):
    """Compare statistics across the generated feature reports."""
    required = (
        "overview/configuration.json",
        "parallel/presentation_summary.json",
        "parallel/domains/audit.json",
        "overview/communication_breakdown.json",
    )
    if any(not (out / name).is_file() for name in required):
        return ["缺少总览或时间线的校验数据，请使用原始采集重新解析。"]
    overview = read_json(out / "overview/configuration.json")["summary"]
    timeline = read_json(out / "parallel/presentation_summary.json")["summary"]
    issues = []
    for key, value in timeline.items():
        if value != overview.get("profiling_ranks" if key == "total_ranks" else key):
            issues.append(f"总览与时间线的 {key} 不一致，请复核训练日志、采集范围及缓存。")
    groups = read_json(out / "parallel/domains/audit.json")["groups"]
    domains = {group["group_id"]: group["domain"] for group in groups if group["event_count"]}
    events = read_json(out / "overview/communication_breakdown.json").get("classifications", [])
    if any("domain" not in event for event in events):
        issues.append("旧版通信分类缺少独立的域标识，请重新解析后核对。")
        return issues
    mismatched = {
        event["group_id"]
        for event in events
        if event["group_id"] in domains and event.get("domain") != domains[event["group_id"]]
    }
    if mismatched:
        issues.append(f"{len(mismatched)} 个通信组在总览与时间线中分类不同，请核对组元数据和调用证据。")
    return issues


def summarize(out, report):
    """Write the workflow status and links to generated artifacts."""
    write_json(out / "workflow.json", report)
    lines = [
        "# HyperInsight 分析结果",
        "",
        f"状态：{report['status']}",
        f"HTML：{report['html']}",
        f"输入：{report['input'].get('profiling', '未指定')}",
        f"总耗时：{report['wall_seconds']:.3f}秒",
        "",
        "| 功能 | 状态 | 模式 | 耗时（秒） |",
        "| --- | --- | --- | ---: |",
    ]
    flat = report["input"].get("flat_export")
    for feature in report["features"]:
        lines.append(
            f"| {feature['title']} | {feature['status']} | "
            f"{feature.get('mode', '未知')} | {feature['wall_seconds']:.3f} |"
        )
    if report.get("warnings"):
        lines.extend(["", "## 执行告警", "", *(f"- WARNING {warning}" for warning in report["warnings"])])
    if report.get("offline_checks"):
        checks = report["offline_checks"]
        lines.extend(["", "## 离线验收", "完整性与证据状态：" + checks["status"], *checks["notes"]])
        if checks["actions"]:
            lines.extend(["", "### 限制及补证方法", *("- " + item for item in checks["actions"])])
    if report.get("error"):
        lines.extend(["", "失败原因：" + report["error"]])
    if report.get("evidence_notes"):
        lines.extend(["", "## 信息来源与边界", *report["evidence_notes"]])
    for feature in report["features"]:
        lines += [
            "",
            f"## {feature['title']}",
            f"执行摘要：{feature['summary']}",
            f"详细状态：{feature['workflow']}",
        ]
        for missing in feature.get("limitations", []):
            lines.append("- " + missing)
    if flat:
        lines += ["", f"采集卡标识：{flat['rank']}（{flat['rank_basis']}）。"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _needs_ingest(args, fresh, probe, selected):
    """Needs ingest."""
    return (
        probe
        and "parallel" in selected
        and (fresh or enabled("PIPELINE"))
        and (
            not (
                args.render_only
                or args.validate_only
                or args.refresh
                or args.reindex
                or args.communication_only
            )
        )
    )


def _other_profile(canonical, previous):
    """Other profile."""
    return previous.get("input", {}).get("profiling") not in (None, canonical)


def _uses_flat_export(flat_state, source):
    """Uses flat export."""
    return source == flat_state.get("analysis_input")


def _print_status(report, html, out):
    """Print the final workflow and report locations for the caller."""
    print(
        json.dumps(
            {
                "status": report["status"],
                "html": str(html),
                "workflow": str(out / "workflow.json"),
                "summary": str(out / "summary.md"),
            },
            ensure_ascii=False,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    def _parse_options():
        parser.add_argument(
            "--profiling", type=Path, help="任务根目录、profiling目录、单卡采集目录或ASCEND_PROFILER_OUTPUT"
        )
        parser.add_argument("--output-dir", type=Path, help="此profiling独立的分析输出目录")
        parser.add_argument("--resource-plan", action="store_true", help="只读探测资源及逐卡并发预算")
        parser.add_argument("--html", type=Path, help="默认为output-dir/report.html")
        parser.add_argument("--work-dir", type=Path, help="Agent 工作目录，默认使用传入的 Profiling 目录")
        parser.add_argument(
            "--agent-cli", metavar="local|web|auto|codex|PATH", help="local 使用本机 Codex 或 Claude Code"
        )
        parser.add_argument("--port", type=int, default=8771, help="独立在线分析服务的本地端口")
        parser.add_argument("--source-root", type=Path, help="显式授权 Codex 检索的训练源码目录")
        parser.add_argument(
            "--training-source",
            type=Path,
            action="append",
            default=[],
            help="只读训练 .py 或 .sh，可重复；逐文件核对运行目录 source.sha256",
        )
        parser.add_argument("--launch-script", type=Path, help="只读启动脚本，静态解析其中引用的配置")
        parser.add_argument("--framework", choices=["auto", "hyper-parallel", "xy-train"], default="auto")
        parser.add_argument("--analysis-skill", action="append", default=[], metavar="NAME=SKILL.md")
        parser.add_argument("--features", choices=["all", *FEATURES], default="all")
        parser.add_argument("--log-dir", type=Path)
        parser.add_argument("--step")
        parser.add_argument("--workers", type=int, help="逐卡并发上限，默认按可用资源自动选择")
        parser.add_argument("--domain-roles", type=Path)
        parser.add_argument("--grad-ar-mode", choices=["gradient", "pp_allreduce"], default="gradient")
        parser.add_argument(
            "--communication-only", action="store_true", help="功能2仅解析通信，跳过设备流、Python栈及opt/r"
        )
        parser.add_argument(
            "--stack-reference",
            type=Path,
            help="同模型、配置及 Rank 的参考采集生成的 streams/stack_reference.json",
        )
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--render-only", action="store_true")
        mode.add_argument("--validate-only", action="store_true")
        parser.add_argument("--browser-check", action="store_true")
        parser.add_argument("--refresh", action="store_true")
        parser.add_argument("--reindex", action="store_true")
        args = parser.parse_args(argv)
        _validate_analysis_options(args, parser)
        return args

    args = _parse_options()
    if args.resource_plan:
        return _check_resource_plan(args, parser)
    if not args.output_dir:
        parser.error("需要 --output-dir")

    def _select_features():
        if args.validate_only and args.browser_check:
            parser.error("validate-only只核对数据；页面检查请使用正常运行或render-only配合browser-check")
        if (args.render_only or args.validate_only) and (args.refresh or args.reindex):
            parser.error("仅渲染/校验模式不应刷新解析数据")
        try:
            import_module("ijson")
        except ImportError:
            parser.error(
                f"缺少ijson；执行 {sys.executable} -m pip install -r {SCRIPTS / 'requirements.txt'}"
            )
        package_check = verify()
        if not package_check["passed"]:
            parser.error("；".join(package_check["errors"]))
        selected = list(FEATURES) if args.features == "all" else [args.features]
        out = args.output_dir.expanduser().resolve()
        html = (args.html or out / "report.html").expanduser().resolve()
        cached_mode = args.render_only or args.validate_only
        if args.features == "all" and cached_mode and not (out / "operator/report.json").exists():
            selected.remove("operator")
        operator_only = selected == ["operator"]
        utility = None if operator_only else input_helper()
        return cached_mode, html, operator_only, out, package_check, selected, utility

    cached_mode, html, operator_only, out, package_check, selected, utility = _select_features()
    probe = None

    def _prepare_inputs():
        flat = None
        state_path = out / ".input" / "flat_export.json"
        flat_state = read_json(state_path) if state_path.is_file() else {}
        log_dir = args.log_dir.expanduser().resolve() if args.log_dir else None
        return flat, flat_state, log_dir

    flat, flat_state, log_dir = _prepare_inputs()

    def _select_operator_input():
        if operator_only:
            sys.path.insert(0, str(FEATURES["operator"][1].parent))
            discover = import_module("operator_data").discover

            def operator_input(path):
                root, _ = discover(path)
                protected = root if root.is_dir() else root.parent
                if (
                    html.suffix.lower() not in (".html", ".htm")
                    or protected in (out, html)
                    or protected in out.parents
                    or protected in html.parents
                ):
                    raise ValueError(
                        "输出目录和 HTML 必须位于原始 profiling 之外，HTML 使用 .html 或 .htm 后缀"
                    )
                return str(root)

            return operator_input
        return None

    operator_input = _select_operator_input()

    def _probe_input():
        nonlocal flat, log_dir, probe
        try:
            if operator_only:
                probe = {"profiling": operator_input(args.profiling)}
            else:
                try:
                    probe = utility.normalize_input(args.profiling, log_dir)
                except utility.InputProblem:
                    flat = identify_export(args.profiling.expanduser().resolve())
                    if flat is None:
                        raise
                    probe = {"profiling": str(flat), "requested_path": str(args.profiling), "ranks": []}
                    if not log_dir and (flat / "logs").is_dir():
                        log_dir = flat / "logs"
                utility.ensure_output_paths(probe, out, html)
        except ValueError as exc:
            parser.error(str(exc))

    def _inspect_input():
        if args.profiling:
            _probe_input()
        elif html.suffix.lower() not in (".html", ".htm"):
            parser.error("HTML输出需要.html或.htm后缀")

    _inspect_input()
    profiles = set()

    def _check_cache():
        if (args.render_only or args.validate_only) and not path.exists():
            parser.error(f"缺少{path}，请先正常分析")

    for key in selected:
        path = out / key / "report.json"
        _check_cache()
        if path.exists() and cached_mode:
            source = str(Path(read_json(path)["profiling_path"]).resolve())
            profiles.add(flat_state["source"] if _uses_flat_export(flat_state, source) else source)

    def _resolve_input():
        if len(profiles) > 1:
            parser.error("功能产物来自不同profiling，不能合并")
        if probe and profiles and probe["profiling"] not in profiles:
            parser.error("已有结果与--profiling不一致")
        canonical = probe["profiling"] if probe else next(iter(profiles), None)
        requested = args.profiling.expanduser().resolve() if args.profiling else None
        if args.work_dir:
            args.work_dir = args.work_dir.expanduser().resolve()
            if not args.work_dir.is_dir():
                parser.error("Agent 工作目录不存在或不是目录")
        # Reuse the established raw-input path protection before writing any output.
        if not probe and canonical:
            try:
                if operator_only:
                    operator_input(Path(canonical))
                elif flat_state and canonical == flat_state["source"]:
                    utility.ensure_output_paths(
                        {"profiling": canonical, "requested_path": canonical, "ranks": []}, out, html
                    )
                else:
                    utility.ensure_output_paths(
                        utility.normalize_input(Path(canonical), args.log_dir), out, html
                    )
            except ValueError as exc:
                parser.error(str(exc))
        out.mkdir(parents=True, exist_ok=True)
        return canonical, requested

    canonical, requested = _resolve_input()

    def _run_feature():
        command = [
            sys.executable,
            str(entry),
            "--output-dir",
            str(feature_out),
            "--html",
            str(feature_html),
        ]
        if args.render_only:
            command += ["--render-only"]
        elif args.validate_only:
            command += ["--validate-only"]
        elif key == "operator":
            command += ["--profiling", str(analysis_input)]
            if args.step is not None:
                command += ["--step", args.step]
            if args.refresh:
                command += ["--refresh"]
            if args.browser_check:
                command += ["--browser-check"]
        else:
            command += ["--profiling", str(analysis_input), "--workers", str(args.workers)]
            if log_dir:
                command += ["--log-dir", str(log_dir)]
            if args.step is not None:
                command += ["--step", args.step]
            if args.domain_roles:
                command += ["--domain-roles", str(args.domain_roles)]
            if args.refresh:
                command += ["--refresh"]
            if key == "overview":
                command += ["--grad-ar-mode", args.grad_ar_mode]
            else:
                if args.communication_only:
                    command += ["--communication-only"]
                if args.stack_reference:
                    command += ["--stack-reference", str(args.stack_reference.resolve())]
                if args.reindex:
                    command += ["--reindex"]
            if args.browser_check:
                command += ["--browser-check"]
        return command

    def _execute_feature(command):
        nonlocal code, elapsed
        print(
            json.dumps({"feature": key, "event": "start", "output": str(feature_out)}, ensure_ascii=False),
            flush=True,
        )
        if key == "operator" and operator_job:
            code, elapsed = operator_job.result()
        else:
            code, elapsed = run_child(
                command,
                out / f"{key}.log",
                evidence_path if evidence and key != "operator" else None,
            )
        if _should_check_browser(args, code):
            check = [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0,sys.argv[1]); from browser_check "
                "import check_html; print(check_html(sys.argv[2],sys.argv[3]))",
                str(entry.parent),
                str(feature_html),
                str(feature_out),
            ]
            extra_code, extra_time = run_child(check, out / f"{key}_browser.log")
            code = extra_code
            elapsed += extra_time
        return command

    def _initialize_report():
        report = {
            "schema_version": 1,
            "skill": "hyper-insight",
            "status": "running",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input": {
                "profiling": canonical,
                "requested_path": str(requested)
                if requested
                else previous.get("input", {}).get("requested_path"),
            },
            "html": str(html),
            "worker_budget": budget,
            "package_check": package_check,
            "features": [],
            "agent_required": False,
            "wall_seconds": 0,
        }
        source_logs = log_dir or (probe or {}).get("log_dir") or previous.get("input", {}).get("log_dir")
        if source_logs:
            report["input"]["log_dir"] = str(source_logs)
        work_dir = args.work_dir
        if not work_dir and not requested:
            work_dir = previous.get("work_dir")
        if not work_dir and (requested or canonical):
            original = requested or Path(canonical)
            work_dir = original.parent if original.is_file() else original
        if work_dir:
            report["work_dir"] = str(work_dir)
        if flat_state and canonical == flat_state["source"]:
            report["input"]["flat_export"] = {
                k: flat_state[k] for k in ("analysis_input", "rank", "rank_basis")
            }
        write_json(out / "workflow.json", report)
        return report, source_logs, work_dir

    def _feature_result(elapsed):
        nonlocal code
        workflow = (
            read_json(feature_out / "workflow.json") if (feature_out / "workflow.json").exists() else {}
        )
        if code == 0 and not args.validate_only and not feature_html.is_file():
            code = 2
        item = {
            "key": key,
            "title": title,
            "status": workflow.get("status", "partial") if code == 0 else "error",
            "returncode": code,
            "mode": workflow.get("mode"),
            "wall_seconds": round(elapsed, 3),
            "workflow": str(feature_out / "workflow.json"),
            "summary": str(feature_out / "summary.md"),
            "statistics": workflow.get("statistics", {}) if code == 0 else {},
            "limitations": [
                v.get("reason", "")[:500]
                for v in workflow.get("capabilities", {}).values()
                if v.get("status") in ("partial", "unsupported", "error")
            ],
            "command": command,
        }
        if code == 0 and not args.validate_only:
            rendered_pages[key] = feature_html
        elif code:
            print(f"WARNING {title} 未完成，详见 {key}.log。", file=sys.stderr, flush=True)
        item["html"] = str(feature_html)
        report["features"].append(item)
        report["wall_seconds"] = round(time.perf_counter() - started, 3)
        write_json(out / "workflow.json", report)
        return item

    def _finish_report():
        report.update(
            status="error"
            if all(item["returncode"] for item in report["features"])
            else "partial"
            if failed
            or report.get("warnings")
            or report.get("offline_checks", {}).get("status") == "partial"
            or any(item["status"] == "partial" for item in report["features"])
            else "complete",
            agent_required=failed,
            wall_seconds=round(time.perf_counter() - started, 3),
            html_exists=html.is_file(),
            rendered=bool(rendered_pages),
        )

    def _assemble_pages():
        nonlocal source
        if rendered_pages:
            if {"overview", "parallel"} <= rendered_pages.keys():
                report["consistency_warnings"] = check_consistency(out)
                if report["consistency_warnings"]:
                    report.setdefault("warnings", []).extend(report["consistency_warnings"])
            aliases = {out: "analysis-result"}
            if canonical:
                source_path = Path(canonical)
                display_name = source_path.name
                aliases[source_path] = display_name
                if flat_state and flat_state["source"] == canonical:
                    aliases[Path(flat_state["analysis_input"])] = display_name
            if source_logs:
                aliases.setdefault(Path(source_logs), "training-logs")
            if evidence:
                describe = import_module("hyper_evidence").describe
                publish = import_module("evidence_ledger").publish

                ledger = publish(evidence, out, rendered_pages, write_json)
                report["evidence_notes"] = describe(evidence, out, rendered_pages)
                for state, title in [
                    ("confirmed", "Profiling 可确认"),
                    ("confirmed", "依赖外部材料"),
                    ("candidate", "仅候选"),
                    ("conflict", "证据冲突"),
                    ("unknown", "尚未确认"),
                ]:
                    keys = [
                        key
                        for key, item in ledger.items()
                        if not key.startswith("rank.")
                        and item["status"] == state
                        and (
                            state != "confirmed"
                            or item["requires_external_data"] == (title == "依赖外部材料")
                        )
                    ]
                    if keys:
                        report["evidence_notes"].append(title + "：" + "、".join(keys))

            def audit(integrity, timeline):
                report["offline_checks"] = evaluate(out, report, integrity, timeline)

            report["assembly"] = assemble(rendered_pages, html, aliases=aliases, audit=audit)
            report["offline_checks"]["html_sha256"] = report["assembly"]["sha256"]
            write_json(out / "offline_checks.json", report["offline_checks"])
            print(json.dumps({"event": "assembled", **report["assembly"]}, ensure_ascii=False), flush=True)

    def _prepare_analysis():
        nonlocal analysis_input, flat_state, probe
        try:
            analysis_input, flat_state = prepare_export(flat, out, log_dir)
            probe = utility.normalize_input(analysis_input, log_dir)
            utility.ensure_output_paths(probe, out, html)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))

    def _report_failure(code):
        if code:
            warning = "共享索引未完成，各功能将继续读取可用数据。详见 ingest.log。"
            report.setdefault("warnings", []).append(warning)
            print(f"WARNING {warning}", file=sys.stderr, flush=True)

    def _load_evidence(previous, report):
        evidence_path = out / "run_evidence.json"
        evidence = {}
        if cached_mode and previous.get("run_evidence") and evidence_path.exists():
            evidence = read_json(evidence_path)
        elif probe and not operator_only and not cached_mode:
            prepare = import_module("hyper_evidence").prepare

            sys.path.append(str(FEATURES["parallel"][1].parent))
            evidence = prepare(probe, out, args.training_source, log_dir, args.framework)
            if args.training_source and not evidence:
                raise ValueError("缺少可核对的采集元数据或 trace，未采用外部源码。")
            write_json(evidence_path, evidence)
        if evidence:
            report["run_evidence"] = evidence_path.name
            if evidence["warnings"]:
                report.setdefault("warnings", []).extend(evidence["warnings"])

        return evidence_path, evidence

    def _ingest_command():
        ingest = [
            sys.executable,
            str(SCRIPTS / "ingest_trace.py"),
            "--profiling",
            probe["profiling"],
            "--output-dir",
            str(out),
            "--workers",
            str(args.workers),
        ]
        if "overview" in selected:
            ingest.append("--overview")
        return ingest

    with output_lock(out / ".analysis.lock"):
        previous = _previous_run(out, canonical, parser, cached_mode, args)
        analysis_input = args.profiling
        if flat and not cached_mode:
            _prepare_analysis()
        budget = _set_worker_budget(args, probe)
        started = time.perf_counter()
        rendered_pages = {}
        report, source_logs, work_dir = _initialize_report()
        background = None
        operator_job = None
        try:
            evidence_path, evidence = _load_evidence(previous, report)
            # First execution builds all feature input caches from one original pass.
            # Repeated executions retain each feature's existing cache decisions.
            fresh = not any((out / key / "analysis_manifest.json").exists() for key in selected)
            if _needs_ingest(args, fresh, probe, selected):
                ingest = _ingest_command()
                code, elapsed = run_child(ingest, out / "ingest.log")
                _record_preprocessing(report, code, elapsed, out, _report_failure)
            jobs = {}
            for key in selected:
                title, entry = FEATURES[key]
                feature_out = out / key
                feature_html = feature_out / "report.html"
                jobs[key] = _run_feature()
            background, operator_job = _start_background_operator(jobs, budget, cached_mode, args, out)
            for key, command in jobs.items():
                title, entry = FEATURES[key]
                feature_out = out / key
                feature_html = feature_out / "report.html"
                _execute_feature(command)
                _feature_result(elapsed)
            _assemble_pages()
            report["rendered"] = bool(rendered_pages)
        except KeyboardInterrupt:
            report.update(status="interrupted", wall_seconds=round(time.perf_counter() - started, 3))
            summarize(out, report)
            return 130
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            ImportError,
            ArithmeticError,
            OSError,
        ) as exc:
            return _analysis_error(report, exc, started, out)
        finally:
            if background:
                background.shutdown(wait=True)
        failed = any(item["returncode"] for item in report["features"])
        _finish_report()
        summarize(out, report)
        _print_status(report, html, out)

    def _launch_service():
        nonlocal entry
        if args.agent_cli is not None and not failed and report["rendered"]:
            extra = ["--source-root", str(args.source_root)] if args.source_root else []
            if work_dir:
                extra.extend(["--work-dir", str(work_dir)])
            for entry in args.analysis_skill:
                extra.extend(["--analysis-skill", str(entry)])
            if os.name != "nt":
                extra.extend(["--state-dir", str(out / ".hyperinsight")])
            elif args.agent_cli in ("auto", "local", "codex"):
                extra.append("--open")
            return subprocess.call(
                [
                    sys.executable,
                    "-B",
                    str(SCRIPTS / "serve_analysis.py"),
                    str(html),
                    "--port",
                    str(args.port),
                    "--agent-cli",
                    args.agent_cli,
                    "--background",
                    *extra,
                ]
            )
        return 2 if failed else 0

    return _launch_service()


if __name__ == "__main__":
    raise SystemExit(main())
