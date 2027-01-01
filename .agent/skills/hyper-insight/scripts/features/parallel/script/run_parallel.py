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
"""Agent-free feature 2 workflow: input probing, bounded processing, task cache, validation and HTML."""

import os
import hashlib
from importlib import import_module
import argparse
import json
import time
from pathlib import Path
import sys
from workflow_support import (
    InputProblem,
    Progress,
    normalize_input,
    input_states,
    default_output,
    load_json,
    digest,
    code_key,
    outputs_state,
    outputs_match,
    lock_file,
    write_delivery,
    capture_logs,
    finish_action,
    ensure_output_paths,
)

FEATURE = Path(__file__).resolve().parents[1]
CORE = [
    "parallel_domain_split.py",
    "parallel_domains.py",
    "domain_trace.py",
    "global_communication.py",
    "pp_enrichment.py",
    "pp_flow.py",
    "timeline_streams.py",
    "timeline_streams_tlv.py",
    "timeline_training.py",
    "phase_markers.py",
    "unified_timeline.py",
    "timeline_colors.py",
    "parallel_workers.py",
    "fast_json.py",
    "parallel_domain_registry.py",
    "mindspeed_domains.py",
    "hyperparallel_domains.py",
    "refresh_domains.py",
    "run_parallel.py",
    "sequence_stacks.py",
    "../../../training_log.py",
    "../../../trace_records.py",
]


def capabilities(out, probe, communication_only, validation):
    """Describe which features have sufficient evidence to display."""
    pp = load_json(out / "report.json")
    summary = load_json(out / "unified_summary.json")
    stats = summary["stats"]
    unknown = (
        load_json(out / "domains/unresolved/report.json")
        if (out / "domains/unresolved/report.json").exists()
        else {"events": []}
    )

    def _describe_capabilities():
        c = {
            "communication": {"status": "complete", "reason": str(stats.get("by_domain", {}))},
            "domain_semantics": {
                "status": "partial" if unknown["events"] else "complete",
                "reason": f"{len(unknown['events'])}个事件保留未确认域",
                "needs_agent": bool(unknown["events"]),
                "action": "读取domains/unresolved/communication_events.csv与组证据；有依据时提供--domain-roles，不按组大小猜测。",
            },
            "pp_topology": {
                "status": "complete" if pp["groups"] else "not_applicable",
                "reason": "PP组按元数据确认；缺少PP不会阻止其他域与设备流。",
            },
            "micro_numbering": {
                "status": "complete" if pp.get("compute_regions") else "partial",
                "reason": str(pp.get("enrichment_warnings") or ["没有可验证的编号micro记录"]),
            },
        }
        training = pp.get("training_configuration", {})
        dimensions = training.get("summary", {})
        absent = [
            key
            for key in ("profiling_ranks", "PP", "DP", "CP", "EP", "TP", "MBN")
            if not dimensions.get(key)
        ]
        stage_map = pp.get("rank_stages", {})
        issues = list(training.get("warnings", []))
        if absent:
            issues.append("配置缺失：" + ", ".join(absent) + "；请核对同次采集的 run_log 或 --log-dir。")
        if (dimensions.get("PP") or 0) > 1 and any(
            stage_map.get(str(row["rank"])) is None for row in pp["sources"]
        ):
            issues.append("PP>1 但部分 Stage 未确认，多卡规则可能漏检；请核对通信组成员与顺序。")
        if dimensions.get("MBN") and not any(
            region.get("micro") is not None for region in pp.get("compute_regions", [])
        ):
            issues.append("已知 MBN 但没有可验证的 micro 编号，请检查前反向标记。")
        if unknown["events"]:
            issues.append(f"{len(unknown['events'])} 个通信事件尚未确认域，不能据此排除负载不均。")
        flows = pp.get("flow_stats", {})
        incomplete = flows.get("micro_flows", 0) - flows.get("complete_micro_flows", 0)
        if incomplete:
            issues.append(f"{incomplete} 条 micro 流未闭合；缺少可核验的阶段或传输配对，不补画跨卡连线。")
        c["analysis_quality"] = {
            "status": "partial" if issues else "complete",
            "reason": "；".join(issues) or "训练参数、通信域和时间线基础证据齐全。",
        }
        return c, dimensions, training

    c, dimensions, training = _describe_capabilities()
    if not pp["groups"]:
        dimensions = set()
        for source in pp["sources"]:
            try:
                metadata = load_json(Path(source["metadata"]))
                dimensions.add(metadata.get("distributed_args", {}).get("pipeline_model_parallel_size"))
            except (OSError, ValueError):
                continue
        if training:
            dimensions = {training["summary"]["PP"]}
        c["pp_topology"] = {
            "status": "not_applicable" if dimensions == {1} else "partial",
            "reason": "PP=1时不需要跨卡PP组；其他情况下无PP证据则保留未知，继续处理其他域。",
        }
    missing = {g["group_id"]: g.get("missing_ranks", []) for g in pp["groups"] if g.get("missing_ranks")}
    if missing:
        c["pp_sampling"] = {
            "status": "partial",
            "reason": str(missing),
            "action": "需要完整跨stage记录时补充缺少rank的采集。",
        }

    def _collect_streams():
        for kind in ("compute", "copy", "free", "uncovered_communication"):
            c[kind] = {
                "status": "not_requested"
                if communication_only
                else "complete"
                if stats.get("by_kind", {}).get(kind, 0) > 0
                else "partial",
                "reason": f"{stats.get('by_kind', {}).get(kind, 0)}个已记录事件；0或缺失不补造。",
            }
        if communication_only:
            c["python_stacks"] = {
                "status": "not_requested",
                "reason": "communication-only模式跳过调用链关联。",
            }
        else:
            counts = stats.get("stack_status_counts", {})
            c["python_stacks"] = {
                "status": "partial" if counts.get("unavailable", 0) else "complete",
                "reason": f"直接关联 {counts.get('available', 0)}，"
                f"序列匹配 {counts.get('sequence_matched', 0)}，缺少 Python 帧 {counts.get('unavailable', 0)}。",
            }
        c["optimizer"] = {
            "status": "not_requested"
            if communication_only
            else "complete"
            if stats.get("phase_markers", {}).get("optimizer_count", 0)
            else "partial",
            "reason": f"{stats.get('phase_markers', {}).get('optimizer_count', 0)}个opt包络；按主计算流Adam设备算子的首尾定位，保留原始事件ID。",
        }
        c["recompute"] = {
            "status": "not_requested"
            if communication_only
            else "complete"
            if stats.get("phase_markers", {}).get("recompute_micro_count", 0)
            else "partial",
            "reason": f"{stats.get('phase_markers', {}).get('recompute_micro_count', 0)}个已确认重计算micro；"
            "依赖checkpoint重执行证据及可确认的父b编号。",
        }
        if validation and validation.get("free_status") == "complete":
            crossings = [
                x for x in validation.get("free_checks", []) if x["explanation"] == "step_boundary_clipping"
            ]
            c["free_comparison"] = {
                "status": "complete",
                "reason": f"{len(crossings)}个rank/Step存在跨边界Free；按本卡Step裁剪后与CSV一致，原始图中区间不改写。",
            }
        if validation and validation.get("free_status") == "partial":
            items = [
                x for x in validation.get("free_checks", []) if x["explanation"] == "unexplained_difference"
            ]
            c["free_comparison"] = {
                "status": "partial",
                "reason": str(items or "缺少Free记录、CSV或Step边界，无法完成Free对照"),
                "needs_agent": bool(items),
                "action": "读取free_boundaries.json，核对未解释差异的原始记录。",
            }

    _collect_streams()
    detail_meta = out / "operator_details.meta.json"
    if detail_meta.exists():
        detail = load_json(detail_meta).get("stats", {})
        total = detail.get("compute_total", 0)
        recorded = detail.get("compute_with_io", 0)
        c["compute_io"] = {
            "status": "not_requested"
            if communication_only
            else "complete"
            if total and recorded == total
            else "partial",
            "reason": f"{detail.get('compute_matched', 0)}/{total}个计算事件唯一关联CSV；{recorded}个至少记录一个输入/输出元字段，缺失字段不补造。",
        }
        c["communication_details"] = {
            "status": "complete"
            if detail.get("communication_matched", 0) == detail.get("communication_total", 0)
            else "partial",
            "reason": f"{detail.get('communication_matched', 0)}个通信事件关联原始统计；"
            f"{detail.get('communication_with_bandwidth', 0)}个有非零传输数据；"
            f"{detail.get('communication_with_matrix_links', 0)}个有部分矩阵链路样本，集合通信不虚构唯一端点。",
        }
    if probe["issues"]:
        c["input_coverage"] = {"status": "partial", "reason": str(probe["issues"])}
    if pp.get("warnings"):
        c["data_warnings"] = {"status": "partial", "reason": "；".join(pp["warnings"][:5])}
        for warning in pp["warnings"][:5]:
            print(f"WARNING {warning}", file=sys.stderr)
    return c


def adopt(out, probe, args):
    """Reuse compatible analysis artifacts in the current workflow."""
    if (
        args.refresh
        or args.reindex
        or args.step is not None
        or args.domain_roles
        or args.communication_only
    ):
        raise ValueError("adopt-existing仅用于默认全Step、全流的已审核报告。")
    pp = load_json(out / "report.json")
    if Path(pp["profiling_path"]).resolve() != Path(probe["profiling"]):
        raise ValueError("已有报告与当前输入路径不同。")
    fingerprint = import_module("parallel_domain_split").fingerprint

    cached_rows = []

    def _check_ranks():
        for row in probe["ranks"]:
            path = out / f"cache/rank_{row['rank']}.json"
            if not path.exists():
                raise ValueError(f"已有产物缺少rank {row['rank']}的来源缓存。")
            cached = load_json(path)
            cached_rows.append(cached)
            if cached["fingerprint"] != fingerprint([Path(row[k]) for k in ("trace", "metadata", "info")]):
                raise ValueError("来源文件指纹改变，不能收编已有产物。")
        timeline_training_module = import_module("timeline_training")
        micro_configuration = timeline_training_module.micro_configuration
        argument = timeline_training_module.ARGUMENT

        current = micro_configuration(Path(probe["profiling"]), cached_rows, probe["log_dir"])
        numbered = {
            (str(r["rank"]), str(r["step"]))
            for r in pp.get("compute_regions", [])
            if r.get("basis", "").endswith("非交错流水线F/B调用顺序")
        }
        if current["expected_mbn"] is not None:
            for scope, count in pp.get("enrichment_stats", {}).get("phase_counts", {}).items():
                if tuple(scope.split(":")) in numbered and (
                    count["f"] != current["expected_mbn"] or count["b"] != current["expected_mbn"]
                ):
                    raise ValueError("当前日志MBN与已有推断micro编号不符，必须重新处理。")
        for item in pp.get("micro_configuration", {}).get("sources", []):
            path = Path(item["file"])
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
            match = argument.match(lines[item["line"] - 1]) if len(lines) >= item["line"] else None
            if not match or match[1] != item["key"] or match[2] != item["value"]:
                raise ValueError("micro配置日志改变，不能收编已有产物。")

    _check_ranks()


def _print_status(result, mode, out, html):
    """Print the final workflow and report locations for the caller."""
    print(
        json.dumps(
            {
                "status": result["status"],
                "mode": mode,
                "workflow": str(out / "workflow.json"),
                "html": str(html),
            },
            ensure_ascii=False,
        )
    )


def run(argv=None):
    """Coordinate the workflow and record its final status."""

    def _parse_options():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--profiling", type=Path)
        p.add_argument("--log-dir", type=Path)
        p.add_argument("--output-dir", type=Path)
        p.add_argument("--html", type=Path)
        p.add_argument("--step")
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--domain-roles", type=Path)
        p.add_argument("--communication-only", action="store_true")
        p.add_argument("--stack-reference", type=Path)
        p.add_argument("--refresh", action="store_true")
        p.add_argument("--reindex", action="store_true")
        p.add_argument("--render-only", action="store_true")
        p.add_argument("--validate-only", action="store_true")
        p.add_argument("--adopt-existing", action="store_true")
        p.add_argument("--payload-from-html", type=Path)
        p.add_argument("--validation", choices=["standard", "deep", "off"], default="standard")
        p.add_argument("--browser-check", action="store_true")
        a = p.parse_args(argv)
        if a.render_only and a.validate_only:
            p.error("render-only与validate-only不能同时使用")
        if a.stack_reference and (
            a.render_only or a.validate_only or a.communication_only or a.adopt_existing
        ):
            p.error("--stack-reference 需要正常运行完整训练并行时间轴")
        if a.workers < 1:
            p.error("--workers必须大于0")
        if not a.profiling and not (a.output_dir and (a.render_only or a.validate_only)):
            p.error("需要--profiling，或output-dir配合render-only/validate-only")
        return a

    a = _parse_options()
    started = time.perf_counter()

    def _prepare_validation():
        validation_key = (
            code_key(FEATURE / "script", ["validate_parallel.py", "free_boundaries.py"])
            + ":"
            + a.validation
            + ":"
            + str(a.communication_only)
        )
        validation = None
        if a.validation != "off":
            if (
                mode in ("cache_hit", "adopted")
                and previous.get("input_states") == states
                and outputs_match(previous.get("output_states", []))
                and previous.get("validation_code") == validation_key
                and (out / "validation.json").exists()
            ):
                validation = load_json(out / "validation.json")
            else:
                with progress.stage("validate"):
                    validation = validate(out, a.validation == "deep", a.communication_only)
            if not validation["passed"]:
                print(
                    f"WARNING 时间轴数据校验有差异，详见 validation.json：{validation['errors'][:5]}",
                    file=sys.stderr,
                )
        with progress.stage("render"):
            render(out, html, a.payload_from_html)
        if a.browser_check:
            check_html = import_module("browser_check").check_html

            with progress.stage("browser_check"):
                check_html(html, out)
        caps = capabilities(out, probe, a.communication_only, validation)
        caps["data_validation"] = (
            {"status": "not_requested", "reason": "本次未请求校验。"}
            if validation is None
            else {
                "status": "complete" if validation["passed"] else "partial",
                "reason": "数据校验通过。"
                if validation["passed"]
                else "WARNING 时间轴数据校验有差异，详见 validation.json。",
            }
        )
        caps["browser_check"] = {
            "status": "complete" if a.browser_check else "not_requested",
            "reason": "浏览器验证通过。" if a.browser_check else "未请求浏览器验证。",
        }
        status = (
            "partial"
            if any(
                v["status"] not in ("complete", "not_requested", "not_applicable") for v in caps.values()
            )
            else "complete"
        )
        stats = load_json(out / "unified_summary.json")["stats"]
        statistics = {
            k: stats.get(k) for k in ("event_count", "by_kind", "by_domain", "rank_count", "phase_markers")
        }
        if validation:
            statistics.update(
                stack_available_percent=validation.get("stack_available_percent"),
                stack_ratio_scope=validation.get("stack_ratio_scope"),
            )
        if (out / "operator_details.meta.json").exists():
            statistics["operator_details"] = load_json(out / "operator_details.meta.json")["stats"]
        progress.timings["total"] = round(time.perf_counter() - started, 4)
        artifacts = {
            "html": str(html),
            "report": str(out / "unified_report.json"),
            "validation": str(out / "validation.json"),
            "summary_json": str(out / "unified_summary.json"),
            "free_boundaries": str(out / "free_boundaries.json"),
            "operator_details": str(out / "operator_details.json"),
            "operator_details_validation": str(out / "operator_details_validation.json"),
        }
        return artifacts, caps, statistics, status, validation_key

    def _build_timeline(hit):
        if not hit:
            # Derived caches must follow rule changes. Raw indices remain reusable unless reindex is explicit.
            if (
                a.refresh
                or a.reindex
                or (previous.get("analysis_code") and previous["analysis_code"] != analysis_code)
            ):
                for folder, pattern in [
                    ("cache", "rank_*.json"),
                    ("domain_cache", "communication_rank_*.json"),
                    ("timeline_cache", "rank_*.json.gz"),
                ]:
                    for file in (out / folder).glob(pattern):
                        file.unlink()
            if a.reindex:
                for file in (out / "timeline_cache").glob("raw_rank_*.json.gz"):
                    file.unlink()
            main = import_module("parallel_domain_split").main
            enabled = import_module("worker_budget").enabled

            if enabled("PIPELINE"):
                os.environ["HYPERINSIGHT_STREAM_REVISION"] = (
                    str(time.time_ns()) if a.refresh or a.reindex else analysis_code
                )
            command = [
                "--profiling",
                probe["profiling"],
                "--output-dir",
                str(out),
                "--html",
                str(out / ".analysis.html"),
                "--allow-partial",
                "--no-html",
                "--workers",
                str(a.workers),
                "--log-dir",
                probe["log_dir"],
            ]
            if a.step:
                command += ["--step", a.step]
            if a.domain_roles:
                command += ["--domain-roles", str(a.domain_roles)]
            if a.communication_only:
                command += ["--communication-only"]
            if a.stack_reference:
                command += ["--stack-reference", str(a.stack_reference.resolve())]
            with progress.stage("analyze"), capture_logs(out):
                try:
                    main(command)
                except SystemExit as exc:
                    raise RuntimeError(f"核心解析器退出({exc.code})，详见analysis.log。") from exc

    def _validate_outputs():
        nonlocal previous, result
        with progress.stage("validate" if a.validate_only else "render"):
            result = (
                validate(
                    out,
                    a.validation == "deep",
                    a.communication_only or previous.get("options", {}).get("communication_only", False),
                )
                if a.validate_only
                else render(out, html, a.payload_from_html)
            )
        # Lightweight semantic refresh can change counts during render-only;
        # delivery summaries must describe the actual current report.
        current = load_json(out / "unified_summary.json")["stats"]
        previous = dict(previous)
        previous["statistics"] = {
            key: current.get(key)
            for key in ("event_count", "by_kind", "by_domain", "rank_count", "phase_markers")
        }
        if (out / "operator_details.meta.json").exists():
            previous["statistics"]["operator_details"] = load_json(out / "operator_details.meta.json")[
                "stats"
            ]
        if (out / "validation.json").exists():
            checked = load_json(out / "validation.json")
            previous["statistics"].update(
                stack_available_percent=checked.get("stack_available_percent"),
                stack_ratio_scope=checked.get("stack_ratio_scope"),
            )
        previous["capabilities"] = dict(previous.get("capabilities", {}))
        previous["capabilities"]["communication"] = {
            "status": "complete",
            "reason": str(current.get("by_domain", {})),
        }
        unresolved = (
            load_json(out / "domains/unresolved/report.json")
            if (out / "domains/unresolved/report.json").exists()
            else {"events": []}
        )
        previous["capabilities"]["domain_semantics"] = {
            "status": "partial" if unresolved["events"] else "complete",
            "reason": f"{len(unresolved['events'])}个事件保留未确认域；已保留在统一图中",
            "needs_agent": bool(unresolved["events"]),
            "action": "按需核对未确认域的来源，不按组大小猜测。",
        }
        finish_action(
            out,
            previous,
            "功能2：5D并行通信图",
            {"html": str(html)} if a.render_only else {"validation": str(out / "validation.json")},
            progress.timings,
            "render_only" if a.render_only else "validate_only",
            result.get("passed") is not False,
        )
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 2 if result.get("passed") is False else 0

    def _prepare_output(exc):
        nonlocal out, status
        out = (
            FEATURE / "output/last_failure"
            if getattr(exc, "output_unsafe", False)
            else a.output_dir or FEATURE / "output/last_failure"
        ).resolve()
        out.mkdir(parents=True, exist_ok=True)
        status = getattr(exc, "status", "error")
        write_delivery(
            out,
            "功能2：5D并行通信图",
            status,
            {
                "input_or_execution": {
                    "status": status,
                    "reason": str(exc),
                    "needs_agent": status == "unsupported",
                    "action": "补充TEXT导出或扩展格式适配器；不要伪造事件。",
                }
            },
            {},
            {},
            mode="failed",
        )
        print(str(exc), file=sys.stderr)
        return 3 if status == "unsupported" else 2

    def _load_sources():
        good = [r for r in probe["ranks"] if Path(r["metadata"]).is_file() and Path(r["trace"]).is_file()]
        probe["issues"] += [
            {"rank": r["rank"], "reason": "缺少组元数据或TEXT trace，该卡未补造数据"}
            for r in probe["ranks"]
            if r not in good
        ]
        if not good:
            raise InputProblem("没有具备trace_view.json、profiler_info和元数据的采集卡；请提供TEXT导出。")

    def _match_cache():
        return (
            not (a.refresh or a.reindex)
            and previous.get("analysis_key") == key
            and outputs_match(previous.get("output_states", []))
        )

    try:
        probe = normalize_input(a.profiling, a.log_dir) if a.profiling else None
        out = (a.output_dir or default_output(FEATURE, probe)).resolve()
        html = (a.html or out / "report.html").resolve()
        if probe:
            ensure_output_paths(probe, out, html)
        out.mkdir(parents=True, exist_ok=True)
        progress = Progress(out)
        render = import_module("render_parallel").render
        validate = import_module("validate_parallel").validate

        with lock_file(out / ".workflow.lock"):
            manifest = out / "analysis_manifest.json"
            previous = (
                load_json(manifest)
                if manifest.exists()
                else load_json(out / "workflow.json")
                if (out / "workflow.json").exists()
                else {}
            )
            if a.render_only or a.validate_only:
                return _validate_outputs()
            _load_sources()
            states = input_states(
                probe, [str(path.resolve()) for path in (a.domain_roles, a.stack_reference) if path]
            )
            options = {
                "step": a.step,
                "domain_roles": load_json(a.domain_roles) if a.domain_roles else {},
                "communication_only": a.communication_only,
            }
            sys.path.append(str(FEATURE.parents[1]))
            current = import_module("hyper_evidence").current

            options["run_evidence"] = digest(current())
            if a.stack_reference:
                options["stack_reference_sha256"] = hashlib.sha256(
                    a.stack_reference.read_bytes()
                ).hexdigest()
            analysis_code = code_key(FEATURE / "script", CORE)
            key = digest({"inputs": states, "options": options, "code": analysis_code})
            hit = _match_cache()
            mode = "cache_hit" if hit else "generated"
            if a.adopt_existing:
                adopt(out, probe, a)
                hit = True
                mode = "adopted"
            if hit:
                progress.emit("analyze", "cache_hit", mode=mode)
            _build_timeline(hit)
            artifacts, caps, statistics, status, validation_key = _prepare_validation()
            if not a.communication_only and (out / "streams/stack_reference.json").is_file():
                artifacts["stack_reference"] = str(out / "streams/stack_reference.json")
            result = write_delivery(
                out,
                "功能2：5D并行通信图",
                status,
                caps,
                artifacts,
                progress.timings,
                mode=mode,
                statistics=statistics,
                input={
                    "requested_path": probe["requested_path"],
                    "profiling": probe["profiling"],
                    "log_dir": probe["log_dir"],
                },
                analysis_key=key,
                analysis_code=analysis_code,
                input_states=states,
                options=options,
                output_states=outputs_state(out),
                validation_code=validation_key,
            )
            _print_status(result, mode, out, html)
            return 0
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
        return _prepare_output(exc)


if __name__ == "__main__":
    raise SystemExit(run())
