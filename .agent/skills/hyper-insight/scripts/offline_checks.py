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
"""Recheck a local analysis without executing HTML, reading training inputs or calling an agent."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import zlib

from assemble_report import inspect_html


def _report_missing_peaks(unresolved, result, actions):
    """Report missing peaks."""
    missing = sorted(
        int(key.split(".")[1]) for key in unresolved if key.startswith("rank.") and key.endswith(".显存")
    )
    if missing:
        result["missing_peak_ranks"] = missing
        actions.append(f"{len(missing)} 卡显存峰值未确认；需同次逐卡峰值日志，不能用分配量替代。")


def _verify_framework(out, report, features, result, notes, actions):
    """Verify framework."""
    if report.get("run_evidence") and set(features) & {"parallel", "overview"}:
        fields = read(out / "evidence.json")["fields"]
        framework = fields["framework"]
        result["framework"] = {key: framework[key] for key in ("value", "status")}
        notes.append(f"框架：{framework['value']}（{framework['status']}）")
        unresolved = {
            key: item["status"]
            for key, item in fields.items()
            if item["status"] in ("unknown", "candidate", "conflict")
        }
        result["review"] = dict(sorted(Counter(unresolved.values()).items()))
        result["external_fields"] = sorted(
            key
            for key, item in fields.items()
            if item["requires_external_data"] and item["status"] == "confirmed"
        )
        _report_missing_peaks(unresolved, result, actions)
        if framework["status"] != "confirmed":
            actions.append("框架未自动确证；核对启动脚本、同次源码指纹或框架日志。")
        candidates = fields.get("phase.candidates", {}).get("value")
        if candidates:
            actions.append(f"{candidates} 个阶段候选仅有序列证据，需同次框架标记或直接调用栈。")
        if any(status == "conflict" and key != "free.differences" for key, status in unresolved.items()):
            actions.append("字段证据冲突，按 review_queue.json 核对采集步和同次运行指纹，不自动覆盖。")
        if unresolved:
            notes.append(
                "待核字段：" + "，".join(f"{key} {count}" for key, count in result["review"].items())
            )


def _verify_micro_regions(root, validation, timeline, result, notes, actions):
    """Verify micro regions."""
    if not timeline.get("analysis_options", {}).get("communication_only"):
        micro = micro_checks(timeline, read(root / "report.json"))
        result["micro"] = micro
        notes.append(
            f"微批区间 {micro['total']}，下发关联 {micro['dispatch']}，收发约束 {micro['bounded_compute']}，"
            f"其他 {micro['other']}，隐藏 {micro['hidden']}；完整路径 {micro['complete_flows']}/{micro['flows']}，"
            f"核对收发边界 {micro['fences']} 次。"
        )
        if micro["bounded_compute"]:
            notes.append("收发约束只定位计算范围，不证明逐算子归属。")
        if (
            micro["hidden"]
            or micro["other"]
            or micro["complete_flows"] < micro["flows"]
            or validation.get("incomplete_micro_scopes")
        ):
            actions.append("微批设备边界或路径不完整；补齐收发两端、同卡下发链和框架标记。")
        phases = timeline.get("phase_marker_stats") or {}
        result["phases"] = {
            key: phases.get(key)
            for key in ("recompute_segment_count", "framework_only_segment_count", "optimizer_count")
        }
        if phases:
            notes.append(
                f"重算段 {phases.get('recompute_segment_count')}，"
                f"其中仅框架证据 {phases.get('framework_only_segment_count')}；"
                f"优化器区间 {phases.get('optimizer_count')}。"
            )
        if phases.get("framework_only_segment_count"):
            actions.append("仅框架证据的重算不计为已证实的设备耗时；需补充重执行到设备算子的关联。")
        differences = sorted(
            {item["rank"] for item in validation.get("free_checks", []) if not item["passed"]}
        )
        result["free_difference_ranks"] = differences
        if differences:
            actions.append(
                f"Free 差异卡 {differences}；按 validation.json 的跨界事件核对 CSV 和 Step 裁剪口径。"
            )


def _verify_timeline(out, timeline, result, notes, actions):
    """Verify timeline."""
    if timeline is not None:
        root = out / "parallel"
        validation = read(root / "validation.json")
        stats = timeline["stats"]
        if not validation["passed"] or any(
            validation[key] != stats[key] for key in ("event_count", "by_kind", "by_domain")
        ):
            raise ValueError("时间轴校验未通过，或实际 HTML 与校验数据不一致，请重新解析")
        purposes = (
            read(root / "communication_purposes.json")
            if (root / "communication_purposes.json").exists()
            else None
        )
        total = validation["raw_communication_events"]
        unknown = validation["unresolved_events"]
        unconfirmed = (
            purposes.get("用途未确认", 0)
            if purposes is not None and sum(purposes.values()) == total
            else None
        )
        groups = sum(bool(group.get("event_count")) for group in timeline["groups"])
        result["communication"] = {
            "ranks": stats["rank_count"],
            "active_groups": groups,
            "events": total,
            "by_domain": stats["by_domain"],
            "unresolved": unknown,
            "purpose_unknown": unconfirmed,
        }
        notes.append(f"{stats['rank_count']} 卡，{groups} 个活动组；通信 {total} 笔，未定域 {unknown} 笔。")
        if unknown:
            actions.append("未定域通信需核对组成员、初始化记录和网格映射，不能按组大小推定。")
        if unconfirmed is None:
            actions.append("缺同范围的通信用途统计；重新解析当前 Step，不能视为全部确认。")
        elif unconfirmed:
            actions.append(f"{unconfirmed} 笔用途未确认；共享通信组不证明用途，需逐事件调用栈或下发关联。")
        _verify_micro_regions(root, validation, timeline, result, notes, actions)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def micro_checks(timeline, pipeline):
    """Check microbatch intervals against pipeline transfers."""
    events = {event["event_id"]: event for event in pipeline["events"]}
    regions = timeline.get("compute_regions", [])
    counts: Counter[str] = Counter()
    for region in regions:
        if not region.get("displayable", True):
            counts["hidden"] += 1
            continue
        basis = region.get("display_evidence")
        if basis not in ("dispatch", "bounded_compute"):
            basis = "other"
        elif len(region.get("display_event_ids", [])) != 2:
            raise ValueError("微批标为设备区间但缺少首尾算子")
        counts[basis] += 1
        start = Decimal(str(region["display_start_us"]))
        end = Decimal(str(region["display_end_us"]))
        if end <= start:
            raise ValueError("微批显示区间无效")
        for field in ("receive_event_ids", "send_event_ids"):
            for identity in region.get(field, []):
                event = events.get(identity)
                if not event or any(str(event[key]) != str(region[key]) for key in ("rank", "step")):
                    raise ValueError("微批引用的 PP 事件不在同卡同 Step")
                if (
                    Decimal(str(event["end_us"])) > start
                    if field == "receive_event_ids"
                    else Decimal(str(event["start_us"])) < end
                ):
                    raise ValueError("微批显示越过已验证的 PP 收发边界")
                counts["fences"] += 1
    flows = timeline.get("micro_flows", [])
    return {
        "total": len(regions),
        "flows": len(flows),
        "complete_flows": sum(bool(row.get("complete")) for row in flows),
        **{key: counts[key] for key in ("dispatch", "bounded_compute", "other", "hidden", "fences")},
    }


def evaluate(out, report, integrity, timeline):
    """Collect report integrity checks and review actions."""
    result = {"schema_version": 1, "integrity": integrity}
    notes = []
    actions = []
    features = integrity["features"]
    if any(item.get("returncode") for item in report["features"]):
        actions.append("部分功能执行失败，核对对应功能日志；不能按完整报告交付。")
    if report.get("consistency_warnings"):
        actions.append("总览和时间轴不一致，核对同次采集、日志及缓存后重新解析。")
    _verify_framework(out, report, features, result, notes, actions)
    _verify_timeline(out, timeline, result, notes, actions)
    result["notes"] = notes
    result["actions"] = actions
    partial = (
        actions
        or result.get("review")
        or report.get("warnings")
        or any(item["status"] != "complete" for item in report["features"])
    )
    result["status"] = "partial" if partial else "complete"
    return result


def verify_existing(out):
    """Recheck a previously assembled offline report."""
    report = read(out / "workflow.json")
    assembly = report["assembly"]
    raw = Path(assembly["html"]).read_bytes()
    if len(raw) != assembly["bytes"] or hashlib.sha256(raw).hexdigest() != assembly["sha256"]:
        raise ValueError("整页长度或 SHA-256 与工作流不符")
    expected = [item["key"] for item in report["features"] if not item["returncode"]]
    if expected != assembly["features"]:
        raise ValueError("工作流功能清单与合并记录不一致")
    integrity, timeline = inspect_html(raw.decode("utf-8"), expected)
    return dict(evaluate(out, report, integrity, timeline), html_sha256=assembly["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path, help="可信的本地分析输出目录，可指定多个")
    args = parser.parse_args()
    failed = False
    for index, out in enumerate(args.outputs, 1):
        try:
            result = verify_existing(out)
        except (OSError, EOFError, KeyError, TypeError, ValueError, InvalidOperation, zlib.error) as error:
            failed = True
            reason = str(error) if error.__class__ is ValueError else "文件缺失、格式异常或压缩数据损坏"
            result = {"status": "error", "error": reason}
        print(json.dumps({"input_index": index, **result}, ensure_ascii=False))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
