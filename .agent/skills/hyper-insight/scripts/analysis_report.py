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
"""Re-render a trusted timeline, checking annotations against its own device events."""

from importlib import import_module
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from assemble_report import SECTIONS, with_assistant

sys.path.insert(0, str(Path(__file__).resolve().parent / "features/parallel/script"))
decode_report = import_module("timeline_payload").decode_report


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_text(value):
    """Reject oversized messages and sensitive content."""
    if (
        not isinstance(value, str)
        or len(value) > 16000
        or re.search(
            r"(?i)(?:/(?:home|root|mnt|users|tmp)/|[a-z]:\\|\bbearer\s|\bsk-[\w-]{8}|"
            r"(?:cookie|authorization|api[-_ ]?key|password|access[_-]?token)\s*[:=]|-----BEGIN .*PRIVATE KEY)",
            value,
        )
    ):
        raise ValueError("存在未脱敏或超长的文本")
    return value


def payload(html, name):
    marker = f'<script type="application/json" id="{name}">'
    if html.count(marker) != 1:
        raise ValueError(f"缺少或重复的数据段：{name}")
    start = html.index(marker) + len(marker)
    return html[start : html.index("</script>", start)]


def resolve_scopes(text, report, events):
    """Validate copied selections against the report event index."""
    lines = re.findall(r"^证据范围: (.+)$", text, re.MULTILINE)
    if len(lines) > 16:
        raise ValueError("区间过多")
    scopes = []

    def _validate_interval():
        if (
            query["report"] != report
            or not -1e18 < start < end < 1e18
            or not isinstance(lanes, list)
            or not lanes
            or not all(
                isinstance(lane, list)
                and len(lane) == 2
                and isinstance(lane[0], int)
                and lane[1] in ("communication", "compute", "free", "copy", "uncovered_communication")
                for lane in lanes
            )
            or not isinstance(refs, list)
            or not isinstance(query["count"], int)
            or not 0 <= len(refs) <= min(query["count"], 24)
            or len(set(refs)) != len(refs)
        ):
            raise ValueError("区间不合法")
        items = []
        for ref in refs:
            event = events[ref]
            if (
                str(event["step"]) != query["step"]
                or [int(event["rank"]), event["kind"]] not in lanes
                or float(event["start_us"]) >= end
                or float(event["end_us"]) <= start
            ):
                raise ValueError("事件不在所选区间")
            items.append(event)
        return items

    for line in lines:
        query = json.loads(line)
        start, end, refs = query["start"], query["end"], query["refs"]
        lanes = query["lanes"]
        items = _validate_interval()
        direction, domain, instance = (query.get(key, "") for key in ("direction", "domain", "instance"))
        if (
            not re.fullmatch(r"(?:S[1-6]|M[123])?", direction)
            or domain not in ("", "DP", "TP", "CP", "EP", "PP")
            or not re.fullmatch(r"[\w.-]{0,96}", instance)
        ):
            raise ValueError("区间标签不合法")
        scopes.append(
            {
                "step": query["step"],
                "start": start,
                "end": end,
                "lanes": lanes,
                "count": query["count"],
                "direction": direction,
                "domain": domain,
                "instance": instance,
                "truncated": query["count"] > len(items),
                "events": items,
            }
        )
    safe_text(json.dumps(scopes, ensure_ascii=False, allow_nan=False))
    return scopes


def event_index(html, report=None):
    """Index the event fields needed for selection validation."""
    if report is None:
        report = decode_report(payload(html, "pp-schedule-data"))
    fields = (
        "event_id",
        "rank",
        "step",
        "kind",
        "name",
        "start_us",
        "end_us",
        "op_type",
        "domain",
        "wait_us",
        "input_shapes",
    )
    result = {
        str(event["event_id"]): {key: event[key] for key in fields if key in event}
        for event in report["events"]
    }
    if len(result) != len(report["events"]):
        raise ValueError("重复事件引用")
    return result


def selection_evidence(html: str, text: str) -> list[dict]:
    """Validate copied ranges against this timeline without starting a service."""
    encoded = payload(html, "pp-schedule-data")
    if not re.search(r"^证据范围: .+", text, re.MULTILINE):
        raise ValueError("请在时间轴框选后按 C，保留完整的证据范围行")
    return resolve_scopes(text, digest(encoded), event_index(html))


def embed(html, info):
    original = payload(html, "pp-analysis-data")
    encoded = json.dumps(info, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    marker = 'id="pp-analysis-data">'
    return html.replace(marker + original + "</script>", marker + encoded + "</script>", 1)


def checked(report, review):
    """Validate review annotations against the decoded timeline."""
    events = {str(event["event_id"]): event for event in report["events"]}
    if len(events) != len(report["events"]):
        raise ValueError("时间线事件 ID 重复")
    groups = {str(group["group_id"]): group for group in report.get("groups", [])}
    seen = set()
    result = []

    def _validate_group():
        if group is not None:
            catalog = groups[str(group)]
            if rank not in map(int, catalog.get("members", [])) or (
                domain
                and domain
                not in (catalog.get("domain", catalog.get("kind")), *catalog.get("domain_aliases", []))
            ):
                raise ValueError("通信组不匹配")
        if kind == "communication" and any(
            (group is not None and str(item.get("group_id")) != str(group))
            or (
                domain
                and domain
                not in (
                    item.get("domain") or groups.get(str(item.get("group_id")), {}).get("domain"),
                    *item.get("domain_aliases", []),
                )
            )
            for item in selected
        ):
            raise ValueError("通信事件归属不匹配")
        result.append(
            {
                "direction": case.split(".")[0],
                "domain": domain,
                "id": identity,
                "step": str(record["step"]),
                "rank": rank,
                "kind": kind,
                "group": group,
                "start": start,
                "end": end,
                "refs": list(map(str, refs)),
                "source": record["source"],
                "reviewed": record.get("reviewed") is True,
                "evidence": record["evidence"],
                "conclusion": safe_text(record.get("conclusion", "")),
                "advice": safe_text(record.get("advice", "")),
                "pair": safe_text(record.get("pair", "")),
                "control": review.get("mode") == "B" and not record.get("residual", False),
            }
        )

    def _validate_case():
        if not re.fullmatch(r"S[1-6]|M[13]|M2\.(?:DP|TP|CP|EP|PP)", case):
            raise ValueError("未知优化方向")
        if not re.fullmatch(r"[\w.-]{1,96}", identity) or identity in seen or not record["boxes"]:
            raise ValueError("无效实例或缺少框")
        seen.add(identity)
        if record["source"] not in ("manual", "rule", "ai") or not safe_text(record["evidence"]).strip():
            raise ValueError("请提供标注来源和证据")

    for record in review["instances"]:
        case, identity = record["case"], record["id"]
        _validate_case()
        domain = case.partition(".")[2]
        for refs in record["boxes"]:
            if not isinstance(refs, list) or not refs or len(set(refs)) != len(refs):
                raise ValueError("无效事件列表")
            selected = [events[str(ref)] for ref in refs]
            first = selected[0]
            rank, kind = int(first["rank"]), first["kind"]
            if any(
                (str(item["step"]), int(item["rank"]), item["kind"]) != (str(record["step"]), rank, kind)
                for item in selected
            ):
                raise ValueError("每个框必须属于同一步、同卡和同类泳道")
            start = min(float(item["start_us"]) for item in selected)
            end = max(float(item["end_us"]) for item in selected)
            if not math.isfinite(end - start) or end <= start:
                raise ValueError("时间边界无效")
            group = record.get("group_id")
            _validate_group()
    return result


def upgrade(html, review=None):
    """Upgrade."""
    timeline_section = import_module("render_parallel").timeline_section

    encoded = payload(html, "pp-schedule-data")
    info = {"report": digest(encoded), "boxes": []}
    if review is not None:
        if review["sha256"] != digest(html):
            raise ValueError("标注与报告版本不一致")
        info["boxes"] = checked(decode_report(encoded), review)
    elif 'id="pp-analysis-data"' in html:
        previous = json.loads(payload(html, "pp-analysis-data"))
        if previous.get("report") == info["report"]:
            info = previous
    section = timeline_section(
        encoded,
        payload(html, "parallel-presentation-data"),
        payload(html, "operator-details-data"),
        json.loads(payload(html, "parallel-layer-data")),
    )
    start, end = SECTIONS["parallel"]
    if html.count(start) != 1 or html.count(end) != 1:
        raise ValueError("仅支持带统一时间轴的正式报告")
    return embed(
        with_assistant(html[: html.index(start) + len(start)] + section + html[html.index(end) :]), info
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--index", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument(
        "--selection", metavar="FILE", help="只读核对时间轴选区，输入 UTF-8 文件或用 - 从标准输入读取"
    )
    args = parser.parse_args()
    if args.selection is not None and args.index:
        parser.error("--index 仅用于生成报告副本")
    try:
        if args.selection is not None:
            if args.selection == "-":
                data = sys.stdin.buffer.read(65537)
            else:
                with Path(args.selection).open("rb") as stream:
                    data = stream.read(65537)
            if len(data) > 65536:
                raise ValueError("选区文本超过 64 KiB，请分批查询")
            scopes = selection_evidence(args.html.read_text(encoding="utf-8"), data.decode("utf-8-sig"))
            print(json.dumps(scopes, allow_nan=False))
            return
        review = json.loads(args.index.read_text(encoding="utf-8")) if args.index else None
        result = upgrade(args.html.read_text(encoding="utf-8"), review)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(result)
        print("已导入标注框：", len(json.loads(payload(result, "pp-analysis-data"))["boxes"]))
    except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
        parser.error(
            str(error) if isinstance(error, ValueError) else "请检查输入文件、事件引用及目标文件是否已存在"
        )


if __name__ == "__main__":
    main()
