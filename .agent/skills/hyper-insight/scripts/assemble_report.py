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
"""Assemble rendered feature sections into a fresh, self-contained HTML report.

Only consumes the outputs of the bundled Python renderers. Does not read the
previous destination HTML or ask an agent to generate markup.
"""

import argparse
import base64
import gzip
import hashlib
import io
from html import escape
import json
import os
from pathlib import Path
import re

OFFLINE_POLICY = (
    '<meta http-equiv="Content-Security-Policy" content="connect-src \'none\'; '
    "img-src data: blob:; object-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none'\">"
)

SECTIONS = {
    "overview": ("<!-- MSINSIGHT:rank-step-time:START -->", "<!-- MSINSIGHT:rank-step-time:END -->"),
    "parallel": ("<!-- MSINSIGHT:pp-schedule:START -->", "<!-- MSINSIGHT:pp-schedule:END -->"),
    "operator": ("<!-- MSINSIGHT:operator-details:START -->", "<!-- MSINSIGHT:operator-details:END -->"),
}
PAYLOAD = re.compile(
    r'(<script type="application/json" id="(?:rank-step-time-data|pp-schedule-data|'
    r'parallel-presentation-data|operator-details-data|parallel-layer-data)">)(.*?)(</script>)',
    re.S,
)
NETWORK_GROUP = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}%[\w.-]+?_\d+_\d+_\d+")
WORKER_DIRECTORY = re.compile(r"(?<![\w.-])[\w.-]+_\d+_\d{12,}_ascend_(?:ms|pt)\b")
WATERMARK = re.compile(r"^(?:/\* 页面水印：[^\n]*|body::after\{[^\n]*data:image/svg\+xml[^\n]*)\n", re.M)
OPERATOR = re.compile(r'<script type="application/octet-stream" class="op-payload">(.*?)</script>', re.S)
REQUIRED_DATA = {
    "overview": {"rank-step-time-data"},
    "parallel": {
        "pp-schedule-data",
        "parallel-presentation-data",
        "operator-details-data",
        "parallel-layer-data",
    },
    "operator": set(),
}


def _invalid_section_count(content, end, features, name, start):
    """Invalid section count."""
    return content.count(start) != int(name in features) or content.count(end) != int(name in features)


def _check_operator_payload(content, begin, position, result):
    """Check operator payload."""
    blocks = list(OPERATOR.finditer(content, begin, position))
    if _invalid_operator_blocks(blocks):
        raise ValueError("算子详情压缩数据段缺失或重复")
    compressed = base64.b64decode(blocks[0][1], validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
        tail = b""
        while piece := stream.read(1024 * 1024):
            check_portable(tail + piece)
            tail = piece[-512:]
        if not tail:
            raise ValueError("算子详情数据为空")
    result["operator_gzip_blocks"] = 1


def _invalid_sections(content, features):
    """Invalid sections."""
    return (
        not features
        or set(features) - SECTIONS.keys()
        or OFFLINE_POLICY not in content
        or (not content.endswith("</body></html>"))
    )


def _invalid_event_count(count, size, timeline, value):
    """Invalid event count."""
    return (
        count != value["event_count"]
        or count != timeline["stats"]["event_count"]
        or size != value["uncompressed_bytes"]
    )


def _invalid_operator_blocks(blocks):
    """Invalid operator blocks."""
    return len(blocks) != 1


def check_portable(raw):
    if (
        any(marker in raw for marker in (b"/home/", b"/root/", b"/usr/local/", b"%eth"))
        or (b"_ascend_" in raw and WORKER_DIRECTORY.search(raw.decode("utf-8", errors="ignore")))
        or (b"%" in raw and NETWORK_GROUP.search(raw.decode("utf-8", errors="ignore")))
    ):
        raise ValueError("导出内容仍包含本机路径、采集目录或网口标识，请重新脱敏")


def unpack_checked(part):
    raw = gzip.decompress(base64.b64decode(part["data"], validate=True))
    if len(raw) != part["uncompressed_bytes"] or hashlib.sha256(raw).hexdigest() != part["sha256"]:
        raise ValueError("HTML 内嵌块长度或 SHA-256 不匹配")
    return raw


def inspect_html(content, features):
    """Verify embedded feature payloads and count timeline events."""
    if _invalid_sections(content, features):
        raise ValueError("离线 HTML 外壳或功能清单不完整")
    check_portable(content.encode("utf-8"))
    result: dict = {"features": [], "sha256_blocks": 0, "operator_gzip_blocks": 0}
    timeline = None
    position = 0
    for name, (start, end) in SECTIONS.items():
        if _invalid_section_count(content, end, features, name, start):
            raise ValueError(f"{name} 功能段缺失或重复")
        if name not in features:
            continue
        begin = content.index(start, position)
        position = content.index(end, begin)
        result["features"].append(name)
        found = set()
        for match in PAYLOAD.finditer(content, begin, position):
            identity = match[1].split('id="')[1].split('"')[0]
            if identity in found:
                raise ValueError("HTML 数据段重复：" + identity)
            found.add(identity)
            value = json.loads(match[2])

            def decode(part):
                raw = unpack_checked(part)
                check_portable(raw)
                result["sha256_blocks"] += 1
                return json.loads(raw)

            if identity == "pp-schedule-data":
                timeline = decode(value["metadata"])
                count = 0
                for part in value["event_chunks"]:
                    chunk = decode(part)
                    count += len(chunk) if isinstance(chunk, list) else chunk["count"]
                size = value["metadata"]["uncompressed_bytes"] + sum(
                    part["uncompressed_bytes"] for part in value["event_chunks"]
                )
                if _invalid_event_count(count, size, timeline, value):
                    raise ValueError("时间轴分块事件数或总字节数与元数据不符")
                result["timeline_events"] = count
            elif identity == "operator-details-data":
                decode(value)
            elif identity == "parallel-layer-data":
                for item in value:
                    if isinstance(item, dict) and "uncompressed_bytes" in item:
                        decode(item)
        if found != REQUIRED_DATA[name]:
            raise ValueError(f"{name} 功能数据段不完整")
        if name == "operator":
            _check_operator_payload(content, begin, position, result)
    return result, timeline


def with_assistant(html):
    if OFFLINE_POLICY not in html:
        html = html.replace("<head>", "<head>" + OFFLINE_POLICY, 1)
    start, end = "<!-- MSINSIGHT:assistant:START -->", "<!-- MSINSIGHT:assistant:END -->"
    if start in html:
        html = html[: html.index(start)] + html[html.index(end) + len(end) :]
    template = Path(__file__).parent / "features/parallel/script/analysis_dock.html"
    return html.replace("<body>", "<body>" + start + template.read_text(encoding="utf-8") + end, 1)


def portable_section(section, aliases):
    """Prepare a standalone report section for measurement."""
    patterns = []
    for root, label in sorted(aliases.items(), key=lambda item: len(str(item[0])), reverse=True):
        parts = re.split(r"[/\\]", str(Path(root).resolve()))
        regex = r"[/\\]".join(re.escape(part) for part in parts)
        patterns.append(
            (re.compile(regex + r'(?=$|[\\/\s"\'<>:;,])', re.I if os.name == "nt" else 0), label)
        )

    def clean(value):
        if isinstance(value, str):
            if "%" in value:
                value = NETWORK_GROUP.sub(
                    lambda match: "pp-link-" + hashlib.sha256(match[0].encode()).hexdigest()[:16], value
                )
            if "_ascend_" in value:
                value = WORKER_DIRECTORY.sub(
                    lambda match: "worker-" + hashlib.sha256(match[0].encode()).hexdigest()[:12], value
                )
            for pattern, label in patterns:
                value = pattern.sub(lambda _, replacement=label: replacement, value)
            return value
        if isinstance(value, list):
            return [clean(item) for item in value]
        if not isinstance(value, dict):
            return value
        if (
            isinstance(value.get("data"), str)
            and isinstance(value.get("sha256"), str)
            and isinstance(value.get("uncompressed_bytes"), int)
        ):
            raw = json.loads(unpack_checked(value))
            sanitized = clean(raw)
            if sanitized == raw:
                return value
            packed = json.dumps(sanitized, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return {
                **value,
                "data": base64.b64encode(gzip.compress(packed, mtime=0)).decode("ascii"),
                "sha256": hashlib.sha256(packed).hexdigest(),
                "uncompressed_bytes": len(packed),
            }
        result = {clean(key): clean(item) for key, item in value.items()}
        if "metadata" in result and "event_chunks" in result:
            result["uncompressed_bytes"] = result["metadata"]["uncompressed_bytes"] + sum(
                part["uncompressed_bytes"] for part in result["event_chunks"]
            )
        return result

    def replace(match):
        data = json.dumps(clean(json.loads(match[2])), ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        return match[1] + data + match[3]

    section = WATERMARK.sub("", section)
    return PAYLOAD.sub(replace, section) if patterns or "%eth" in section else section


def assemble(feature_pages, html, aliases=None, audit=None):
    """Validate sections in canonical order and atomically publish one fresh page."""
    unknown = set(feature_pages) - set(SECTIONS)
    if unknown or not feature_pages:
        raise ValueError("需要至少一个有效功能页面；未知功能：" + str(sorted(unknown)))
    blocks = []
    for name, (start, end) in SECTIONS.items():
        if name not in feature_pages:
            continue
        text = Path(feature_pages[name]).read_text(encoding="utf-8")
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f"{name}功能段标记缺失或重复：{feature_pages[name]}")
        a = text.index(start)
        b = text.index(end)
        if b <= a:
            raise ValueError(f"{name}功能段标记顺序错误")
        section = text[a : b + len(end)]
        for token in (
            "__DATA__",
            "__SUMMARY__",
            "__DETAILS__",
            "__DETAIL_UI__",
            "__COLUMN_UI__",
            "__LAYER_DATA__",
            "__INTERACTION_UI__",
            "__MINDSTUDIO_MARKERS__",
            "__OPERATOR_PAYLOAD__",
            "__OPERATOR_SCRIPT__",
            "__ASSISTANT_UI__",
            "__ASSISTANT_CHAT__",
        ):
            if token in section:
                raise ValueError(f"{name}功能模板尚未完成注入：{token}")
        blocks.append(portable_section(section, aliases or {}))
    # Match the feature renderers' document shell.
    title = escape("HyperInsight 分析报告")
    content = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>body{{margin:0;background:#f5f7fa}}</style>"
        "</head><body>" + "\n".join(blocks) + "</body></html>"
    )
    content = with_assistant(content)
    checks, timeline = inspect_html(content, feature_pages)
    if audit is not None:
        audit(checks, timeline)
    html = Path(html).expanduser().resolve()
    html.parent.mkdir(parents=True, exist_ok=True)
    temp = html.with_name("." + html.name + f".{os.getpid()}.tmp")
    try:
        temp.write_bytes(content.encode("utf-8"))
        temp.replace(html)
    finally:
        temp.unlink(missing_ok=True)
    return {
        "html": str(html),
        "features": checks["features"],
        "integrity": checks,
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "bytes": html.stat().st_size,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overview", type=Path)
    p.add_argument("--parallel", type=Path)
    p.add_argument("--operator", type=Path)
    p.add_argument("--html", type=Path, required=True)
    args = p.parse_args()
    try:
        result = assemble(
            {key: value for key, value in vars(args).items() if key in SECTIONS and value}, args.html
        )
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
