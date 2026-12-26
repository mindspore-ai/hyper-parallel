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
"""Read profiler trace records without shifting original event ordinals."""

from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import sys

import ijson

counters: Counter[str] = Counter()


def source_state(path):
    """Fingerprint source metadata without scanning entire traces."""
    path = path.resolve()
    stat = path.stat()
    state = {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }
    if path.name in ("trace_view.json", "mindspore.op_range"):
        state["ctime_ns"] = stat.st_ctime_ns
    if path.name == "profiler_metadata.json" or path.match("profiler_info*.json"):
        state["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return state


def public_source_state(state):
    return {key: state[key] for key in ("path", "size", "mtime_ns")}


def _timestamp(value):
    """Parse the timestamp of a trace record."""
    if isinstance(value, Decimal):
        return value.is_finite() and value >= 0
    if isinstance(value, int) and not isinstance(value, bool):
        return value >= 0
    if isinstance(value, str):
        try:
            return _timestamp(Decimal(value))
        except InvalidOperation:
            return False
    return False


def iter_trace(path, warnings=None):
    """Yield valid records from the trace stream."""
    counts = Counter()

    def _report_warnings():
        for reason, count in counts.items():
            message = f"{path.parent.parent.name}/{path.name}：{count} 条 {reason}"
            print(f"WARNING {message}", file=sys.stderr)
            if warnings is not None:
                warnings.append(message)

    def _normalize_fields():
        for key in ("cat", "name"):
            if key in event and not isinstance(event[key], str):
                counts[f"{key} 格式无效，忽略该字段"] += 1
                event[key] = ""

    def _read_prefix():
        nonlocal first
        while not first:
            chunk = stream.read(4096)
            if not chunk:
                raise ValueError(f"{path} 是空 trace")
            first = chunk.lstrip()

    with path.open("rb") as stream:
        counters["opens"] += 1
        first = b""
        _read_prefix()
        if first[:1] not in (b"[", b"{"):
            raise ValueError(f"{path} 不是 JSON trace")
        counters["read_bytes"] += stream.tell()
        stream.seek(0)
        prefix = "item" if first.startswith(b"[") else "traceEvents.item"
        try:
            for event in ijson.items(stream, prefix):
                if not isinstance(event, dict):
                    counts["非对象事件"] += 1
                    yield {}
                    continue
                phase = event.get("ph")
                if phase == "X" and not (_timestamp(event.get("ts")) and _timestamp(event.get("dur", 0))):
                    counts["起始时间或时长无效"] += 1
                    yield {}
                    continue
                if phase == "X" and "dur" not in event:
                    # Chrome Trace readers already treat omitted durations as zero.
                    event["dur"] = 0
                if phase in ("s", "t", "f") and (
                    not _timestamp(event.get("ts")) or "pid" not in event or "tid" not in event
                ):
                    counts["flow 端点信息无效"] += 1
                    yield {}
                    continue
                if event.get("args") is not None and not isinstance(event["args"], dict):
                    counts["args 格式无效，忽略该字段"] += 1
                    event["args"] = {}
                _normalize_fields()
                yield event
        except (ValueError, ijson.JSONError) as error:
            raise ValueError(f"{path} trace 解析失败或文件不完整：{error}") from error
        finally:
            counters["read_bytes"] += stream.tell()
            _report_warnings()
