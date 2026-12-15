# Copyright 2026 Huawei Technologies Co., Ltd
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

"""Append a human-readable progress event per stage transition."""

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from util import passed


def attempt_number(attempt_id: str | None) -> int | None:
    """Use the same numeric index for search and subsequent full verification."""
    return int(attempt_id.removeprefix("attempt-")) if attempt_id else None


def _message(error: object) -> str:
    return " ".join(str(error).split())[:400] or type(error).__name__


class Progress:
    """Append one JSON event per line."""

    def __init__(self, output: Path, run_id: str | None = None):
        self.output = output
        self.run_id = run_id

    @classmethod
    def create(cls, output: Path) -> "Progress":
        """初始化新实验，独占创建日志以防并发启动时混写。"""
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(output)
        progress = cls(output)
        progress.path.touch(exist_ok=False)
        return progress

    @property
    def path(self) -> Path:
        return self.output / "progress.jsonl"

    def write(self, stage: str, status: str, **fields) -> None:
        """Append a single event without reading or rewriting previous records."""
        event = dict(
            time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            stage=stage, status=status, run_id=self.run_id, **fields,
        )
        try:
            record = {key: value for key, value in event.items() if value is not None}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            with self.path.open("ab", buffering=0) as stream:
                stream.write(line.encode("utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            print(f"Cannot append progress event: {exc}", file=sys.stderr)

    @contextmanager
    def stage(self, name: str, **fields) -> Iterator[dict]:
        """Pair a start with its outcome, including exceptions and Ctrl-C."""
        started = time.monotonic()
        self.write(name, "started", **fields)
        result = {key: fields[key] for key in ("attempt", "session_id", "snapshot_id") if key in fields}
        try:
            yield result
            report = result.pop("report", None)
            if report is not None:
                result.update(evaluation_fields(report))
        except KeyboardInterrupt:
            result.update(status="stopped", reason="KeyboardInterrupt")
            raise
        except Exception as exc:
            result.update(status="failed", error=_message(exc))
            raise
        finally:
            result.pop("report", None)
            status = result.pop("status", "completed")
            self.write(name, status, duration_s=round(time.monotonic() - started, 3), **result)


def evaluation_fields(report: dict) -> dict:
    """Extract the single-task result, never interpreting a failure score as MFU."""
    item = next(iter(report.get("items") or ()), {})
    calls = reversed(item.get("calls") or ())
    executions = (call.get("execution") or {} for call in calls)
    execution_id = next((call.get("execution_id") for call in executions if call.get("method") == "execute"), None)
    fields = dict(execution_id=execution_id, snapshot_id=report.get("snapshot_id"))
    measurements = (item.get("public_feedback") or {}).get("measurements") or {}
    valid = passed(report)
    metrics = report.get("metrics", {}) if valid else {}
    if not valid:
        reason = item.get("reason") or report.get("warning") or report.get("reason") or "Evaluation failed"
        fields.update(status="failed", error=_message(reason))
    elif report.get("split") != "train":
        fields.update(mfu=metrics.get("mfu_percent"), step_s=metrics.get("step_seconds", measurements.get("step_seconds")),
                      precision=measurements.get("precision_status"))
    # 旧版报告和被拒绝的评分可从原始测量中恢复实际峰值。
    for field, metric, raw in (
        ("peak_memory_gib", "peak_device_memory_gib", "peak_device_allocated_bytes"),
        ("peak_host_memory_gib", "peak_host_memory_gib", "peak_rank_host_rss_bytes"),
    ):
        if metrics.get(metric):
            fields[field] = metrics[metric]
        elif measurements.get(raw):
            fields[field] = measurements[raw] / 2**30
    return fields


def session_id(runtime, key: str, *, allow_rejected: bool = False) -> str | None:
    """Read Co-RSI's session ID once the operator has archived its inputs."""
    try:
        artifact = runtime.artifact(key, "agentic-input", allow_rejected=allow_rejected)
        return artifact.get("session_id") if artifact else None
    except Exception as exc:
        # Failed operators can exit before committing their artifacts.
        print(f"Cannot read session for {key}: {exc}", file=sys.stderr)
        return None
