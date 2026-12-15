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

"""以追加方式记录实验阶段和评测结果。"""

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from util import evaluation_failure, passed


def attempt_number(attempt_id: str | None) -> int | None:
    """从尝试标识提取轮次编号，基线和最终审计没有轮次。"""
    return int(attempt_id.removeprefix("attempt-")) if attempt_id else None


def _message(error: object) -> str:
    """将多行错误压缩为简短的单行摘要，完整堆栈留在运行日志中。"""
    return " ".join(str(error).split())[:400] or type(error).__name__


class Progress:
    """每行追加一条独立的 JSON 事件。"""

    def __init__(self, output: Path, run_id: str | None = None):
        """绑定实验目录，准备阶段允许暂时没有运行 ID。"""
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
        """返回实验根目录下的进度日志路径。"""
        return self.output / "progress.jsonl"

    def write(self, stage: str, status: str, **fields) -> None:
        """仅追加本次事件，写入失败时向标准错误报告并保留已有记录。"""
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
        """成对记录阶段开始和结束，区分正常完成、异常失败及人工中止。"""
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
    """提取本次任务的执行信息和有效指标，忽略失败评分的占位值。"""
    item = next(iter(report.get("items") or ()), {})
    calls = reversed(item.get("calls") or ())
    executions = (call.get("execution") or {} for call in calls)
    execution_id = next((call.get("execution_id") for call in executions if call.get("method") == "execute"), None)
    fields = dict(execution_id=execution_id, snapshot_id=report.get("snapshot_id"))
    measurements = (item.get("public_feedback") or {}).get("measurements") or {}
    valid = passed(report)
    metrics = report.get("metrics", {}) if valid else {}
    if not valid:
        fields.update(status="failed", error=_message(evaluation_failure(report)))
    elif report["split"] != "train":
        fields.update(
            mfu=metrics["mfu_percent"],
            step_s=metrics["step_seconds"],
            precision=measurements.get("precision_status"),
        )

    # 评分被拒时框架会将指标置零，仍可从原始测量中读取真实峰值。
    if valid:
        fields["peak_memory_gib"] = metrics["peak_device_memory_gib"]
        fields["peak_host_memory_gib"] = metrics["peak_host_memory_gib"]
    else:
        if measurements.get("peak_device_allocated_bytes"):
            fields["peak_memory_gib"] = measurements["peak_device_allocated_bytes"] / 2**30
        if measurements.get("peak_rank_host_rss_bytes"):
            fields["peak_host_memory_gib"] = measurements["peak_rank_host_rss_bytes"] / 2**30
    return fields


def session_id(runtime, key: str, *, allow_rejected: bool = False) -> str | None:
    """从框架归档的算子输入中读取 Agent 会话 ID。"""
    try:
        artifact = runtime.artifact(key, "agentic-input", allow_rejected=allow_rejected)
        return artifact.get("session_id") if artifact else None
    except Exception as exc:
        # 算子可能在产物归档前失败，缺少会话 ID 时仍需保留原始错误。
        print(f"Cannot read session for {key}: {exc}", file=sys.stderr)
        return None
