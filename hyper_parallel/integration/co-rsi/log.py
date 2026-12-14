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
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any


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
        self.attempt: int | None = None
        self._attempt_result: dict | None = None

    def write(self, stage: str, status: str, **fields) -> None:
        """Append a single event without reading or rewriting previous records."""
        event = {
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "stage": stage,
            "status": status,
            "attempt": self.attempt,
            "run_id": self.run_id,
            **fields,
        }
        try:
            record = {key: value for key, value in event.items() if value is not None}
            line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            with (self.output / "progress.jsonl").open("ab", buffering=0) as stream:
                stream.write(line.encode("utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            print(f"Cannot append progress event: {exc}", file=sys.stderr)

    def optimization_session(self, attempt: str) -> str | None:
        """Find a session that exited before Co-RSI committed its artifacts."""
        try:
            data = (self.output / "progress.jsonl").read_text(encoding="utf-8")
        except OSError:
            return None
        decoder = json.JSONDecoder()
        session_id = None
        index = attempt_number(attempt)
        while data := data.lstrip():
            try:
                event, end = decoder.raw_decode(data)
            except ValueError:
                break
            data = data[end:]
            if (event.get("run_id"), event.get("attempt"), event.get("stage"), event.get("status")) == (
                self.run_id, index, "optimize", "session_started",
            ):
                session_id = event.get("session_id")
        return session_id

    @contextmanager
    def stage(self, name: str, **fields) -> Iterator[dict]:
        """Pair a start with its outcome, including exceptions and Ctrl-C."""
        started = time.monotonic()
        self.write(name, "started", **fields)
        result = {key: fields[key] for key in ("attempt", "session_id", "snapshot_id") if key in fields}
        try:
            yield result
        except KeyboardInterrupt:
            result.update(status="stopped", reason="KeyboardInterrupt")
            raise
        except Exception as exc:
            result.update(status="failed", error=_message(exc))
            raise
        finally:
            status = result.pop("status", "completed")
            if self._attempt_result is not None and name in ("train", "val") and status == "failed":
                self._attempt_result.update(status=status, error=result.get("error"))
            self.write(name, status, duration_s=round(time.monotonic() - started, 3), **result)

    @contextmanager
    def iteration(self, attempt_id: str) -> Iterator[dict]:
        """Keep all events for one serial attempt together, including rejected candidates."""
        self.attempt = attempt_number(attempt_id)
        try:
            with self.stage("attempt") as result:
                self._attempt_result = result
                yield result
        finally:
            self.attempt = None
            self._attempt_result = None

    def call(self, runtime: Any, operator: Any, *, key: str, stage_input: dict, **options) -> Any:
        """Log the operator result and preserve the original return value and exceptions."""
        stage = "train" if operator.stage == "rollout" else operator.stage
        with self.stage(stage, parent=stage_input.get("parent")) as result:
            try:
                value = runtime.call(operator, stage_input=stage_input, key=key, **options)
            finally:
                if stage in ("diagnose", "optimize"):
                    result["session_id"] = _session_id(runtime, key)

            if stage == "select":
                result["parent"] = value.parent_id
            elif stage == "train":
                result.update(self.evaluation(value))
                result["profile_reused"] = value.get("evaluation_id") != f"{stage_input['attempt']}:train"
            elif stage == "optimize":
                result["snapshot_id"] = value.get("snapshot_id")
            elif stage in ("filter", "gate"):
                result["accepted"] = value.accepted
                if not value.accepted:
                    result["reason"] = _message(value.reason)
            return value

    def evaluation(self, report: dict) -> dict:
        """Extract the single-task result, never interpreting a failure score as MFU."""
        item = next(iter(report.get("items") or ()), {})
        execution_id = None
        for call in reversed(item.get("calls") or []):
            execution = call.get("execution") or {}
            if execution.get("method") == "execute":
                execution_id = execution.get("execution_id")
                break
        fields = dict(execution_id=execution_id, snapshot_id=report.get("snapshot_id"))
        failed = not report.get("complete") or report.get("valid") != report.get("planned")
        if failed:
            reason = item.get("reason") or report.get("warning") or report.get("reason") or "Evaluation failed"
            fields.update(status="failed", error=_message(reason))
        elif report.get("split") != "train":
            feedback = item.get("public_feedback") or {}
            fields.update(
                mfu=report.get("metrics", {}).get("mfu_percent"),
                step_s=feedback.get("step_seconds"),
                precision=feedback.get("precision", {}).get("status"),
            )
        if execution_id and re.fullmatch(r"evaluation:[0-9a-f]{64}", execution_id):
            _read_trainer_log(self.output / "performance" / "benchmark" / execution_id / "trainer.log", fields)
        return fields


def _last_event(path: Path) -> dict:
    """Read the last event in either compact or indented logs."""
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        window = 4096
        while True:
            offset = max(0, size - window)
            stream.seek(offset)
            tail = stream.read(size - offset)
            # Only a top-level object starts with an unindented opening brace.
            start = tail.rfind(b"\n{") + 1
            if start or offset == 0:
                return json.loads(tail[start:])
            window *= 2


def log_agent_session(output: Path, session_id: str) -> None:
    """Attach a newly allocated worker session to the active serial operator."""
    # The controller waits in runtime.call while the worker starts. Only the
    # immediately preceding dispatch can identify this session's attempt.
    try:
        event = _last_event(output / "progress.jsonl")
        if event["stage"] in ("diagnose", "optimize") and event["status"] == "started":
            progress = Progress(output, event["run_id"])
            progress.write(event["stage"], "session_started", attempt=event["attempt"], session_id=session_id)
    except (OSError, IndexError, KeyError, TypeError, ValueError):
        # Standalone invocations may not have a controller or a progress file.
        return


def _session_id(runtime: Any, key: str) -> str | None:
    """Read Co-RSI's session ID once the operator has archived its inputs."""
    try:
        artifact = runtime.artifact(key, "agentic-input", allow_rejected=True)
        return artifact.get("session_id") if artifact else None
    except Exception as exc:
        # Failed operators can exit before committing their artifacts.
        print(f"Cannot read session for {key}: {exc}", file=sys.stderr)
        return None


def _read_trainer_log(path: Path, fields: dict) -> None:
    """Read the rank-zero peak and surface OOM when grading only reports missing evidence."""
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                peak = re.search(r"VRAM usage .*max ([0-9]+(?:\.[0-9]+)?)GB", line)
                if peak:
                    fields["peak_memory_gib"] = max(float(peak[1]), fields.get("peak_memory_gib", 0))
                if "error" in fields and "out of memory" in line.lower():
                    fields["error"] = _message(line)
                    break
    except OSError:
        pass
