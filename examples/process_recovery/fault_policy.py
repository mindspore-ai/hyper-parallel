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
"""Classify training failures from evidence independent of the test scenario."""
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid


def publish(path: Path, value: dict) -> None:
    """Publish a complete record to a shared directory owned by this job."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    temporary.replace(path)


def classify(error: Exception) -> str:
    """Keep generic communication and unrecognized allocator failures retryable."""
    if isinstance(error, FloatingPointError):
        return "nonfinite"
    message = str(error).lower()
    if "207001" in message and ("mallochost" in message or (
            "activation host allocation failed:" in message and "pinned=true" in message)):
        return "host_pin_failure"
    if isinstance(error, MemoryError) or ("defaultcpuallocator" in message and "allocate" in message):
        return "host_oom"
    if ("out of memory" in message or "outofmemory" in type(error).__name__.lower()) and (
            "npu" in message or "ascend" in message or "deviceallocator" in message):
        return "npu_oom"
    return "unknown"


def report(root: Path, rank: int, step: int, phase: str, kind: str, detail: str) -> None:
    """Publish a fault atomically, even if the SDK later blocks in its error handler."""
    publish(root / f"incident-{rank}-{uuid.uuid4().hex}.json",
            dict(rank=rank, pid=os.getpid(), step=step, phase=phase, kind=kind, detail=detail[:600], time=time.time()))


class Policy:
    """Persist the retry budget across manager restarts and reject late fatal evidence."""

    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.RLock()

    def decide(self, request: bool = False) -> bool:
        """Poll for fatal errors or authorize one distinct recovery attempt."""
        with self.lock:
            if (self.root / "abort").exists():
                return False
            events = [json.loads(p.read_text(encoding="utf-8")) for p in self.root.glob("incident-*.json")]
            stop_kinds = {"nonfinite", "host_oom", "host_pin_failure", "npu_oom"}
            fatal = next((e for e in events if e["kind"] in stop_kinds), None)
            prior = self.root / "retry.json"
            if fatal or (request and prior.exists()):
                publish(self.root / "decision.json", dict(action="abort", time=time.time(),
                        reason=fatal["kind"] if fatal else "retry_exhausted", evidence=fatal or events))
                (self.root / "abort").touch()
                return False
            if request:
                publish(prior, dict(action="recover", time=time.time(), evidence=events, reason="process_loss"
                                    if not events else "unknown"))
            return True


def victims(lines: str, workers: dict) -> list:
    """Only accept kernel OOM records identifying one of our own worker PIDs."""
    result = []
    for line in lines.splitlines():
        match = re.search(r"(?:out of memory|oom-kill).*?Killed process (\d+)\b", line, re.I)
        if match and int(match[1]) in workers:
            result.append((workers[int(match[1])], line))
    return result
