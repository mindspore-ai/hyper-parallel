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
"""Named host timers with explicit start/stop and no tensor observation side effects."""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from typing import Any, Callable


logger = logging.getLogger(__name__)


class Timer:
    """Measure one named host interval and send its duration to the owner."""

    def __init__(self, name: str, record: Callable | None = None) -> None:
        """Use no-op start/stop when no timing receiver is configured."""
        self.name = name
        self.record = record
        self.started = None

    def start(self) -> None:
        """Start a fresh interval, replacing an interrupted attempt without synchronization."""
        if self.record is None:
            return
        self.started = time.perf_counter()

    def stop(self) -> None:
        """Record a completed interval; operation errors propagate before this call."""
        if self.record is None:
            return
        if self.started is None:
            raise RuntimeError(f"Timer {self.name!r} was not started")
        duration = time.perf_counter() - self.started
        self.started = None
        self.record(self.name, duration)


class Timers:
    """Own process-local host timings independently of tensor monitoring and sinks."""

    def __init__(self, enabled: bool = False) -> None:
        """Create isolated named timers, disabled until runtime setup enables them."""
        self.enabled = enabled
        self.timers = {}
        self.noop = Timer("disabled")
        self.durations = defaultdict(float)
        self.in_step = False
        self.step = 0
        self.rank = int(os.environ.get("RANK", "0"))

    def __call__(self, name: str) -> Timer:
        """Return the same timer for paired start/stop calls, or a disabled no-op."""
        if not self.enabled:
            return self.noop
        if name not in self.timers:
            self.timers[name] = Timer(name, self._record)
        return self.timers[name]

    def _record(self, name: str, duration: float) -> None:
        if self.in_step:
            self.durations[name] += duration
        else:
            self._log(name, duration, self.step)

    def _log(self, name: str, duration: float, step: int, outcome: str = "ok") -> None:
        logger.info("timing: rank=%s step=%s phase=%s duration_seconds=%.6f outcome=%s",
                    self.rank, step, name, duration, outcome)

    def begin_step(self, step: int) -> None:
        """Reset totals and discard interrupted intervals before a step or retry."""
        self.step = step
        self.in_step = True
        self.durations.clear()
        for timer in self.timers.values():
            timer.started = None

    def end_step(self) -> dict:
        """Return accumulated host seconds to the ordinary training metric logger."""
        self.in_step = False
        metrics = {f"timing/host/{name}": value for name, value in self.durations.items()}
        self.durations.clear()
        return metrics

    def completion(self, name: str, step: int) -> Callable | None:
        """Log asynchronous persistence duration with its original submission step."""
        if not self.enabled:
            return None
        start = time.perf_counter()

        def complete(future: Any) -> None:
            """Report completion from the future without tensors or monitor queues."""
            outcome = "cancelled" if future.cancelled() else ("failed" if future.exception() else "ok")
            self._log(name, time.perf_counter() - start, step, outcome)

        return complete


_TIMERS = Timers()


def get_timers() -> Timers:
    """Return process-local timers, without consulting any observation scope."""
    return _TIMERS


def configure_timers(enabled: bool) -> Timers:
    """Initialize independent timers once when setting up the Trainer runtime."""
    _TIMERS.enabled = enabled
    _TIMERS.timers.clear()
    _TIMERS.begin_step(0)
    _TIMERS.in_step = False
    _TIMERS.rank = int(os.environ.get("RANK", "0"))
    return _TIMERS
