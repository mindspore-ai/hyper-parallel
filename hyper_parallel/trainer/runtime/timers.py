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
from typing import Callable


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
    """Log startup and persistence timings when monitor is enabled."""

    def __init__(self, enabled: bool = False) -> None:
        """Keep process-local timers gated by the monitor master switch."""
        self.enabled = enabled
        self.timers = {}
        self.step = 0
        self.rank = int(os.environ.get("RANK", "0"))

    def __call__(self, name: str) -> Timer:
        """Return a named timer for explicit start/stop calls."""
        if name not in self.timers:
            self.timers[name] = Timer(name, self._record if self.enabled else None)
        return self.timers[name]

    def _record(self, name: str, duration: float) -> None:
        self._log(name, duration, self.step)

    def _log(self, name: str, duration: float, step: int, outcome: str = "ok") -> None:
        logger.info("timing: rank=%s step=%s phase=%s duration_seconds=%.6f outcome=%s",
                    self.rank, step, name, duration, outcome)


_TIMERS = Timers()


def get_timers() -> Timers:
    """Return process-local startup and persistence timers."""
    return _TIMERS


def configure_timers(enabled: bool) -> Timers:
    """Reset timers at Trainer setup using monitor.enabled."""
    _TIMERS.enabled = enabled
    _TIMERS.timers.clear()
    _TIMERS.step = 0
    _TIMERS.rank = int(os.environ.get("RANK", "0"))
    return _TIMERS
