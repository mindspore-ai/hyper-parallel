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

from hyper_parallel.core.utils import communication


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
        self.reused_groups = set()
        self.step = 0
        self.rank = int(os.environ.get("RANK", "0"))

    def __call__(self, name: str) -> Timer:
        """Return a named timer for explicit start/stop calls."""
        if name not in self.timers:
            self.timers[name] = Timer(name, self._record if self.enabled else None)
        return self.timers[name]

    def _record(self, name: str, duration: float) -> None:
        label = {
            "distributed_init": "Distributed initialization",
            "process_groups": "Parallel topology setup",
            "data_build": "Data pipeline initialization",
            "pretrained_weights_load": "Pretrained weights loading",
        }.get(name, name.replace("_", " ").capitalize())
        logger.info("timing: %s completed in %s (rank=%d step=%d)", label, _elapsed(duration), self.rank, self.step)


def _elapsed(seconds: float) -> str:
    return f"{seconds:.3f}s" if seconds >= 1 else f"{seconds * 1000:.3f}ms"


def _log_group(axis: str | None, ranks: list[int], duration: float, created: int | None) -> None:
    """Distinguish a single new_group call from the entire mesh-axis split."""
    label = (axis or "unnamed").upper()
    if created is None:
        logger.debug("Created %s group ranks=%s in %s", label, ranks, _elapsed(duration))
    elif created:
        logger.info("Created %s groups in %s (new=%d, local size=%d, ranks=%s)",
                    label, _elapsed(duration), created, len(ranks), ranks)
    else:
        key = (label, tuple(ranks))
        if key not in _TIMERS.reused_groups:
            _TIMERS.reused_groups.add(key)
            logger.info("Reused %s group (size=%d, ranks=%s)", label, len(ranks), ranks)


_TIMERS = Timers()


def get_timers() -> Timers:
    """Return process-local startup and persistence timers."""
    return _TIMERS


def configure_timers(enabled: bool) -> Timers:
    """Reset timers at Trainer setup using monitor.enabled."""
    communication.group_timing_observer = _log_group if enabled else None
    _TIMERS.enabled = enabled
    _TIMERS.timers.clear()
    _TIMERS.reused_groups.clear()
    _TIMERS.step = 0
    _TIMERS.rank = int(os.environ.get("RANK", "0"))
    return _TIMERS
