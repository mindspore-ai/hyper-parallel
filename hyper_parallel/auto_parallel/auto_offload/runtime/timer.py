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
"""Device timer using asynchronous events.

:class:`DeviceTimer` encapsulates the ``torch.Event`` lifecycle so
that callers do not need to deal with API details directly.
"""

from __future__ import annotations

from threading import local

import torch


class DeviceTimer:
    """Asynchronous op timer backed by events.

    Usage::

        timer = DeviceTimer()
        timer.start()
        ...  # Device work
        elapsed_ms = timer.stop()

    Nested measurements use a per-thread stack. Both events are synchronised
    before reading elapsed time; each event is
    recorded on ``torch.accelerator.current_stream()`` at its call site.
    """

    def __init__(self) -> None:
        """Create thread-local storage for nested device measurements."""
        self._state = local()

    def _events(self) -> list[torch.Event]:
        """Return this thread's pending nested measurements."""
        if not hasattr(self._state, "events"):
            self._state.events = []
        return self._state.events

    def start(self) -> None:
        """Record the start event on the current accelerator stream.

        Raises:
            RuntimeError: If no accelerator is available.
        """
        if not torch.accelerator.is_available():
            raise RuntimeError(
                "Cannot start DeviceTimer: no accelerator available"
            )
        ev = torch.Event(enable_timing=True)
        ev.record(torch.accelerator.current_stream())
        self._events().append(ev)

    def stop(self) -> float:
        """Record the end event, synchronise, and return elapsed milliseconds.

        Raises:
            RuntimeError: If ``start()`` was not called or no accelerator is
                available.
        """
        events = self._events()
        if not events:
            raise RuntimeError(
                "Cannot stop DeviceTimer: start() was not called"
            )
        if not torch.accelerator.is_available():
            raise RuntimeError(
                "Cannot stop DeviceTimer: no accelerator available"
            )
        # Event recording and synchronisation can re-enter dispatch. Consume
        # this measurement before calling the backend, keeping its event local.
        start_event = events.pop()
        end_event = torch.Event(enable_timing=True)
        end_event.record(torch.accelerator.current_stream())
        # Waiting for the end event alone does not establish completion of a
        # start event recorded on another stream.
        end_event.synchronize()
        start_event.synchronize()
        duration_ms = start_event.elapsed_time(end_event)
        return duration_ms

    def reset(self) -> None:
        """Discard pending measurements after workers finish or a pass aborts."""
        self._state = local()
