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
"""Account for D2H sources retained beyond their logical device release."""

from __future__ import annotations

from collections import defaultdict, deque
import threading

import torch


class PendingDeviceCopies:
    """Retain sources until completion or pressure requires a stream fence.

    The caller supplies modeled working bytes and an achievable plan ceiling.
    Pending sources count against that ceiling, including across graph calls.
    This accounts for managed activation bytes, not allocator reservations or
    external framework workspaces.
    """

    def __init__(self) -> None:
        """Create independent per-device pending-copy accounting."""
        self._lock = threading.Lock()
        self._pending: dict[torch.device, deque[tuple[torch.Tensor, torch.Event]]] = defaultdict(deque)
        self._sizes: dict[torch.device, int] = defaultdict(int)
        self._limits: dict[torch.device, int] = {}

    def pending_bytes(self, device: torch.device) -> int:
        """Return retained source bytes, including completed sources not yet reaped."""
        with self._lock:
            return self._sizes.get(device, 0)

    def reserve(
        self, device: torch.device, resident_bytes: int, budget_bytes: int,
        source: torch.Tensor | None = None, event: torch.Event | None = None,
    ) -> None:
        """Reserve graph working memory and optionally retire one D2H source.

        Completed copies release their source references without a fence.
        Otherwise only enough oldest copies are fenced to fit the modeled
        working bytes. A pending cohort keeps the largest plan ceiling it
        covers; an empty queue starts a new cohort at the current ceiling.

        Args:
            device: Accelerator used by the graph and source tensors.
            resident_bytes: Modeled graph memory needed after this boundary.
            budget_bytes: Requested or already-unavoidable modeled peak.
            source: Optional source whose last forward use has completed.
            event: Matching D2H completion event when source is provided.
        """
        if resident_bytes < 0 or budget_bytes < resident_bytes:
            raise ValueError("working bytes must be nonnegative and fit the modeled ceiling")
        if (source is None) != (event is None):
            raise ValueError("source and completion event must be provided together")
        released = []
        with self._lock:
            queue = self._pending[device]
            while queue and queue[0][1].query():
                value, _ = queue.popleft()
                self._sizes[device] -= value.untyped_storage().nbytes()
                released.append(value)
            if not queue:
                self._limits[device] = budget_bytes
            else:
                self._limits[device] = max(self._limits.get(device, 0), budget_bytes)
            if source is not None:
                queue.append((source, event))
                self._sizes[device] += source.untyped_storage().nbytes()
            while queue and self._sizes[device] + resident_bytes > self._limits[device]:
                value, ready = queue.popleft()
                ready.wait(torch.accelerator.current_stream(device))
                self._sizes[device] -= value.untyped_storage().nbytes()
                released.append(value)
        # Releasing tensors can invoke storage callbacks into other registries.
        del released
