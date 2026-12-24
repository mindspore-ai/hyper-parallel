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
"""Graph transfer operators with explicit accelerator stream dependencies."""

from __future__ import annotations

import threading
import weakref

import torch

from hyper_parallel.auto_parallel.hyper_offload.runtime.retirement import PendingDeviceCopies


class _TransferState:
    """Keep completion events alive for the lifetime of a saved host storage."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.streams = {}
        self.events = {}
        self.sources = {}

    def stream(self, device: torch.device) -> torch.Stream:
        """Return a dedicated transfer stream for this device."""
        with self.lock:
            if device not in self.streams:
                self.streams[device] = torch.Stream(device=device)
            return self.streams[device]

    def remember(self, host: torch.Tensor, event: torch.Event) -> None:
        """Retain completion state across AOTAutograd tensor detach operations."""
        storage = host.untyped_storage()
        key = storage._cdata  # pylint: disable=protected-access
        with self.lock:
            self.events[key] = event
        weakref.finalize(storage, self.forget, key)

    def forget(self, key: int) -> None:
        """Release state when the saved storage is no longer reachable."""
        with self.lock:
            self.events.pop(key, None)
            source = self.sources.pop(key, None)
        # Dropping a restored source may run another storage finalizer.
        # Release it outside the registry lock to permit that callback.
        del source

    def completion(self, host: torch.Tensor) -> torch.Event:
        """Resolve a saved storage's producer event before restoring it."""
        key = host.untyped_storage()._cdata  # pylint: disable=protected-access
        with self.lock:
            event = self.events.get(key)
        if event is None:
            raise RuntimeError("HyperOffload host storage has no transfer completion event")
        return event


_STATE = _TransferState()


_PENDING = PendingDeviceCopies()


@torch.library.custom_op("hyper_offload::graph_memory_guard", mutates_args=("token",))
def graph_memory_guard(token: torch.Tensor, resident_bytes: int, budget_bytes: int) -> None:
    """Admit graph work only when pending copies fit its static memory reserve."""
    if token.device.type != "cpu":
        _PENDING.reserve(token.device, resident_bytes, budget_bytes)


@graph_memory_guard.register_fake
def _fake_memory_guard(token: torch.Tensor, resident_bytes: int, budget_bytes: int) -> None:
    del token, resident_bytes, budget_bytes


GRAPH_MEMORY_GUARD = torch.ops.hyper_offload.graph_memory_guard.default


@torch.library.custom_op("hyper_offload::graph_offload", mutates_args=())
def graph_offload(value: torch.Tensor) -> torch.Tensor:
    """Copy a saved activation in its original dtype."""
    if value.device.type == "cpu":
        return value.clone()
    producer = torch.accelerator.current_stream(value.device)
    stream = _STATE.stream(value.device)
    host = torch.empty_like(value, device="cpu", pin_memory=True)
    event = torch.Event(device=value.device)
    stream.wait_stream(producer)
    value.record_stream(stream)
    with stream:
        host.copy_(value, non_blocking=True)
        event.record(stream)
    _STATE.remember(host, event)
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    with _STATE.lock:
        _STATE.sources[key] = value
    return host


@graph_offload.register_fake
def _fake_offload(value: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(value, device="cpu")


@torch.library.custom_op("hyper_offload::graph_reload", mutates_args=())
def graph_reload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Restore on the consumer stream after its matching offload completes."""
    if device.type == "cpu":
        return host.clone()
    consumer = torch.accelerator.current_stream(device)
    consumer.wait_event(_STATE.completion(host))
    return host.to(device=device, non_blocking=True)


@graph_reload.register_fake
def _fake_reload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty_like(host, device=device)


GRAPH_OFFLOAD = torch.ops.hyper_offload.graph_offload.default
GRAPH_RELOAD = torch.ops.hyper_offload.graph_reload.default


@torch.library.custom_op("hyper_offload::graph_prefetch", mutates_args=())
def graph_prefetch(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Start restoring before the first consumer, retaining its completion event."""
    if device.type == "cpu":
        return host.clone()
    stream = _STATE.stream(device)
    stream.wait_event(_STATE.completion(host))
    with stream:
        # Allocate in the copy stream's pool so H2D need not wait for
        # unrelated compute, matching eager activation restoration.
        restored = torch.empty_like(host, device=device)
        restored.copy_(host, non_blocking=True)
        event = torch.Event(device=device)
        event.record(stream)
    restored.record_stream(stream)
    _STATE.remember(restored, event)
    return restored


@graph_prefetch.register_fake
def _fake_prefetch(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty_like(host, device=device)


@torch.library.custom_op("hyper_offload::graph_wait", mutates_args=("value",))
def graph_wait(value: torch.Tensor) -> None:
    """Order the first consumer after prefetch without a Python host wait."""
    if value.device.type != "cpu":
        consumer = torch.accelerator.current_stream(value.device)
        consumer.wait_event(_STATE.completion(value))
        value.record_stream(consumer)


@graph_wait.register_fake
def _fake_wait(value: torch.Tensor) -> None:
    del value


GRAPH_PREFETCH = torch.ops.hyper_offload.graph_prefetch.default
GRAPH_WAIT = torch.ops.hyper_offload.graph_wait.default


@torch.library.custom_op("hyper_offload::graph_retire", mutates_args=("host",))
def graph_retire(host: torch.Tensor, blocking: bool, resident_bytes: int = -1, budget_bytes: int = 0) -> None:
    """Retire a D2H source at a shared-planner checkpoint or hard deadline."""
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    with _STATE.lock:
        event = _STATE.events.get(key)
        source = _STATE.sources.get(key)
    if event is None or source is None:
        return
    if blocking and resident_bytes >= 0:
        with _STATE.lock:
            source = _STATE.sources.pop(key, None)
        if source is not None:
            _PENDING.reserve(source.device, resident_bytes, budget_bytes, source, event)
        return
    if blocking:
        # Match eager source retirement: fence subsequent device work, without
        # stalling the host's kernel dispatch. record_stream protects reuse.
        event.wait(torch.accelerator.current_stream(source.device))
    elif not event.query():
        return
    with _STATE.lock:
        retired = _STATE.sources.pop(key, None)
    del source, retired


@graph_retire.register_fake
def _fake_retire(host: torch.Tensor, blocking: bool, resident_bytes: int = -1, budget_bytes: int = 0) -> None:
    del host, blocking, resident_bytes, budget_bytes


GRAPH_RETIRE = torch.ops.hyper_offload.graph_retire.default


@torch.library.custom_op("hyper_offload::graph_release_host", mutates_args=("host",))
def graph_release_host(host: torch.Tensor, restored: torch.Tensor) -> None:
    """Retire snapshot bookkeeping after H2D is enqueued.

    The restored argument orders this operation after prefetch. Tensor ownership
    and the pinned allocator defer physical reuse until outstanding DMA finishes.
    """
    del restored
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    _STATE.forget(key)


@graph_release_host.register_fake
def _fake_release_host(host: torch.Tensor, restored: torch.Tensor) -> None:
    del host, restored


GRAPH_RELEASE_HOST = torch.ops.hyper_offload.graph_release_host.default
