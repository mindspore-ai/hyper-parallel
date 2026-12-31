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

from hyper_parallel.auto_parallel.auto_offload.compilation.joint import _CURRENT
from hyper_parallel.auto_parallel.auto_offload.runtime.retirement import PendingDeviceCopies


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
        if self is _STATE or _CURRENT.get() is None:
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
            raise RuntimeError("AutoOffload host storage has no transfer completion event")
        return event


_STATE = _TransferState()


_PENDING = PendingDeviceCopies()


def _owner(value: torch.Tensor):
    """A callback may run independent AOT transfers while a joint replay is bound."""
    replay = _CURRENT.get()
    if replay is not None:
        storage = value.untyped_storage()
        if storage in replay.active or storage in replay.pending:
            return replay
    return None


def _registry(replay) -> _TransferState:
    if replay is None:
        return _STATE
    if replay.registry is None:
        replay.registry = _TransferState()
    return replay.registry


@torch.library.custom_op("auto_offload::graph_memory_guard", mutates_args=("token",))
def graph_memory_guard(token: torch.Tensor, resident_bytes: int, budget_bytes: int) -> None:
    """Admit graph work only when pending copies fit its static memory reserve."""
    if token.device.type != "cpu":
        _PENDING.reserve(token.device, resident_bytes, budget_bytes)


@graph_memory_guard.register_fake
def _fake_memory_guard(token: torch.Tensor, resident_bytes: int, budget_bytes: int) -> None:
    del token, resident_bytes, budget_bytes


GRAPH_MEMORY_GUARD = torch.ops.auto_offload.graph_memory_guard.default


@torch.library.custom_op("auto_offload::graph_offload", mutates_args=())
def graph_offload(value: torch.Tensor, slot: int = -1) -> torch.Tensor:
    """Copy a saved activation in its original dtype."""
    replay = _CURRENT.get() if slot >= 0 else None
    if slot >= 0 and replay is None:
        raise RuntimeError("Joint graph_offload requires a bound replay")
    if value.device.type == "cpu":
        if replay is None:
            return value.clone()
        host = replay.acquire(value, slot, None)
        host.copy_(value)
        replay.copied("d2h", value)
        return host
    producer = torch.accelerator.current_stream(value.device)
    stream = _STATE.stream(value.device)
    host = (replay.acquire(value, slot, stream) if replay is not None
            else torch.empty_like(value, device="cpu", pin_memory=True))
    event = torch.Event(device=value.device)
    stream.wait_stream(producer)
    value.record_stream(stream)
    with stream:
        host.copy_(value, non_blocking=True)
        event.record(stream)
    if replay is not None:
        replay.copied("d2h", value)
    state = _registry(replay)
    state.remember(host, event)
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    with state.lock:
        state.sources[key] = value
    return host


@graph_offload.register_fake
def _fake_offload(value: torch.Tensor, slot: int = -1) -> torch.Tensor:
    return torch.empty_like(value, device="cpu")


@torch.library.custom_op("auto_offload::graph_reload", mutates_args=())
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


GRAPH_OFFLOAD = torch.ops.auto_offload.graph_offload.default
GRAPH_RELOAD = torch.ops.auto_offload.graph_reload.default


@torch.library.custom_op("auto_offload::graph_prefetch", mutates_args=())
def graph_prefetch(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Start restoring before the first consumer, retaining its completion event."""
    replay = _owner(host)
    if device.type == "cpu":
        restored = host.clone()
        if replay is not None:
            replay.copied("h2d", restored)
        return restored
    state = _registry(replay)
    stream = _STATE.stream(device)
    producer = state.completion(host)
    # Joint replay queues both copies on the same per-device FIFO. Keep
    # explicit ordering for independent AOT callers and cross-stream restores.
    if replay is None or stream is not replay.stream:
        stream.wait_event(producer)
    if replay is not None:
        # Just-in-time restore can reuse the compute allocator's retired blocks.
        restored = torch.empty_like(host, device=device)
        stream.wait_stream(torch.accelerator.current_stream(device))
        restored.record_stream(stream)
    with stream:
        if replay is None:
            restored = torch.empty_like(host, device=device)
        restored.copy_(host, non_blocking=True)
        event = torch.Event(device=device)
        event.record(stream)
    if replay is None:
        restored.record_stream(stream)
    else:
        replay.copied("h2d", restored)
    state.remember(restored, event)
    return restored


@graph_prefetch.register_fake
def _fake_prefetch(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    return torch.empty_like(host, device=device)


@torch.library.custom_op("auto_offload::graph_wait", mutates_args=("value",))
def graph_wait(value: torch.Tensor) -> None:
    """Order the first consumer after prefetch without a Python host wait."""
    replay = _owner(value)
    if value.device.type != "cpu":
        consumer = torch.accelerator.current_stream(value.device)
        consumer.wait_event(_registry(replay).completion(value))
        value.record_stream(consumer)
    if replay is not None:
        replay.pending.pop(value.untyped_storage())
        _registry(replay).forget(value.untyped_storage()._cdata)


@graph_wait.register_fake
def _fake_wait(value: torch.Tensor) -> None:
    del value


GRAPH_PREFETCH = torch.ops.auto_offload.graph_prefetch.default
GRAPH_WAIT = torch.ops.auto_offload.graph_wait.default


@torch.library.custom_op("auto_offload::graph_retire", mutates_args=("host",))
def graph_retire(host: torch.Tensor, blocking: bool, resident_bytes: int = -1, budget_bytes: int = 0) -> None:
    """Retire a D2H source at a shared-planner checkpoint or hard deadline."""
    state = _registry(_owner(host))
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    with state.lock:
        event = state.events.get(key)
        source = state.sources.get(key)
    if event is None or source is None:
        return
    if blocking and resident_bytes >= 0:
        with state.lock:
            source = state.sources.pop(key, None)
        if source is not None:
            _PENDING.reserve(source.device, resident_bytes, budget_bytes, source, event)
        return
    if blocking:
        # Match eager source retirement: fence subsequent device work, without
        # stalling the host's kernel dispatch. record_stream protects reuse.
        event.wait(torch.accelerator.current_stream(source.device))
    elif not event.query():
        return
    with state.lock:
        retired = state.sources.pop(key, None)
    del source, retired


@graph_retire.register_fake
def _fake_retire(host: torch.Tensor, blocking: bool, resident_bytes: int = -1, budget_bytes: int = 0) -> None:
    del host, blocking, resident_bytes, budget_bytes


GRAPH_RETIRE = torch.ops.auto_offload.graph_retire.default


@torch.library.custom_op("auto_offload::graph_release_host", mutates_args=("host",))
def graph_release_host(host: torch.Tensor, restored: torch.Tensor) -> None:
    """Retire snapshot bookkeeping after H2D is enqueued.

    The restored argument orders this operation after prefetch. Tensor ownership
    and the pinned allocator defer physical reuse until outstanding DMA finishes.
    """
    replay = _owner(host)
    state = _registry(replay)
    if replay is not None:
        event = state.completion(restored) if restored.device.type != "cpu" else None
        replay.release(host, restored, event)
    key = host.untyped_storage()._cdata  # pylint: disable=protected-access
    state.forget(key)


@graph_release_host.register_fake
def _fake_release_host(host: torch.Tensor, restored: torch.Tensor) -> None:
    del host, restored


GRAPH_RELEASE_HOST = torch.ops.auto_offload.graph_release_host.default
