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
"""Bounded pinned reservations and per-invocation state for native FX replay."""

from __future__ import annotations

import json
import logging
import threading
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch
import torch.distributed as dist

from ..runtime.pinned_memory import _align_to_bucket

_LOG = logging.getLogger(__name__)
_CURRENT = ContextVar("joint_offload", default=None)
_LOCK = threading.Lock()
_OWNER = threading.local()
_SLOTS = weakref.WeakValueDictionary()
_PLANS = weakref.WeakSet()
# Keep DMA buffers charged even if their graph is collected without close().
_BUSY = set()


def check_pool_entry() -> None:
    """Reject recursive use before compilation or pool state can change."""
    if getattr(_OWNER, "active", False):
        raise RuntimeError("Joint auto_offload pool does not allow reentrant reserve, replay or close")


@contextmanager
def _exclusive_pool():
    """Serialize graphs without allowing callbacks to overwrite live reservations."""
    check_pool_entry()
    _OWNER.active = True
    try:
        with _LOCK:
            yield
    finally:
        _OWNER.active = False


class _Consensus:
    """Exchange host-side transfer status before peers can submit a dependent collective.

    The default store is independent of accelerator streams. Rank-local admission
    may differ, so all ranks use the union of transfer boundaries in the final
    graph. The last reader reclaims terminal and failed generations.
    """

    def __init__(self):
        self.store = dist.distributed_c10d._get_default_store()
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        graph_id = self.store.add(f"joint_offload/graph/{self.rank}", 1)
        self.prefix = f"joint_offload/{graph_id}"
        self.generation = 0
        self.failed = False
        self.previous_key = None
        self.cleanup_failed = False

    def _delete(self, key: str) -> None:
        # Deletion is idempotent. A persistent failure must be reported at
        # the NEXT vote, never by revoking a decision peers already read.
        for _ in range(2):
            try:
                self.store.delete_key(key)
                return
            except RuntimeError as exc:
                _LOG.warning("Joint auto_offload Store cleanup failed for %s: %s", key, exc)
        self.cleanup_failed = True

    def exchange(self, value: str, *, intermediate: bool = False) -> list[bytes]:
        """Publish one status per rank and discard the round after all reads finish."""
        prefix = f"{self.prefix}/{self.generation}"
        keys = [f"{prefix}/{rank}" for rank in range(self.world)]
        self.generation += 1
        try:
            self.store.set(keys[self.rank], value)
            result = self.store.multi_get(keys)
        except BaseException:
            # Publication may have reached peers. The Store is unusable for
            # further coordination, including the replay exception handler.
            self.failed = True
            raise
        # Arrival at the next boundary proves everyone has read the previous
        # generation. Spread cleanup over ranks and avoid a reader counter on
        # the hot path. Terminal and failed rounds still reclaim immediately.
        if self.previous_key is not None:
            self._delete(self.previous_key)
            self.previous_key = None
        if intermediate and all(status == b"ok" for status in result):
            self.previous_key = keys[self.rank]
            return result
        readers = f"{prefix}/readers"
        try:
            last_reader = self.store.add(readers, 1) == self.world
        except RuntimeError as exc:
            # An increment with an unknown outcome cannot be retried safely.
            _LOG.warning("Joint auto_offload reader count failed: %s", exc)
            self.cleanup_failed = True
        else:
            if last_reader:
                for key in keys:
                    self._delete(key)
                self._delete(readers)
        return result

    def check(self, failed: bool = False, *, intermediate: bool = False) -> None:
        """Fail together without issuing a new device collective on a damaged stream."""
        statuses = self.exchange("error" if failed or self.cleanup_failed else "ok", intermediate=intermediate)
        errors = [rank for rank, status in enumerate(statuses) if status != b"ok"]
        if errors:
            self.failed = True
            if not failed:
                raise RuntimeError(f"Joint auto_offload replay failed on ranks {errors}")


def check_transfers() -> None:
    """FX boundary after a transfer region and before its next collective."""
    _CURRENT.get().plan.consensus.check(intermediate=True)


class _Slot:
    """One storage per interval, shared across serialized cached graphs."""

    def __init__(self, size, device):
        self.buffer = torch.empty(size, device="cpu", dtype=torch.uint8, pin_memory=device.type != "cpu")
        self.ready = None
        self.failed_stream = None

    def recover(self) -> None:
        """A failed event record requires a successful stream drain before reuse."""
        if self.failed_stream is not None:
            self.failed_stream.synchronize()
            self.failed_stream = None
            self.ready = None
            _BUSY.discard(self)


class JointPlan:
    """Keep reservations alive exactly as long as their compiled graph."""

    def __init__(self, budget: int, device: torch.device | None = None) -> None:
        self.budget = budget
        self.slots = []
        self.stats = {}
        self.device = torch.device("cpu") if device is not None and device.type == "cpu" else device
        self.closed = False
        self.consensus = None

    def boundaries(self, count: int, indices: list[int]) -> list[int]:
        """Agree on launch ordinals even when only some ranks could reserve slots."""
        if not dist.is_initialized() or dist.get_world_size() == 1 or dist.get_backend() == "fake":
            return []
        consensus = _Consensus()
        layouts = [json.loads(data) for data in consensus.exchange(json.dumps([count, indices, bool(self.slots)]))]
        if not any(enabled for _, _, enabled in layouts):
            return []
        if any(total != count for total, _, _ in layouts):
            raise ValueError("Joint auto_offload requires the same number of collective launches on all ranks")
        self.consensus = consensus
        return sorted({index for _, local, _ in layouts for index in local})

    def reserve(self, value: torch.Tensor, bound: int) -> bool:
        """Admit a whole interval before emitting any of its graph operations."""
        device = value.device
        size = _align_to_bucket(bound)
        with _exclusive_pool():
            if self.closed:
                raise RuntimeError("Joint auto_offload graph has been closed")
            if self.device is not None and (device.type != self.device.type or
                                            (self.device.index is not None and device != self.device)):
                return False
            self.device = device
            _reclaim_completed()
            # A larger second compiler must not grow a shared pool past the
            # cap of a still-live smaller graph.
            limit = min([self.budget] + [plan.budget for plan in _PLANS if plan.device == device])
            index = sum(slot.buffer.numel() == size for slot, *_ in self.slots)
            key = device, size, index
            slot = _SLOTS.get(key)
            extra = size if slot is None else 0
            if _allocated(device) + extra > limit:
                _recover_orphans(device, slot)
                if _allocated(device) + extra > limit:
                    return False
            if slot is None:
                try:
                    slot = _Slot(size, device)
                except (RuntimeError, MemoryError) as exc:
                    _LOG.warning("Joint auto_offload host reservation failed for %d bytes: %s", size, exc)
                    return False
                _SLOTS[key] = slot
            _PLANS.add(self)
            self.slots.append((slot, bound, value.dtype))
            return True

    def close(self) -> None:
        """Finish outstanding DMA before releasing this graph's reservations."""
        with _exclusive_pool():
            self._release()
            self.closed = True

    def _release(self):
        for slot, *_ in self.slots:
            slot.recover()
            if slot.ready is not None:
                slot.ready.synchronize()
                slot.ready = None
                _BUSY.discard(slot)
        self.slots.clear()
        _PLANS.discard(self)

    @contextmanager
    def replay(self) -> Iterator[None]:
        """Bind a fresh replay and drain interrupted DMA before subsequent use."""
        with _exclusive_pool():
            if self.closed:
                raise RuntimeError("Joint auto_offload graph has been closed")
            if self.consensus is not None and self.consensus.failed:
                raise RuntimeError("Joint auto_offload requires a new graph after distributed failure")
            state = _Replay(self)
            previous_context = _CURRENT.set(state)
            try:
                yield
                state.verify()
                if self.consensus is not None:
                    self.consensus.check()
            except BaseException:
                try:
                    if self.consensus is not None and not self.consensus.failed:
                        self.consensus.check(failed=True)
                except BaseException:  # pylint: disable=broad-exception-caught
                    _LOG.exception("Joint auto_offload could not report the original failure")
                try:
                    state.drain()
                    if self.consensus is not None:
                        self._release()
                except BaseException:  # pylint: disable=broad-exception-caught
                    # Failed drains remain quarantined until a successful sync.
                    _LOG.exception("Joint auto_offload cleanup failed after replay error")
                raise
            finally:
                self.stats = state.snapshot()
                _CURRENT.reset(previous_context)


def _reclaim_completed():
    for slot in tuple(_BUSY):
        if slot.failed_stream is None and slot.ready.query():
            slot.ready = None
            _BUSY.remove(slot)


def _recover_orphans(device, requested):
    """Retry quarantined streams only under pressure, without touching live plans."""
    live = {slot for plan in _PLANS for slot, *_ in plan.slots}
    for key, slot in list(_SLOTS.items()):
        if key[0] == device and slot is not requested and slot not in live and slot.failed_stream is not None:
            try:
                slot.recover()
                # A retained error traceback may still reference the dead slot.
                del _SLOTS[key]
                del slot.buffer
            except RuntimeError as exc:
                _LOG.warning("Joint auto_offload stream still unavailable: %s", exc)


def _allocated(device):
    return sum(slot.buffer.numel() for (owner, _, _), slot in _SLOTS.items() if owner == device)


class _Replay:
    """Account for actual copy submissions separately from runtime payload checks."""

    def __init__(self, plan):
        self.plan = plan
        self.used = set()
        self.active = {}
        self.pending = {}
        self.registry = None
        self.stream = None
        self.stats = dict(selected=len(plan.slots), planned_bytes=0, d2h=0, h2d=0, d2h_bytes=0, h2d_bytes=0,
                          host_peak=_allocated(plan.device))

    def acquire(self, value: torch.Tensor, index: int, stream: torch.Stream | None) -> torch.Tensor:
        """Check the actual owner and fence any previous read before returning a typed host view."""
        slot, bound, dtype = self.plan.slots[index]
        if (index in self.used or value.device != self.plan.device or value.dtype != dtype
                or value.nbytes > bound or not value.is_contiguous() or value.storage_offset() != 0
                or value.untyped_storage().nbytes() != value.nbytes):
            raise RuntimeError(f"Joint auto_offload slot {index} violates owner or size bound {bound}: {value.nbytes}")
        slot.recover()
        self.stream = stream
        if slot.ready is not None:
            stream.wait_event(slot.ready)
        self.used.add(index)
        self.stats["planned_bytes"] += value.nbytes
        host = slot.buffer[:value.nbytes].view(dtype).as_strided(value.shape, value.stride())
        self.active[host.untyped_storage()] = slot
        return host

    def copied(self, direction: str, tensor: torch.Tensor) -> None:
        """Count a copy only after successful submission."""
        self.stats[direction] += 1
        self.stats[direction + "_bytes"] += tensor.nbytes

    def release(self, host: torch.Tensor, restored: torch.Tensor, event: torch.Event | None) -> None:
        """Transfer responsibility for unfinished DMA to the slot."""
        slot = self.active.pop(host.untyped_storage())
        slot.ready = event
        if event is not None:
            _BUSY.add(slot)
        self.pending[restored.untyped_storage()] = event

    def drain(self) -> None:
        """Drain the copy stream even if an event could not be recorded."""
        if self.stream is not None:
            try:
                self.stream.synchronize()
            except BaseException:
                for index in self.used:
                    slot = self.plan.slots[index][0]
                    slot.failed_stream = self.stream
                    _BUSY.add(slot)
                raise
        if self.registry is not None:
            self.registry.sources.clear()
            self.registry.events.clear()
        self.active.clear()
        self.pending.clear()

    def snapshot(self) -> dict[str, int]:
        """Copy the observed counts without retaining any tensors."""
        return dict(self.stats, in_flight=len(self.active) + len(self.pending))

    def verify(self) -> None:
        """Reject partial schedules or unmatched transfers."""
        stats = self.snapshot()
        if (stats["in_flight"] or not stats["selected"] == stats["d2h"] == stats["h2d"]
                or not stats["planned_bytes"] == stats["d2h_bytes"] == stats["h2d_bytes"]):
            raise RuntimeError(f"Incomplete joint auto_offload replay: {stats}")
