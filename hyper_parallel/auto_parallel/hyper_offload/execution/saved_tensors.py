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
"""Replay immutable autograd saves without intercepting unrelated operators."""

from __future__ import annotations

import weakref
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol
from threading import RLock, get_ident

import torch

from hyper_parallel.auto_parallel.hyper_offload.execution.tensor import ShadowTensor
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType as Action, copy_actions
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import AccessKind


# Python 3.10+ dataclass options are absent from the gate checker's older stdlib model.
@dataclass(frozen=True, slots=True)  # pylint: disable=unexpected-keyword-arg
class SavedSlot:
    """Metadata for a saved value; never owns the recorded activation."""

    storage_id: int | None
    metadata: tuple
    op_id: int


def tensor_metadata(tensor: torch.Tensor) -> tuple:
    """Describe the saved view without reading device data.

    Args:
        tensor: Saved activation or parameter view.
    """
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.storage_offset(), tensor.dtype, tensor.device)


class SavedTensorRecorder:
    """Associate autograd save slots with the warmup storage identities."""

    def __init__(self, executor: Any) -> None:
        """Bind the executor for the duration of a complete warmup step.

        Args:
            executor: Warmup executor recording the same step.
        """
        self.executor = executor
        self._lock = RLock()
        self.slots: list[SavedSlot] = []
        self.unpacks: list[tuple[int, int]] = []
        self.unpack_threads: list[int] = []
        self.save_unpack_counts: list[int] = []
        self.unpack_workers: set[int] = set()
        self.pack_workers: set[int] = set()

    def pack(self, tensor: torch.Tensor) -> tuple:
        """Record a save without retaining a tensor in the persistent guide.

        Args:
            tensor: Tensor being saved by autograd.
        """
        with self._lock:
            self.pack_workers.add(get_ident())
            sid = (tensor.storage_id if isinstance(tensor, ShadowTensor)
                   else self.executor._tracker.get_activation_sid(tensor))  # pylint: disable=protected-access
            index = len(self.slots)
            self.slots.append(SavedSlot(sid, tensor_metadata(tensor), self.executor.sequence_counter))
            self.save_unpack_counts.append(len(self.unpacks))
            return index, tensor.detach(), tensor._version  # pylint: disable=protected-access

    def unpack(self, packed: tuple) -> torch.Tensor:
        """Record the backward access anchor and restore the saved tensor.

        Args:
            packed: Save slot and detached tensor from pack.
        """
        index, tensor, version = packed
        if tensor._version != version:  # pylint: disable=protected-access
            raise RuntimeError("a tensor saved for backward was modified in place")
        with self._lock:
            worker = get_ident()
            self.unpack_workers.add(worker)
            self.unpack_threads.append(worker)
            self.unpacks.append((index, self.executor.sequence_counter))
        return tensor


class NativeSavedValue(Protocol):
    """Native and Python saved values expose the same replay access contract."""

    slot_index: int | None

    def unpack(self) -> torch.Tensor:
        """Return a saved view after checking its shared version counter."""


@dataclass(slots=True)  # pylint: disable=unexpected-keyword-arg
class SavedNative:
    """Keep native autograd values detached and preserve mutation checks."""

    tensor: torch.Tensor
    version: int
    slot_index: int | None = None

    def unpack(self) -> torch.Tensor:
        """Check mutations before returning a Python-managed saved view."""
        if self.tensor._version != self.version:  # pylint: disable=protected-access
            raise RuntimeError("a tensor saved for backward was modified in place")
        return self.tensor


@dataclass(frozen=True, slots=True)  # pylint: disable=unexpected-keyword-arg
class SavedActivation:
    """Reference moved storage without retaining its original device bytes."""

    storage_id: int
    metadata: tuple
    slot_index: int | None = None


class SavedTensorReplay:
    """Run a validated forward-save/backward-use plan through autograd hooks.

    This path requires immutable, non-retained forward activations with one
    offload interval each. Other schedules use the operator replay executor.
    Like operator replay, the saved-slot sequence is a static trace contract.
    """

    def __init__(self, manager: Any, slots: list[SavedSlot], selected: set[int]) -> None:
        """Create a replay guide containing metadata only.

        Args:
            manager: Existing physical residency controller.
            slots: Recorded autograd saves.
            selected: Storage IDs selected by the unchanged planner.
        """
        self.manager = manager
        self.slot_count = len(slots)
        self.slots = {index: slot for index, slot in enumerate(slots) if slot.storage_id in selected}
        self.selected = selected
        self._next_slot = 0
        self._bound: dict[int, tuple[int, list[tuple[Any, int]]]] = {}
        self._unpacked = 0
        self._prefetched = False
        self._pending_release: set[int] = set()
        self.prefetch_at: dict[int, list[int]] = {0: list(selected)}
        self.release_at: dict[int, list[int]] = {}
        self.unpack_count: int | None = None
        self._next_unpack = 0
        self._restored: set[int] = set()
        self._remaining_uses: dict[int, int] = dict(Counter(slot.storage_id for slot in self.slots.values()))
        self._use_counts = dict(self._remaining_uses)
        self.save_unpack_counts: list[int] | None = None
        self.unpack_slots: list[int] | None = None
        self._forward_slot_count = len(slots)

    @staticmethod
    def add_planning_hints(recorder: SavedTensorRecorder, trace: Any) -> None:
        """Prefer immutable forward-save/backward-use gaps without relaxing budgets.

        Args:
            recorder: Completed autograd save and use recording.
            trace: Planner input receiving optional candidate preferences.
        """
        if not recorder.unpacks:
            return
        backward = recorder.unpacks[0][1]
        trace.backward_start_op = backward
        used = {recorder.slots[index].storage_id for index, _ in recorder.unpacks}
        first_saves = {}
        for slot in recorder.slots:
            if slot.storage_id is not None and slot.storage_id in used and slot.op_id < backward:
                first_saves.setdefault(slot.storage_id, slot.op_id)
        positions, writes = SavedTensorReplay._saved_access_positions(trace, first_saves)
        for sid, accesses in positions.items():
            boundary = bisect_left(accesses, backward)
            if not 0 < boundary < len(accesses) or sid in trace.retained_sids:
                continue
            first_save = first_saves.get(sid)
            if first_save is None:
                continue
            if not SavedTensorReplay._writes_are_immutable(first_save, writes.get(sid, []), trace):
                continue
            start, end = accesses[boundary - 1], accesses[boundary]
            if end > start + 1:
                trace.preferred_eviction_gaps.append((sid, start, end))

    @staticmethod
    def _saved_access_positions(trace: Any, first_saves: dict[int, int]) -> tuple[dict, dict]:
        """Collect distinct operator accesses and writes for saved storages."""
        positions, writes = {}, {}
        for op_id, op in enumerate(trace.ops):
            for access in op.accesses:
                sid = access.storage_id
                if sid not in first_saves:
                    continue
                rows = positions.setdefault(sid, [])
                if not rows or rows[-1] != op_id:
                    rows.append(op_id)
                if access.kind == AccessKind.WRITE:
                    writes.setdefault(sid, []).append(op_id)
        return positions, writes

    @staticmethod
    def _immutable_save_slots(sid: int, recorder: SavedTensorRecorder, trace: Any) -> bool:
        slots = [index for index, slot in enumerate(recorder.slots) if slot.storage_id == sid]
        used = [index for index, _ in recorder.unpacks if index in slots]
        if not used:
            return False
        return SavedTensorReplay._immutable_writes(sid, recorder.slots[slots[0]].op_id, trace)

    @staticmethod
    def _immutable_writes(sid: int, first_save: int, trace: Any) -> bool:
        writes = [op_id for op_id, op in enumerate(trace.ops)
                  if any(access.storage_id == sid and access.kind == AccessKind.WRITE for access in op.accesses)]
        return SavedTensorReplay._writes_are_immutable(first_save, writes, trace)

    @staticmethod
    def _writes_are_immutable(first_save: int, writes: list[int], trace: Any) -> bool:
        """Check that writes preserve storage before and after its first save."""
        aliases = {"detach.default", "view.default", "_unsafe_view.default", "alias.default", "t.default",
                   "transpose.int", "permute.default", "slice.Tensor", "select.int", "as_strided.default",
                   "squeeze.default", "squeeze.dim", "unsqueeze.default", "expand.default",
                   "split.Tensor", "split.sizes", "split_with_sizes.default", "unbind.int"}
        if not writes or writes[0] > first_save:
            return False
        # Initialization can update storage before its first autograd save.
        # Later writes must only create aliases of the saved bytes.
        return all(op_id < first_save or trace.ops[op_id].name in aliases for op_id in writes[1:])

    @classmethod
    def from_trace(
        cls, manager: Any, recorder: SavedTensorRecorder, trace: Any, schedule: Any,
    ) -> SavedTensorReplay | None:
        """Compile complete immutable intervals onto autograd save/use anchors.

        Args:
            manager: Physical residency controller shared with operator replay.
            recorder: Completed save and unpack recording.
            trace: Warmup trace passed to the planner.
            schedule: Schedule returned by the planner.
        """
        copies = copy_actions(schedule)
        selected = {action.storage_id for action in copies}
        if not cls._can_replay(copies, selected, recorder, trace):
            return None
        concurrent = len(getattr(recorder, "unpack_workers", ())) > 1
        replay_type = ConcurrentSavedTensorReplay if concurrent else cls
        replay = replay_type(manager, recorder.slots, selected)
        replay.configure_transfers(copies, schedule, recorder)
        if concurrent:
            replay.configure_unpacks(recorder)
        return replay

    def configure_transfers(self, copies: list, schedule: Any, recorder: SavedTensorRecorder) -> None:
        """Anchor planned transfers and storage lifetimes to the recorded save and read slots."""
        self.save_unpack_counts = getattr(recorder, "save_unpack_counts", None)
        self.unpack_slots = [index for index, _ in recorder.unpacks]
        self._forward_slot_count = (
            self.save_unpack_counts.count(0) if self.save_unpack_counts is not None
            else sum(slot.op_id < recorder.unpacks[0][1] for slot in recorder.slots)
        )
        self._use_counts = dict(Counter(
            recorder.slots[index].storage_id for index, _ in recorder.unpacks if index in self.slots
        ))
        self._remaining_uses = dict(self._use_counts)
        self._compile_prefetch(copies, recorder)
        self._compile_releases(schedule, recorder)

    @classmethod
    def _can_replay(cls, copies: list, selected: set[int], recorder: SavedTensorRecorder, trace: Any) -> bool:
        """Require complete immutable forward-save/backward-use transfers."""
        return cls.rejection_reason(copies, selected, recorder, trace) is None

    @classmethod
    def rejection_reason(
        cls,
        copies: list,
        selected: set[int],
        recorder: SavedTensorRecorder,
        trace: Any,
    ) -> str | None:
        """Explain why a plan requires operator replay without weakening eligibility."""
        if len(getattr(recorder, "pack_workers", ())) > 1:
            return "multiple_pack_workers"
        if len(getattr(recorder, "unpack_workers", ())) > 1 and recorder.unpacks:
            if any(slot.op_id >= recorder.unpacks[0][1] for slot in recorder.slots):
                return "concurrent_backward_saves"
        if not selected:
            return "no_transfers"
        if not recorder.unpacks:
            return "no_saved_tensor_reads"
        if selected & trace.retained_sids:
            return "selected_storage_retained"
        if not cls._has_single_intervals(copies, selected):
            return "multiple_storage_intervals"
        if not cls._forward_intervals(copies, recorder):
            return "transfers_outside_forward_save_backward_read"
        if not all(cls._immutable_save_slots(sid, recorder, trace) for sid in selected):
            return "selected_storage_mutable_or_unsaved"
        return None

    @staticmethod
    def _has_single_intervals(copies: list, selected: set[int]) -> bool:
        """Require exactly one offload and one restore per selected storage."""
        counts = Counter((action.storage_id, action.kind) for action in copies)
        return all(counts[sid, kind] == 1 for sid in selected for kind in (Action.COPY_D2H, Action.COPY_H2D))

    @staticmethod
    def _forward_intervals(copies: list, recorder: SavedTensorRecorder) -> bool:
        """Check that selected transfers fit forward saves and backward reads."""
        first_backward = recorder.unpacks[0][1]
        # Checkpoint recomputation can save additional aliases after backward
        # starts. Each moved storage must still be saved in the forward.
        for sid in {action.storage_id for action in copies}:
            saves = [slot.op_id for slot in recorder.slots if slot.storage_id == sid]
            if not saves or min(saves) >= first_backward:
                return False
        for action in copies:
            if action.kind == Action.COPY_D2H and action.op_id >= first_backward:
                return False
            if action.kind == Action.COPY_H2D and action.op_id < first_backward:
                return False
        return True

    def _compile_prefetch(self, copies: list, recorder: SavedTensorRecorder) -> None:
        """Anchor restores to backward reads without exceeding the resident budget."""
        self.prefetch_at.clear()
        unpack_ops = [op_id for _, op_id in recorder.unpacks]
        # Round prefetch later to the next autograd access. Moving all restores
        # to backward entry would violate the planner's device-memory budget.
        for action in copies:
            if action.kind == Action.COPY_H2D:
                anchor = bisect_left(unpack_ops, action.op_id)
                first_use = next(index for index, (slot, _) in enumerate(recorder.unpacks)
                                 if recorder.slots[slot].storage_id == action.storage_id)
                self.prefetch_at.setdefault(min(anchor, first_use), []).append(action.storage_id)
        self.unpack_count = len(recorder.unpacks)

    def _compile_releases(self, schedule: Any, recorder: SavedTensorRecorder) -> None:
        """Anchor source releases to saves before the planned restore."""
        save_ops = [slot.op_id for slot in recorder.slots]
        actions = []
        for phase in (schedule.pre, schedule.post):
            for group in phase.values():
                actions.extend(group)
        for sid in self.selected:
            restore_op = next(action.op_id for action in actions
                              if action.storage_id == sid and action.kind == Action.COPY_H2D)
            deadlines = [action.op_id for action in actions if action.storage_id == sid
                         and action.kind == Action.RELEASE_DEVICE and action.op_id < restore_op]
            if deadlines:
                anchor = bisect_left(save_ops, min(deadlines))
                self.release_at.setdefault(anchor, []).append(sid)

    def _release_due_sources(self, index: int) -> None:
        for sid in self.release_at.get(index, ()):
            if sid in self._pending_release:
                self.manager.release_device(sid)
                self._pending_release.remove(sid)

    def reset(self) -> None:
        """Reset metadata after the preceding step has released its graph."""
        self._next_slot = 0
        self._bound.clear()
        self._unpacked = 0
        self._prefetched = False
        self._pending_release.clear()
        self._next_unpack = 0
        self._restored.clear()
        self._remaining_uses = dict(self._use_counts)

    def _retire_sources(self) -> None:
        for sid in tuple(self._pending_release):
            if self.manager.try_release_device(sid):
                self._pending_release.remove(sid)

    def pack(self, tensor: torch.Tensor) -> NativeSavedValue | SavedActivation:
        """Save unrelated values natively and move only planned immutable storage.

        Args:
            tensor: Value saved for backward by native autograd.
        """
        index = self._next_slot
        self._next_slot += 1
        if index >= self.slot_count:
            raise RuntimeError("saved-tensor replay save sequence differs from warmup")
        if self.save_unpack_counts is not None and self.save_unpack_counts[index] != self._next_unpack:
            raise RuntimeError("saved-tensor replay save/use order differs from warmup")
        if self._pending_release:
            self._release_due_sources(index)
        slot = self.slots.get(index)
        if slot is None:
            if self._pending_release and index % 32 == 0:
                self._retire_sources()
            return SavedNative(tensor.detach(), tensor._version, index)  # pylint: disable=protected-access
        if tensor_metadata(tensor) != slot.metadata:
            raise RuntimeError(f"saved-tensor replay metadata differs at slot={index}")
        sid = slot.storage_id
        storage_id = tensor.untyped_storage()._cdata  # pylint: disable=protected-access
        version = tensor._version  # pylint: disable=protected-access
        if sid not in self._bound:
            self._bound[sid] = (storage_id, [])
            self.manager.bind(sid, tensor)
            self.manager.copy_d2h(sid)
            self._pending_release.add(sid)
        if sid in self._restored:
            storage_id_expected = self.manager.device_storage_id(sid)
        else:
            storage_id_expected = self._bound[sid][0]
        if storage_id_expected != storage_id:
            raise RuntimeError(f"saved-tensor replay alias differs at slot={index}")
        self._bound[sid][1].append((weakref.ref(tensor), version))
        return SavedActivation(sid, slot.metadata, index)

    def _validate_forward(self) -> None:
        if self._next_slot != self._forward_slot_count or set(self._bound) != self.selected:
            raise RuntimeError("saved-tensor replay forward save count differs from warmup")
        for sid in self._bound:
            self._validate_versions(sid)
        self._release_due_sources(self._next_slot)
        self._prefetched = True

    def _validate_versions(self, sid: int) -> None:
        for reference, version in self._bound[sid][1]:
            tensor = reference()
            if tensor is not None and tensor._version != version:  # pylint: disable=protected-access
                raise RuntimeError("an offloaded saved tensor was modified in place")

    def _prefetch(self, sid: int) -> None:
        self.manager.release_device(sid)
        self.manager.copy_h2d(sid)
        self.manager.release_host(sid)
        self._pending_release.discard(sid)
        self._restored.add(sid)

    def unpack(self, packed: NativeSavedValue | SavedActivation) -> torch.Tensor:
        """Prefetch at compiled backward anchors and resolve moved saved views.

        Args:
            packed: Native saved value or activation metadata.
        """
        if not self._prefetched:
            self._validate_forward()
        if self.unpack_slots is not None:
            if (self._next_unpack >= len(self.unpack_slots)
                    or packed.slot_index != self.unpack_slots[self._next_unpack]):
                raise RuntimeError("saved-tensor replay unpack sequence differs from warmup")
        for sid in self.prefetch_at.get(self._next_unpack, ()):
            self._prefetch(sid)
        self._next_unpack += 1
        if not isinstance(packed, SavedActivation):
            return packed.unpack()
        if packed.storage_id not in self._restored:
            raise RuntimeError("saved-tensor replay unpack sequence differs from warmup")
        self._validate_versions(packed.storage_id)
        self._unpacked += 1
        shape, stride, offset, dtype, device = packed.metadata
        storage = self.manager.device_storage(packed.storage_id)
        result = torch.empty(0, dtype=dtype, device=device)
        result.set_(storage, offset, shape, stride)
        remaining_uses = self._remaining_uses.get(packed.storage_id)
        if remaining_uses is None:
            raise RuntimeError("saved-tensor replay unpack storage differs from warmup")
        remaining_uses -= 1
        self._remaining_uses[packed.storage_id] = remaining_uses
        if remaining_uses == 0:
            # The returned native view owns its storage until its backward
            # consumer finishes; the manager must not retain it afterwards.
            self.manager.release_device(packed.storage_id)
        return result

    def finish(self) -> None:
        """Require the complete recorded step and release restored device storage."""
        if self._next_slot != self.slot_count or self._unpacked != sum(self._use_counts.values()):
            raise RuntimeError("saved-tensor replay step differs from warmup")
        if self.unpack_count is not None and self._next_unpack != self.unpack_count:
            raise RuntimeError("saved-tensor replay backward use count differs from warmup")
        for sid in self.selected:
            self.manager.release_device(sid)


class ConcurrentSavedTensorReplay(SavedTensorReplay):
    """Resolve immutable forward saves independently of worker arrival order.

    Schedule speculative copies from unique reads on the consumer's own
    backward lane. Other worker interleavings and unanchored reads use demand
    restore. Actual use counts control the lifetime of each destination.
    """

    def __init__(self, manager: Any, slots: list[SavedSlot], selected: set[int]) -> None:
        """Initialize order-independent saved-tensor replay state.

        Args:
            manager: Residency manager used to restore saved storage.
            slots: Saved tensor slots recorded during warmup.
            selected: Storage IDs managed by the offload plan.
        """
        super().__init__(manager, slots, selected)
        self._unpack_lock = RLock()
        self._slot_uses: Counter = Counter()
        self._remaining_slot_uses: Counter = Counter()
        self._prefetch_by_slot: dict[int, list[int]] = {}

    def configure_unpacks(self, recorder: SavedTensorRecorder) -> None:
        """Compile per-slot use counts without imposing a cross-worker order."""
        self._slot_uses = Counter(index for index, _ in recorder.unpacks)
        self._remaining_slot_uses = self._slot_uses.copy()
        self.unpack_slots = None
        # A global unpack ordinal is ambiguous when workers race. Map each
        # planned restore to a preceding unique slot on its first user's lane.
        # A short lookahead limits speculative residency when a lane stalls.
        first_read = {}
        for pos, (slot, _) in enumerate(recorder.unpacks):
            if slot in self.slots:
                first_read.setdefault(self.slots[slot].storage_id, pos)
        for earliest, storages in self.prefetch_at.items():
            for sid in storages:
                use = first_read.get(sid)
                if use is None:
                    raise RuntimeError(f"saved-tensor replay has no recorded backward read for storage={sid}")
                for pos in range(max(earliest, use - 24), use):
                    slot, _ = recorder.unpacks[pos]
                    if (recorder.unpack_threads[pos] == recorder.unpack_threads[use]
                            and self._slot_uses[slot] == 1):
                        self._prefetch_by_slot.setdefault(slot, []).append(sid)
                        break
        self.prefetch_at.clear()

    def reset(self) -> None:
        """Start another pass with independent slot-use counters."""
        super().reset()
        self._remaining_slot_uses = self._slot_uses.copy()

    def unpack(self, packed: NativeSavedValue | SavedActivation) -> torch.Tensor:
        """Restore the requested storage once while protecting shared metadata."""
        with self._unpack_lock:
            index = packed.slot_index
            if self._remaining_slot_uses.get(index, 0) <= 0:
                raise RuntimeError("concurrent saved-tensor replay slot use differs from warmup")
            if not self._prefetched:
                self._validate_forward()
            if isinstance(packed, SavedActivation) and packed.storage_id not in self._restored:
                self._prefetch(packed.storage_id)
            for sid in self._prefetch_by_slot.get(index, ()):
                if sid not in self._restored:
                    self._prefetch(sid)
            result = super().unpack(packed)
            self._remaining_slot_uses[index] -= 1
            return result
