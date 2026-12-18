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
"""Replay a planned storage graph without imposing worker interleaving."""

from __future__ import annotations

import logging
from bisect import bisect_right
from collections import Counter, defaultdict
from typing import Any

import torch
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_flatten

from hyper_parallel.auto_parallel.hyper_offload.execution.base import BaseExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.replay.executor import ReplayExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.tensor import ShadowTensor
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType as Action

logger = logging.getLogger(__name__)


class GraphReplayExecutor(ReplayExecutor):
    """Match graph-local operations and guard storage actions by actual uses.

    The peak planner still chooses eviction gaps. Each gap is anchored after
    the recorded storage access, rather than the next globally scheduled op.
    Restores are demand-safe and the same best-effort residency target as
    warmup guides eviction when interleaving changes the recorded peak.
    """

    def __init__(self, manager: Any, schedule: Any, guide: list, memory_limit_bytes: int) -> None:
        """Index planned accesses by graph lane and storage dependency."""
        super().__init__(manager, schedule, guide, graph_replay=True)
        self._memory_limit_bytes = memory_limit_bytes
        self._remaining = Counter()
        self._use_counts = Counter()
        self._by_lane = defaultdict(list)
        self._by_inputs = defaultdict(list)
        self._by_add_inputs = defaultdict(list)
        self._accesses = defaultdict(list)
        self._copy_after = defaultdict(list)
        self._access_done = defaultdict(set)
        self._access_prefix = Counter()
        self._next_copy = Counter()
        self._ready_copies = set()
        self._pending_sources = set()
        self._retiring = set()
        self._completed = set()
        self._claimed = set()
        self._positions = {}
        self._touched = []
        self._output_types = []
        for index, op in enumerate(guide):
            self._by_lane[op.execution_lane].append(index)
            self._by_inputs[(op.name, tuple(sorted((op.input_bindings or {}).items())))].append(index)
            if op.name == "add.Tensor":
                self._by_add_inputs[tuple(sorted((op.input_bindings or {}).values()))].append(index)
            touched = set((op.input_bindings or {}).values()) | set(op.output_bindings.values())
            self._touched.append(touched)
            self._output_types.append(
                tuple(None if item is None else item[-2:] for item in (op.output_metadata or ()))
            )
            self._remaining.update(touched)
            for sid in touched:
                self._accesses[sid].append(index)
        for phase in (schedule.pre, schedule.post):
            for index, actions in phase.items():
                for action in actions:
                    if action.kind == Action.COPY_D2H:
                        # Copy only after every access on the near side of the
                        # planner's selected gap has actually completed.
                        self._copy_after[action.storage_id].append(
                            bisect_right(self._accesses[action.storage_id], index)
                        )
        for thresholds in self._copy_after.values():
            thresholds.sort()
        self._use_counts = self._remaining.copy()

    def _bindings(self, args: tuple, kwargs: dict) -> dict:
        return {index: value.storage_id for index, value in enumerate(tree_flatten((args, kwargs))[0])
                if isinstance(value, ShadowTensor)}

    def _matches(self, index: int, name: str, bindings: dict) -> bool:
        op = self._guide[index]
        return (index not in self._claimed and op.name == name
                and (op.input_bindings or {}) == bindings)

    def _match(self, func: Any, args: tuple, kwargs: dict) -> int:
        """Match the next lane operation, or a unique cross-lane gradient addition."""
        lane = self.execution_lane()
        bindings = self._bindings(args, kwargs)
        candidates = self._by_lane.get(lane, ())
        position = self._positions.get(lane, 0)
        while position < len(candidates) and candidates[position] in self._claimed:
            position += 1
        self._positions[lane] = position
        if position < len(candidates):
            index = candidates[position]
            if self._matches(index, func.__name__, bindings):
                return index
        match = self._match_inputs(func.__name__, bindings, kwargs)
        if match is not None:
            return match
        expected = self._guide[candidates[position]].name if position < len(candidates) else "<lane complete>"
        nearby = [
            (candidate, self._guide[candidate].name,
             self._guide[candidate].input_bindings, self._guide[candidate].output_bindings)
            for candidate in candidates[position:position + 6]
        ]
        raise RuntimeError(
            f"replay graph operator or metadata differs: lane={lane}, position={position}, "
            f"expected={expected}, actual={func.__name__}, input_bindings={bindings}, "
            f"nearby_guide={nearby}"
        )

    def _match_inputs(self, name: str, bindings: dict, kwargs: dict) -> int | None:
        """Identify work assigned to another lane by its storage dependencies."""
        # Engine gradient summation is charged to the branch finishing last.
        # Its tensor dependencies identify it even when that branch changes.
        if bindings:
            matches = [index for index in self._by_inputs.get((name, tuple(sorted(bindings.items()))), ())
                       if self._matches(index, name, bindings)]
            if len(matches) == 1:
                return matches[0]
            if name == "add.Tensor" and kwargs.get("alpha", 1) == 1:
                ids = Counter(bindings.values())
                matches = []
                for index in self._by_add_inputs.get(tuple(sorted(bindings.values())), ()):
                    if index in self._claimed:
                        continue
                    expected_ids = Counter((self._guide[index].input_bindings or {}).values())
                    if expected_ids == ids:
                        matches.append(index)
                if len(matches) == 1:
                    return matches[0]
        return None

    def dispatch(self, func: Any, args: tuple, kwargs: dict) -> Any:
        """Execute a worker call without advancing a shared linear cursor."""
        return BaseExecutor.dispatch(self, func, args, kwargs or {})

    @_disable_current_modes()
    def on_op_begin(self, func: Any, args: tuple, kwargs: dict) -> None:
        """Claim the matching node-local record and protect all live operands."""
        index = self._match(func, args, kwargs)
        self._claimed.add(index)
        self.op_idx = index
        self._last_func, self._last_args, self._last_kwargs = func, args, kwargs
        self._last_flat_inputs = tree_flatten((args, kwargs))
        for action in self._schedule.pre_actions(index):
            if action.kind == Action.COPY_H2D:
                if action.storage_id in self._pending_sources and not self._input_leases[action.storage_id]:
                    self.residency_manager.release_device(action.storage_id)
                    self._pending_sources.discard(action.storage_id)
                self.residency_manager.try_prefetch(action.storage_id)
            elif (action.kind == Action.RELEASE_HOST
                  and self.residency_manager.device_resident_size(action.storage_id) is not None):
                # The device copy becomes authoritative again. A later gap
                # must not retire it using the canceled snapshot's marker.
                self._pending_sources.discard(action.storage_id)
                self.residency_manager.release_host(action.storage_id)
        # Submit planned future restores before a current input's stream wait.
        # Otherwise a demanded operand delays every independent prefetch here.
        for value in self._last_flat_inputs[0]:
            if isinstance(value, ShadowTensor):
                self.residency_manager.ensure_registered(value.storage_id, value.physical_buffer)
                self.residency_manager.copy_h2d(value.storage_id)
                value.resolve()
        self._enforce_budget()
        schema = getattr(func, "_schema", None)
        if schema is not None and schema.is_mutable:
            # A cached host copy describes the old version. Never reuse it
            # after an in-place write through a managed view.
            for sid in set(self._bindings(args, kwargs).values()):
                self._pending_sources.discard(sid)
                self.residency_manager.release_host(sid)

    def _enforce_budget(self) -> None:
        """Evict unleased device buffers until only the protected working set remains."""
        while self.residency_manager.resident_bytes > self._memory_limit_bytes:
            victim = None
            for sid in self._alive_shadows:
                if self._input_leases[sid]:
                    continue
                if self.residency_manager.device_resident_size(sid) is None:
                    continue
                victim = sid
                break
            if victim is None:
                protected_sids = {
                    sid for sid, count in self._input_leases.items() if count
                }
                logger.warning(
                    "Graph replay memory budget exceeded; continuing with the protected working set. "
                    "resident_bytes=%d limit=%d protected_sids=%s",
                    self.residency_manager.resident_bytes,
                    self._memory_limit_bytes,
                    sorted(protected_sids),
                )
                return
            self.residency_manager.copy_d2h(victim)
            self.residency_manager.release_device(victim)

    @_disable_current_modes()
    def on_op_end(self, result: Any) -> Any:
        """Validate outputs, complete dependencies, and apply safe planned gaps."""
        index = self.op_idx
        op = self._guide[index]
        leaves, spec = tree_flatten(result)
        expected_types = self._output_types[index]
        actual_types = tuple((value.dtype, value.device) if isinstance(value, torch.Tensor) else None
                             for value in leaves)
        if (len(leaves) != op.output_leaf_count
                or (op.output_metadata is not None and actual_types != expected_types)):
            raise RuntimeError(f"replay graph output differs: op={index}, name={op.name}")
        result = self.apply_shadows(result, op.output_bindings, flattened=(leaves, spec))
        self._completed.add(index)
        for sid in self._touched[index]:
            self._remaining[sid] -= 1
            if not self._remaining[sid] and sid in self._retiring:
                self._retirement_queue.append(sid)
            self._access_done[sid].add(index)
            accesses = self._accesses[sid]
            while (self._access_prefix[sid] < len(accesses)
                   and accesses[self._access_prefix[sid]] in self._access_done[sid]):
                self._access_done[sid].remove(accesses[self._access_prefix[sid]])
                self._access_prefix[sid] += 1
            self._ready_copies.add(sid)
        return result

    @_disable_current_modes()
    def after_dispatch(self) -> None:
        """Run gap actions after all workers have released the source operands."""
        for sid in tuple(self._ready_copies):
            if self._input_leases[sid]:
                continue
            thresholds = self._copy_after.get(sid, ())
            ordinal = self._next_copy[sid]
            while ordinal < len(thresholds) and self._access_prefix[sid] >= thresholds[ordinal]:
                if self.residency_manager.device_resident_size(sid) is not None:
                    self.residency_manager.copy_d2h(sid)
                    self._pending_sources.add(sid)
                ordinal += 1
            self._next_copy[sid] = ordinal
            self._ready_copies.discard(sid)
        for sid in tuple(self._pending_sources):
            if not self._input_leases[sid] and self.residency_manager.try_release_device(sid):
                self._pending_sources.discard(sid)
        candidates = set()
        while self._retirement_queue:
            candidates.add(self._retirement_queue.popleft())
        for sid in candidates:
            self._retiring.add(sid)
            # Python wrapper death does not end a storage's graph lifetime:
            # saved aliases and recomputation can still consume its bytes.
            if (not self._remaining[sid] and not self._alive_shadows.get(sid)
                    and not self._input_leases[sid]):
                self.residency_manager.release_device(sid)
                self.residency_manager.release_host(sid)
                self._alive_shadows.pop(sid, None)
                self._pending_sources.discard(sid)
                self._retiring.discard(sid)
        self._enforce_budget()

    def finish(self) -> None:
        """Require every recorded graph operation exactly once."""
        if len(self._completed) != len(self._guide):
            missing = [(index, op.name, op.execution_lane) for index, op in enumerate(self._guide)
                       if index not in self._completed]
            raise RuntimeError(f"replay graph step differs; incomplete: missing={missing[:8]}, count={len(missing)}")
        # Returned tensors can outlive this session. Keep their device bytes in
        # their PhysicalBuffer, and return only unused host slots to the pool.
        for sid in tuple(self._alive_shadows):
            if self._alive_shadows[sid]:
                self.residency_manager.copy_h2d(sid)
            else:
                self.residency_manager.release_device(sid)
            self.residency_manager.release_host(sid)

    def reset(self) -> None:
        """Reset one graph pass without retaining worker-local cursors."""
        super().reset()
        self._completed.clear()
        self._claimed.clear()
        self._positions.clear()
        self._access_done.clear()
        self._access_prefix.clear()
        self._next_copy.clear()
        self._ready_copies.clear()
        self._pending_sources.clear()
        self._retiring.clear()
        self._remaining = self._use_counts.copy()
