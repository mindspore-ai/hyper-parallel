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
"""Warmup-phase executor.

During warmup, the executor records the execution trace while treating the
device residency budget as a best-effort target. It evicts available
activations and warns when the active working set cannot fit. Every input
tensor evicted in an earlier op is faulted back synchronously before dispatch.

Physical state transitions are delegated to
:class:`~offload.runtime.residency.ResidencyManager`.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any, Callable

import torch
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_flatten

from hyper_parallel.auto_parallel.hyper_offload.execution.base import BaseExecutor
from hyper_parallel.auto_parallel.hyper_offload.runtime.timer import DeviceTimer
from hyper_parallel.auto_parallel.hyper_offload.execution.tensor import ShadowTensor
from hyper_parallel.auto_parallel.hyper_offload.execution.warmup.tracker import ActivationTracker
from hyper_parallel.auto_parallel.hyper_offload.ir.replay import OpGuide
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_parallel.auto_parallel.hyper_offload.runtime.bandwidth import profile_transfer_bandwidth
from hyper_parallel.auto_parallel.hyper_offload.runtime.residency import ResidencyManager

logger = logging.getLogger(__name__)


def iter_tensors(value: Any) -> list[torch.Tensor]:
    """Return tensor leaves from an arbitrary pytree."""
    leaves, _ = tree_flatten(value)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


class WarmupExecutor(BaseExecutor):
    """Executor for the warmup phase.

    Records the execution trace while applying online best-effort budget
    enforcement. Warns when protected activations or framework allocations
    keep device memory above the configured target. Evicts the
    **oldest** activations first when the memory budget is exceeded
    (oldest-first within the same op, largest-sized entries are
    preferred as tie-breaker to minimise eviction count).
    """

    def __init__(
        self,
        residency_manager: ResidencyManager,
        memory_limit_bytes: int,
    ) -> None:
        """Initialize activation tracking under the device-residency budget."""
        super().__init__(residency_manager)
        self._memory_limit_bytes = memory_limit_bytes
        self._tracker = ActivationTracker()
        self._timer = DeviceTimer()
        self._guide: list[OpGuide] = []
        self._ops: list[TraceOp] = []
        self._input_bindings = {}
        self._framework_allocation_bytes = 0
        self._framework_storages: dict[int, Any] = {}
        self._framework_untracked_bytes = 0
        #: sid -> the op index that first produced this activation.
        self._sid_produced_at_op: dict[int, int] = {}

    # ------------------------------------------------------------------
    # Eviction policy
    # ------------------------------------------------------------------

    def _enforce_budget(self, protected_sids: set[int]) -> None:
        """Evict available warmup activations and warn if the target remains exceeded."""
        # The residency table owns buffers, not tensor lifetimes. Retire dead
        # temporaries before considering live activations for host offload.
        for sid, shadows in tuple(self._alive_shadows.items()):
            if not shadows and sid not in protected_sids:
                # Claim retirement before backend calls can re-enter dispatch.
                # A stale snapshot must not release an already-retired SID.
                if self._alive_shadows.pop(sid, None) is None:
                    continue
                self._sid_produced_at_op.pop(sid, None)
                self.residency_manager.release_device(sid)
                self.residency_manager.release_host(sid)
        framework_bytes = self._live_framework_bytes()
        while self.residency_manager.resident_bytes + framework_bytes > self._memory_limit_bytes:
            # Evict oldest first; within the same op, evict largest first.
            victim_sid: int | None = None
            victim_key: tuple[int, int] | None = None

            for sid, produced_at_op in self._sid_produced_at_op.items():
                if sid in protected_sids:
                    continue
                size = self.residency_manager.device_resident_size(sid)
                if size is None:
                    continue
                key = (produced_at_op, -size)
                if victim_key is None or key < victim_key:
                    victim_key = key
                    victim_sid = sid

            if victim_sid is None:
                logger.warning(
                    "Warmup memory budget exceeded; continuing with the protected working set. "
                    "resident_bytes=%d framework_bytes=%d limit=%d protected_sids=%s",
                    self.residency_manager.resident_bytes,
                    framework_bytes,
                    self._memory_limit_bytes,
                    sorted(protected_sids),
                )
                return

            self.residency_manager.copy_d2h(victim_sid)
            self.residency_manager.release_device(victim_sid)

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------

    @_disable_current_modes()
    def on_op_begin(self, func: Callable[..., Any], args: tuple, kwargs: dict) -> None:
        """Before op: enforce memory budget and fault inputs back to device."""
        self.op_idx = self.sequence_counter
        super().on_op_begin(func, args, kwargs)
        self.sequence_counter = self.op_idx

        protected_sids: set[int] = set()
        for t in iter_tensors((args, kwargs)):
            if (sid := self._tracker.get_activation_sid(t)) is not None:
                protected_sids.add(sid)
        protected_sids.update(sid for sid, count in self._input_leases.items() if count)
        self._enforce_budget(protected_sids)

        self._thread_state.input_bindings = {
            index: value.storage_id
            for index, value in enumerate(self._last_flat_inputs[0])
            if isinstance(value, ShadowTensor)
        }
        self._thread_state.current_lane = self.execution_lane()
        self._ops.append(None)
        self._guide.append(None)
        self._timer.start()

    @_disable_current_modes()
    def on_op_end(self, result: Any) -> Any:
        """After op: record trace, residency metadata, and return shadowed result."""
        op_duration_ms = self._timer.stop()
        func, args, kwargs = self._last_func, self._last_args, self._last_kwargs
        self._tracker.register_op_activations(iter_tensors((args, kwargs)), iter_tensors(result))
        op = TraceOp(name=func.__name__, duration_ms=op_duration_ms)
        seen = self._record_input_accesses(op, func, args, kwargs)
        leaves, output_spec, output_bindings = self._record_output_accesses(op, result, seen)
        guide = OpGuide(
            name=func.__name__,
            output_leaf_count=len(leaves),
            output_bindings=output_bindings,
            input_bindings=self._thread_state.input_bindings,
            execution_lane=self._thread_state.current_lane,
            output_metadata=tuple(self._output_metadata(value) for value in leaves),
        )
        self._ops[self.op_idx] = op
        self._guide[self.op_idx] = guide
        return self.apply_shadows(result, output_bindings, flattened=(leaves, output_spec))

    def _record_input_accesses(
        self, op: TraceOp, func: Callable, args: tuple, kwargs: dict,
    ) -> set[tuple[int, AccessKind]]:
        """Add reads and writes for the tensors passed to one operator."""
        mutated_tensor_ids = self._mutated_tensor_ids(func, args)
        seen: set[tuple[int, AccessKind]] = set()
        for tensor in iter_tensors((args, kwargs)):
            sid = self._tracker.get_activation_sid(tensor)
            if sid is None:
                continue
            is_mutated = id(tensor) in mutated_tensor_ids
            kind = AccessKind.WRITE if is_mutated else AccessKind.READ
            if (sid, kind) not in seen:
                seen.add((sid, kind))
                op.accesses.append(StorageAccess(self.op_idx, sid, kind))
        return seen

    def _record_output_accesses(
        self, op: TraceOp, result: Any, seen: set[tuple[int, AccessKind]],
    ) -> tuple[list[Any], Any, dict[int, int]]:
        """Add output writes and return pytree leaves with their activation bindings."""
        leaves, output_spec = tree_flatten(result)
        output_bindings: dict[int, int] = {}
        for leaf_index, t in enumerate(leaves):
            if not isinstance(t, torch.Tensor):
                continue
            sid = self._tracker.get_activation_sid(t)
            if sid is None:
                continue

            if (sid, AccessKind.WRITE) not in seen:
                seen.add((sid, AccessKind.WRITE))
                op.accesses.append(StorageAccess(self.op_idx, sid, AccessKind.WRITE))

            # Track the op that first produced this activation (used by
            # eviction policy: oldest-first).
            if sid not in self._sid_produced_at_op:
                self._sid_produced_at_op[sid] = self.op_idx

            output_bindings[leaf_index] = sid
        return leaves, output_spec, output_bindings

    @staticmethod
    def _output_metadata(value: Any) -> tuple | None:
        """Describe one tensor output for deterministic replay validation."""
        if not isinstance(value, torch.Tensor):
            return None
        return tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype, value.device

    @staticmethod
    def _mutated_tensor_ids(func: Callable, args: tuple) -> set[int]:
        """Identify write inputs from the operator schema."""
        mutated_tensor_ids: set[int] = set()
        if hasattr(func, "_schema") and func._schema.is_mutable:  # pylint: disable=protected-access
            flat_args = iter_tensors((args, {}))
            for idx, arg_info in enumerate(func._schema.arguments):  # pylint: disable=protected-access
                if (
                    arg_info.alias_info is not None
                    and arg_info.alias_info.is_write
                    and idx < len(flat_args)
                ):
                    mutated_tensor_ids.add(id(flat_args[idx]))

        return mutated_tensor_ids

    def _live_framework_bytes(self) -> int:
        """Count unique live framework storages without retaining their tensors."""
        live = {}
        size = self._framework_untracked_bytes
        for key, reference in self._framework_storages.items():
            storage = reference()
            if storage is not None:
                live[key] = reference
                size += storage.nbytes()
        self._framework_storages = live
        return size

    def record_framework_allocation(self, size_bytes: int, *, storages: tuple = ()) -> None:
        """Account for concurrent framework storage and enforce the warmup budget.

        Args:
            size_bytes: Fresh allocation bytes; retained conservatively without storage identities.
            storages: Unique fresh storages whose live sizes can be observed without ownership.
        """
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise ValueError("framework allocation size must be a nonnegative integer")
        with self._dispatch_lock:
            if storages:
                for storage in storages:
                    self._framework_storages[storage._cdata] = weakref.ref(storage)  # pylint: disable=protected-access
            else:
                self._framework_untracked_bytes += size_bytes
            self._framework_allocation_bytes = max(self._framework_allocation_bytes, self._live_framework_bytes())
            protected = {sid for sid, count in self._input_leases.items() if count}
            self._enforce_budget(protected)

    def finish(self) -> tuple[ActivationTrace, list[OpGuide]]:
        """Finish warmup and return recorded trace and replay guide."""
        d2h, h2d = profile_transfer_bandwidth()

        trace = ActivationTrace(
            ops=list(self._ops),
            storage_sizes=self._tracker.storage_sizes,
            retained_sids=set(self.retained_sids),
            memory_limit_bytes=self._memory_limit_bytes,
            d2h_bandwidth_gbps=d2h,
            h2d_bandwidth_gbps=h2d,
            framework_allocation_bytes=self._framework_allocation_bytes,
        )
        guide = self._guide

        self.reset()
        return trace, guide

    def reset(self) -> None:
        """Reset."""
        self._sid_produced_at_op.clear()
        self._timer.reset()
        self._ops = []
        self._guide = []
        self._input_bindings = {}
        self._framework_allocation_bytes = 0
        self._framework_storages: dict[int, Any] = {}
        self._framework_untracked_bytes = 0
        self._tracker.clear_activations()
        super().reset()
