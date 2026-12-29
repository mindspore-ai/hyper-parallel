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
"""Muon momentum-only optimizer-state swap adapter."""

# pylint: disable=protected-access

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import groupby
import math
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.muon import (
    Muon,
    _BroadcastShardBatch,
    _ShardBatch,
    _ShardPipelineBuffers,
)
from hyper_parallel.core.optimizer.optimizer import AsyncReplicateBroadcaster
from hyper_parallel.core.optimizer.sharding_category import HSDPGroupAssignment
from hyper_parallel.core.optimizer.swap_optimizer_base import (
    ParameterSwapBinding,
    StateSwapAdapter,
    SwapOptimizer as CoreSwapOptimizer,
    SwapSlot,
)

#: Muon's only persistent optimizer state that participates in swap.
MUON_STATE_KEYS = ("momentum_buffer",)

_NO_COMM = "no_comm"
_HSDP = "hsdp"


@dataclass
class MuonSwapUnit:
    """One atomic Muon update unit and the momentum slots it needs.

    A unit is never split by the pipeline: its parameters run through momentum,
    Newton-Schulz and the parameter update as one indivisible piece of work, so
    a single matrix is never partially swapped.  ``kind`` only selects which
    Muon execution path consumes the unit, and ``hsdp_assign`` keeps the
    original HSDP communication boundary intact.

    Attributes:
        group_index: Index of the owning parameter group, derived from
            ``schedule_key``.
        kind: ``"no_comm"`` for locally orthonormalized params, ``"hsdp"`` for
            an HSDP shard/replicate assignment. Derived from ``schedule_key``.
        params: Parameters this unit updates, in schedule order.
        slots: Swappable momentum-buffer slots for ``params``.
        schedule_key: Rank-independent group, kind, assignment and sub-batch indices.
        logical_nbytes: Full logical momentum bytes, independent of local ownership.
        hsdp_assign: The original assignment for ``"hsdp"`` units, else ``None``.
        post_update_params: Parameters whose post-update callbacks run after this
            unit. Only the final unit of the original Muon update boundary owns
            this tuple, in the original parameter order.
        flushes_broadcast: Whether this unit commits its assignment's parameter
            broadcast.  Only the last unit of an assignment sets it, so an
            assignment split into several NS batches still issues the single
            flush the bare schedule issues.
        logical_device: Device shared by the logical parameters before
            rank-local ownership and gradient filtering.
    """

    params: List[torch.nn.Parameter]
    slots: List[SwapSlot]
    schedule_key: Tuple[int, str, int, int]
    logical_nbytes: int
    hsdp_assign: Optional[HSDPGroupAssignment] = None
    post_update_params: Tuple[torch.nn.Parameter, ...] = ()
    flushes_broadcast: bool = False
    logical_device: Optional[torch.device] = None

    @property
    def group_index(self) -> int:
        """Return the owning parameter-group index from the schedule identity."""
        return self.schedule_key[0]

    @property
    def kind(self) -> str:
        """Return the execution-path kind from the schedule identity."""
        return self.schedule_key[1]


@dataclass
class _MuonSwapPartitionUnit:
    """Update units that must stay resident for one native Muon pipeline."""

    units: List[MuonSwapUnit]

    @property
    def logical_nbytes(self) -> int:
        """Return the rank-independent swap cost of the grouped units."""
        return sum(unit.logical_nbytes for unit in self.units)


class MuonSwapAdapter(StateSwapAdapter):
    """Swap adapter that offloads and prefetches Muon's momentum buffers.

    The adapter is the swap *coordinator* for Muon, never a second Muon
    implementation.  It replays the schedule of the unmodified ``Muon`` and
    calls that optimizer's existing execution methods -- momentum,
    Newton-Schulz, all-gather, broadcast and the parameter write-back all stay
    in ``muon.py`` as the single source of truth.  What the adapter owns is
    (a) building the atomic update-unit schedule in the original order, and
    (b) making sure the momentum buffer each unit reads is materialized on the
    device only for the duration of that unit.
    """

    @staticmethod
    def default_state_keys() -> Tuple[str, ...]:
        """Return the swap state keys a Muon optimizer owns."""
        return MUON_STATE_KEYS

    def validate(self) -> None:
        """Reject configurations the momentum-only swap path cannot preserve.

        Raises:
            ValueError: If a configured state key is not one Muon owns, or a
                parameter holds momentum state the runtime cannot rebind, or a
                custom momentum update would lose its original call boundary.
        """
        self._validate_configured_state_keys()
        if self.optimizer.momentum_update_fn is not None:
            raise ValueError(
                "Muon swap optimizer does not support momentum_update_fn because "
                "state partitioning changes its call boundary."
            )
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                self._validate_param(param)

    def _validate_configured_state_keys(self) -> None:
        """Reject a configured swap key that is not Muon state.

        ``_configured_state_keys`` shares a vocabulary with the other families
        and silently drops keys none of them implement, so Muon has to check its
        own selection explicitly: asking to swap ``exp_avg`` on a Muon optimizer
        must fail rather than quietly swap nothing.

        Raises:
            ValueError: If the configured selection names a foreign state key.
        """
        if self.config.state_keys is None:
            return
        unavailable = sorted(set(self.config.state_keys) - set(self.default_state_keys()))
        if unavailable:
            raise ValueError(
                f"Requested state keys {unavailable} are not available for {type(self.optimizer)!r}; "
                f"Muon only swaps {self.default_state_keys()}."
            )

    def _validate_param(self, param: torch.nn.Parameter) -> None:
        """Validate one parameter's momentum state is swap-compatible."""
        state = self.optimizer.state.get(param)
        if not state:
            return
        buffer = state.get("momentum_buffer")
        if buffer is None:
            return
        if getattr(param, "grad", None) is not None and getattr(param.grad, "is_sparse", False):
            raise ValueError("Muon swap optimizer only supports dense gradients.")
        local = self._runtime_local_tensor(buffer)
        if not isinstance(local, torch.Tensor):
            raise ValueError(
                f"Muon swap optimizer requires tensor momentum state, got {type(buffer)!r}."
            )
        if local.layout != torch.strided:
            raise ValueError("Muon swap optimizer requires dense momentum state.")
        if not local.is_contiguous():
            raise ValueError("Muon swap optimizer requires contiguous momentum state.")

    @staticmethod
    def _runtime_local_tensor(tensor: Any) -> Any:
        """Return the local shard of a possibly distributed tensor."""
        to_local = getattr(tensor, "to_local", None)
        return to_local() if callable(to_local) else tensor

    def _scheduled_param_ids(self) -> Optional[set[int]]:
        """Return parameters whose Muon state remains authoritative on this rank.

        ``None`` means the optimizer has no HSDP schedule and therefore all
        parameters are local. With HSDP metadata present, no-comm parameters,
        assignment owners and records without an owner retain local state.
        """
        schedule = getattr(self.optimizer, "_hsdp_assignment_batches", None)
        # ``Muon`` initialises this as an empty dict in non-HSDP runs, so an
        # empty schedule carries no ownership metadata at all: every parameter
        # is local and pre-existing momentum state must be kept.
        if not schedule:
            return None
        scheduled: set[int] = set()
        for group_index, group in enumerate(self.optimizer.param_groups):
            info = schedule.get(group_index)
            if info is None:
                scheduled.update(id(param) for param in group["params"])
                continue
            scheduled.update(id(param) for param in info.get("no_comm", []))
            for batch_group in info.get("batch_groups", []):
                for assignment in batch_group.get("sub_batches", []):
                    scheduled.update(id(param) for param in assignment.owned_params)
                    # Frozen records have no owner and are never broadcast, so
                    # their pre-existing state is not a checkpoint replica.
                    scheduled.update(
                        id(record.param) for record in assignment.all_records
                        if record.index not in assignment.owner_by_index
                    )
        return scheduled

    def _params_with_local_state(self, params: Iterable[Any]) -> Iterable[Any]:
        """Keep checkpoint-restored momentum only when authoritative locally."""
        scheduled_ids = self._scheduled_param_ids()
        if scheduled_ids is None:
            return params
        return tuple(param for param in params if id(param) in scheduled_ids)

    def initial_slots(self) -> Iterable[SwapSlot]:
        """Discover authoritative local momentum state before the first step."""
        scheduled_ids = self._scheduled_param_ids()
        slots = []
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if scheduled_ids is not None and id(param) not in scheduled_ids:
                    # State may have been primed on every rank before this
                    # wrapper was created. Drop replicated non-owner entries
                    # before the swap runtime publishes any slots.
                    self.optimizer.state.pop(param, None)
                    continue
                state = self.optimizer.state.get(param)
                if not state:
                    continue
                for key in self._configured_state_keys():
                    if key in state and (id(param), key) not in self._slots:
                        self._slots[(id(param), key)] = self._make_slot(key, state[key])
                slots.extend(self._slots_for_params([param]))
        return tuple(slots)

    # ------------------------------------------------------------------ schedule
    def prepare_step(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        """Advance steps, register momentum slots and build the unit schedule.

        The unit schedule mirrors ``Muon.step()`` exactly: the no-comm params of
        every group first, then the flattened HSDP assignment schedule, keeping
        the per-group-then-per-batch nesting so collective order across ranks is
        unchanged.

        Returns:
            Step context holding the ordered units and the step's broadcaster.

        Raises:
            ValueError: If extra step arguments are passed.
        """
        if args or kwargs:
            raise ValueError("Muon swap optimizer step does not support closure or extra arguments.")
        # The adapter's partitioner keeps every HSDP assignment inside one
        # outer swap batch when main-parameter offload is enabled. That gives
        # every local owner and replica enough time to finish the assignment's
        # callback and broadcast before its parameter storage is released.
        # The decision depends on the shared config, not local slot eligibility,
        # so all ranks retain the same batch and collective ordering.
        self.supports_parameter_batch_lifecycle = bool(
            getattr(self.config, "fp32_main_offload", False)
        )
        for group in self.optimizer.param_groups:
            group['step'] = (group.get('step') or 0) + 1

        units: List[MuonSwapUnit] = []
        num_groups = len(self.optimizer.param_groups)
        for group_index in range(num_groups):
            no_comm_params = self._no_comm_params(group_index)
            no_comm_batches = list(self._iter_unshard_batches(no_comm_params))
            for batch_index, params in enumerate(no_comm_batches):
                post_update_params = no_comm_params if batch_index == len(no_comm_batches) - 1 else ()
                units.append(self._make_unit(
                    (group_index, _NO_COMM, -1, batch_index), params, params,
                    post_update_params=post_update_params,
                ))

        linear_batches = [
            self._hsdp_linear_batches(group_index) for group_index in range(num_groups)
        ]
        max_num_batches = max((len(batches) for batches in linear_batches), default=0)
        for batch_index in range(max_num_batches):
            for group_index in range(num_groups):
                group_batches = linear_batches[group_index]
                if batch_index >= len(group_batches):
                    continue
                units.extend(self._make_hsdp_units(group_index, group_batches[batch_index], batch_index))

        return {
            "units": units,
            "broadcaster": AsyncReplicateBroadcaster(self.optimizer),
        }

    def _no_comm_params(self, group_index: int) -> List[torch.nn.Parameter]:
        """Return the params of ``group_index`` that need no HSDP collective.

        This reads the same private schedule metadata ``Muon.step()`` reads, and
        falls back to every parameter in the group when no HSDP assignment
        metadata was built for it -- the same "no HSDP info means all params are
        no_comm" rule the bare step applies.
        """
        info = getattr(self.optimizer, "_hsdp_assignment_batches", {}).get(group_index)
        if not info:
            return list(self.optimizer.unshard_params_by_group.get(group_index, []))
        return list(info.get("no_comm", []))

    def _hsdp_linear_batches(self, group_index: int) -> List[HSDPGroupAssignment]:
        """Flatten one group's nested HSDP schedule into a linear batch list."""
        info = getattr(self.optimizer, "_hsdp_assignment_batches", {}).get(group_index)
        linear_batches: List[HSDPGroupAssignment] = []
        if info:
            for batch_group in info.get("batch_groups", []):
                linear_batches.extend(batch_group.get("sub_batches", []))
        return linear_batches

    def _iter_unshard_batches(
            self,
            params: List[torch.nn.Parameter],
    ) -> Iterator[List[torch.nn.Parameter]]:
        """Plan logical batches using Muon's existing shape and memory rules."""
        for shape_group in self.optimizer._group_by_shape(params).values():
            yield from self.optimizer._split_into_memory_safe_batches(shape_group, shard_size=1)

    def _make_unit(
            self,
            schedule_key: Tuple[int, str, int, int],
            logical_params: Iterable[torch.nn.Parameter],
            params: Iterable[torch.nn.Parameter],
            hsdp_assign: Optional[HSDPGroupAssignment] = None,
            post_update_params: Iterable[torch.nn.Parameter] = (),
            flushes_broadcast: bool = False,
    ) -> MuonSwapUnit:
        """Project a logical unit onto local gradient-bearing owners and slots."""
        logical_params = list(logical_params)
        logical_nbytes = sum(
            math.prod(param.shape) * self._runtime_local_tensor(param).element_size()
            for param in logical_params
        )
        logical_devices = {self._runtime_local_tensor(param).device for param in logical_params}
        logical_device = next(iter(logical_devices)) if len(logical_devices) == 1 else None
        params = [param for param in params if param.grad is not None]
        post_update_params = tuple(
            param for param in post_update_params if param.grad is not None
        )
        # HSDP assignments contain every logical parameter, but only the local
        # owner participates in this rank's momentum update.  Register state
        # only for parameters that are actually present in this atomic unit;
        # otherwise a non-owner would retain a device/host slot indefinitely.
        for param in params:
            self._ensure_momentum_state(param)
        return MuonSwapUnit(
            params=params,
            slots=self._slots_for_params(params),
            schedule_key=schedule_key,
            logical_nbytes=logical_nbytes,
            hsdp_assign=hsdp_assign,
            post_update_params=post_update_params,
            flushes_broadcast=flushes_broadcast,
            logical_device=logical_device,
        )

    def _make_hsdp_units(
            self,
            group_index: int,
            hsdp_assign: HSDPGroupAssignment,
            assignment_index: int,
    ) -> List[MuonSwapUnit]:
        """Build the units for one HSDP assignment, in assignment order.

        Sharded assignments stay atomic because the shard executor consumes the
        entire assignment. For unsharded assignments, every rank derives all
        owners' NS batches before selecting its own local batch.
        """
        if hsdp_assign.is_shard:
            return [
                self._make_unit(
                    (group_index, _HSDP, assignment_index, 0),
                    hsdp_assign.all_params, hsdp_assign.owned_params,
                    hsdp_assign, post_update_params=hsdp_assign.owned_params,
                    flushes_broadcast=True,
                )
            ]
        params_by_owner: Dict[Tuple[int, ...], List[torch.nn.Parameter]] = {}
        for record in hsdp_assign.all_records:
            owner = hsdp_assign.owner_by_index.get(record.index)
            # Frozen records remain in all_records but have no assigned owner.
            # () is a valid owner when there are no replicate dimensions.
            if owner is None:
                continue
            params_by_owner.setdefault(owner, []).append(record.param)
        batches_by_owner = {
            owner: list(self._iter_unshard_batches(params_by_owner[owner]))
            for owner in sorted(params_by_owner)
        }
        batch_count = max((len(batches) for batches in batches_by_owner.values()), default=1)
        local_batches = batches_by_owner.get(hsdp_assign.replicate_group_ranks, [])
        units = []
        for index in range(batch_count):
            logical_params = [
                param for batches in batches_by_owner.values() if index < len(batches)
                for param in batches[index]
            ]
            local_params = local_batches[index] if index < len(local_batches) else []
            post_update_params = hsdp_assign.owned_params if index == batch_count - 1 else ()
            units.append(self._make_unit(
                (group_index, _HSDP, assignment_index, index),
                logical_params, local_params, hsdp_assign,
                post_update_params=post_update_params,
                flushes_broadcast=index == batch_count - 1,
            ))
        return units

    def _ensure_momentum_state(self, param: torch.nn.Parameter) -> None:
        """Create the host-resident momentum slot for one parameter.

        First-step state is created host-side on purpose: the design requires
        that a freshly created momentum buffer never becomes device-resident
        outside its own update unit.  Parameters without a gradient keep Muon's
        original skip semantics and get no slot at all.

        The device shell published into ``state[param]`` is what
        ``Muon._update_muon_momentum`` reads during this step.  That method only
        allocates momentum when the key is missing, so a registered slot is
        written in place and never replaced.
        """
        if self._runtime_local_tensor(param.grad).layout != torch.strided:
            raise ValueError("Muon swap optimizer only supports dense gradients.")
        state = self.optimizer.state[param]
        for key in self._configured_state_keys():
            if (id(param), key) in self._slots:
                continue
            device_tensor = self.runtime.make_empty_state_like(param)
            if not self._runtime_local_tensor(device_tensor).is_contiguous():
                raise ValueError("Muon swap optimizer requires contiguous momentum state.")
            state[key] = device_tensor
            slot = self._make_slot(key, device_tensor)
            if not slot.swappable:
                # Too small or otherwise ineligible: keep ordinary device state.
                device_tensor.zero_()
                self._slots[(id(param), key)] = slot
                continue
            slot.cpu_tensor = self.runtime.make_zero_cpu_tensor_like(param)
            slot.state = "host"
            self._slots[(id(param), key)] = slot
            self.runtime.release_device_storage(slot)

    def _slots_for_params(self, params: Iterable[torch.nn.Parameter]) -> List[SwapSlot]:
        """Return the registered momentum slots for ``params``, in order.

        Only slots the adapter already owns are returned: they carry the swap
        state (host mirror, released device storage, pending event) that the
        runtime manipulates, so rebuilding a slot here would drop that state.
        Momentum state materialized before the wrapper was created is registered
        separately by :meth:`initial_slots`.
        """
        keys = self._configured_state_keys()
        slots = []
        seen = set()
        for param in params:
            for key in keys:
                slot = self._slots.get((id(param), key))
                if slot is None or id(slot) in seen:
                    continue
                slots.append(slot)
                seen.add(id(slot))
        return slots

    # ------------------------------------------------------------------ execution
    def iter_update_units(self, step_context: Dict[str, Any]) -> List[MuonSwapUnit]:
        """Return the units built by :meth:`prepare_step`.

        Args:
            step_context: Context returned by :meth:`prepare_step`.

        Returns:
            Ordered Muon update units for this step.
        """
        return step_context["units"]

    def partition_costs(self, units: Sequence[MuonSwapUnit], step_context: Any) -> Sequence[int]:
        """Return logical momentum bytes without consulting local slots or gradients.

        Args:
            units: Ordered Muon update units.
            step_context: Unused step context supplied by the shared runtime.

        Returns:
            Rank-independent logical byte cost for every unit.
        """
        del step_context
        return [unit.logical_nbytes for unit in units]

    def partition_update_units(
            self,
            units: Sequence[MuonSwapUnit],
            step_context: Any,
    ) -> List[List[MuonSwapUnit]]:
        """Keep the minimum native overlap window resident in each swap batch.

        Args:
            units: Ordered Muon update units.
            step_context: Context returned by :meth:`prepare_step`.

        Returns:
            Swap batches with native overlap windows kept intact.
        """
        if getattr(self.config, "fp32_main_offload", False):
            partitions = self._build_parameter_lifecycle_partitions(list(units))
            planned = self.runtime.partition(
                partitions,
                unit_costs=[partition.logical_nbytes for partition in partitions],
            )
            return [
                [unit for partition in batch for unit in partition.units]
                for batch in planned
            ]
        if not self.optimizer.overlap_shard_comm:
            return super().partition_update_units(units, step_context)

        partitions = self._build_overlap_partitions(list(units))
        if partitions is None:
            return super().partition_update_units(units, step_context)
        planned = self.runtime.partition(
            partitions,
            unit_costs=[partition.logical_nbytes for partition in partitions],
        )
        return [
            [unit for partition in batch for unit in partition.units]
            for batch in planned
        ]

    def _build_parameter_lifecycle_partitions(
            self,
            units: List[MuonSwapUnit],
    ) -> List[_MuonSwapPartitionUnit]:
        """Keep assignment and callback storage live through their completion.

        HSDP units from one assignment collectively update and broadcast the
        full assignment, so they form one outer parameter-residency window.
        A ``post_update_fn`` on no-comm parameters has the same group-wide
        lifetime and keeps that parameter group's local units together.
        Partition boundaries depend only on the logical unit schedule and the
        shared offload config, never on this rank's registered slots.
        """
        partitions: List[_MuonSwapPartitionUnit] = []
        index = 0
        while index < len(units):
            first = units[index]
            grouped = [first]
            index += 1
            group_no_comm_callback = (
                first.kind == _NO_COMM and self.optimizer.post_update_fn is not None
            )
            while index < len(units):
                candidate = units[index]
                same_assignment = (
                    first.hsdp_assign is not None
                    and candidate.hsdp_assign is first.hsdp_assign
                )
                same_no_comm_callback = (
                    group_no_comm_callback
                    and candidate.kind == _NO_COMM
                    and candidate.group_index == first.group_index
                )
                if not (same_assignment or same_no_comm_callback):
                    break
                grouped.append(candidate)
                index += 1
            partitions.append(_MuonSwapPartitionUnit(grouped))
        return partitions

    def run_pipeline(
            self,
            batches: Sequence[Sequence[MuonSwapUnit]],
            step_context: Any,
    ) -> None:
        """Keep one native shard pipeline alive across logical swap batches."""
        batch_lists = [list(batch) for batch in batches]
        if not self._supports_cross_partition_pipeline(batch_lists):
            super().run_pipeline(batch_lists, step_context)
            return

        pipeline = _MuonCrossPartitionPipeline(
            self,
            step_context["broadcaster"],
        )
        try:
            self.runtime.run_delayed_pipeline(
                batch_lists,
                step_context,
                pipeline.consume_batch,
                pipeline.finish,
            )
        except Exception:
            pipeline.abort()
            raise

    def _supports_cross_partition_pipeline(
            self,
            batches: Sequence[Sequence[MuonSwapUnit]],
    ) -> bool:
        """Return whether logical batches contain a shard run crossing a boundary."""
        if getattr(self.config, "fp32_main_offload", False):
            return False
        if not self.optimizer.overlap_shard_comm or len(batches) < 2:
            return False
        if any(unit.kind != _HSDP for batch in batches for unit in batch):
            return False
        if not self.runtime.supports_delayed_pipeline(batches):
            return False
        for current, following in zip(batches, batches[1:]):
            if not current or not following:
                continue
            current_key = self._shard_pipeline_key(current[-1])
            following_key = self._shard_pipeline_key(following[0])
            if current_key is not None and current_key == following_key:
                return True
        return False

    def _build_overlap_partitions(
            self,
            units: List[MuonSwapUnit],
    ) -> Optional[List[_MuonSwapPartitionUnit]]:
        """Pair shard units and attach local work to otherwise single-unit runs."""
        pipeline_local_keys = {
            (unit.group_index, key[0])
            for unit in units
            for key in (self._shard_pipeline_key(unit),)
            if key is not None
        }
        if not pipeline_local_keys:
            return None

        partitions, local_partitions, target_partitions = self._group_overlap_partitions(
            units,
            pipeline_local_keys,
        )
        moved_partition_ids = self._attach_local_overlap_partitions(local_partitions, target_partitions)
        return [partition for partition in partitions if id(partition) not in moved_partition_ids]

    def _group_overlap_partitions(
            self,
            units: List[MuonSwapUnit],
            pipeline_local_keys: set[Tuple[int, torch.device]],
    ) -> Tuple[
        List[_MuonSwapPartitionUnit],
        Dict[Tuple[int, torch.device], deque],
        Dict[Tuple[int, torch.device], deque],
    ]:
        """Build shard pairs and index movable local and singleton shard units."""
        local_partitions: Dict[Tuple[int, torch.device], deque] = defaultdict(deque)
        target_partitions: Dict[Tuple[int, torch.device], deque] = defaultdict(deque)
        partitions: List[_MuonSwapPartitionUnit] = []

        for key, run in groupby(units, key=self._shard_pipeline_key):
            run_units = list(run)
            if key is None:
                for unit in run_units:
                    partition = _MuonSwapPartitionUnit([unit])
                    partitions.append(partition)
                    local_key = self._local_overlap_key(unit, pipeline_local_keys)
                    if local_key is not None:
                        local_partitions[local_key].append(partition)
                continue

            for start in range(0, len(run_units), 2):
                partition = _MuonSwapPartitionUnit(run_units[start:start + 2])
                partitions.append(partition)
                if len(partition.units) == 1:
                    unit = partition.units[0]
                    target_partitions[(unit.group_index, key[0])].append(partition)
        return partitions, local_partitions, target_partitions

    @staticmethod
    def _attach_local_overlap_partitions(
            local_partitions: Dict[Tuple[int, torch.device], deque],
            target_partitions: Dict[Tuple[int, torch.device], deque],
    ) -> set[int]:
        """Move at most one matching local unit into every singleton shard window."""
        moved_partition_ids = set()
        for local_key, targets in target_partitions.items():
            candidates = local_partitions.get(local_key)
            while candidates and targets:
                local_partition = candidates.popleft()
                targets.popleft().units.extend(local_partition.units)
                moved_partition_ids.add(id(local_partition))
        return moved_partition_ids

    def step_batch(self, batch: List[MuonSwapUnit], step_context: Dict[str, Any]) -> None:
        """Run one prefetched batch of Muon update units.

        The runtime has already waited for this batch's H2D before calling in,
        so every slot the batch reads is device-resident here.

        Args:
            batch: Resident update units assigned to this swap partition.
            step_context: Context holding the step broadcaster.
        """
        broadcaster = step_context["broadcaster"]
        if self.optimizer.overlap_shard_comm:
            self._run_overlap_batch(batch, broadcaster)
            return
        for unit in batch:
            self._run_unit(unit, broadcaster)

    def _run_overlap_batch(
            self,
            batch: List[MuonSwapUnit],
            broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Run overlap-eligible units through Muon's native shard pipeline.

        Swap batches remain the residency boundary: only momentum slots already
        prefetched for ``batch`` may participate in a run. Muon reconnects its
        final apply event to the current compute stream before returning, so the
        swap runtime can safely use its existing current-stream event for D2H.
        """
        pipeline_local_keys = {
            (unit.group_index, key[0])
            for unit in batch
            for key in (self._shard_pipeline_key(unit),)
            if key is not None
        }
        if not pipeline_local_keys:
            self._run_units(batch, broadcaster)
            return

        remaining, local_batches = self._extract_local_overlap_batches(
            batch, pipeline_local_keys,
        )
        runs = self._build_overlap_runs(remaining)
        shard_runs, quotas = self._plan_local_overlap(runs, local_batches)
        self._execute_overlap_runs(runs, shard_runs, local_batches, quotas, broadcaster)
        self._drain_local_batches(local_batches)

    def _extract_local_overlap_batches(
            self,
            batch: List[MuonSwapUnit],
            pipeline_local_keys: set[Tuple[int, torch.device]],
    ) -> Tuple[List[MuonSwapUnit], Dict[Any, Any]]:
        """Move independent resident units into Muon's local work queues."""
        local_batches = {}
        local_unit_ids = set()
        for unit in batch:
            local_key = self._local_overlap_key(unit, pipeline_local_keys)
            if local_key is None:
                continue
            if unit.params:
                local_batches.setdefault(local_key, deque()).append(unit.params)
            local_unit_ids.add(id(unit))
        return [unit for unit in batch if id(unit) not in local_unit_ids], local_batches

    def _build_overlap_runs(self, units: List[MuonSwapUnit]) -> List[Tuple[Any, List[MuonSwapUnit]]]:
        """Group consecutive units by Muon's native shard pipeline key."""
        return [
            (key, list(units))
            for key, units in groupby(units, key=self._shard_pipeline_key)
        ]

    def _plan_local_overlap(
            self,
            runs: List[Tuple[Any, List[MuonSwapUnit]]],
            local_batches: Dict[Any, Any],
    ) -> Tuple[Dict[int, Any], Dict[Any, Any]]:
        """Plan local windows from the resident shard parameters only."""
        if not local_batches:
            return {}, {}
        shard_runs = {}
        counts = defaultdict(int)
        for run_index, (key, units) in enumerate(runs):
            if key is None:
                continue
            batches = list(self._iter_shard_batches(units))
            shard_runs[run_index] = batches
            if batches:
                counts[batches[0].group_idx, key[0]] += 1
            for shard_batch in batches:
                counts[shard_batch.group_idx, key[0]] += 1

        quotas = {}
        for local_key, windows in counts.items():
            num_local = len(local_batches.get(local_key, ()))
            if num_local:
                quotas[local_key] = deque(
                    (index + 1) * num_local // windows - index * num_local // windows
                    for index in range(windows)
                )
        return shard_runs, quotas

    def _execute_overlap_runs(
            self,
            runs: List[Tuple[Any, List[MuonSwapUnit]]],
            shard_runs: Dict[int, Any],
            local_batches: Dict[Any, Any],
            quotas: Dict[Any, Any],
            broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Execute serial runs and native Muon shard pipeline runs in order."""
        for run_index, (key, units) in enumerate(runs):
            if key is None:
                self._run_units(units, broadcaster)
                continue
            planned_batches = shard_runs.get(run_index)
            if planned_batches is None:
                planned_batches = self._iter_shard_batches(units)
            shard_batches = iter(planned_batches)
            self.optimizer._process_shard_pipeline(
                shard_batches, key[0], broadcaster, local_batches, quotas,
            )

    def _iter_shard_batches(self, units: Iterable[MuonSwapUnit]) -> Iterator[_ShardBatch]:
        """Build native shard batches without changing assignment membership.

        ``unit.params`` is the local projection whose active momentum state is
        resident in this swap batch.  Muon's shard collectives, however, are
        defined over the complete owner assignment, including parameters whose
        gradient is absent on this step.  Keep those two concerns separate so
        batch boundaries and collective payloads stay identical to native Muon.
        """
        for unit in units:
            assignment = unit.hsdp_assign
            if assignment is None:
                raise RuntimeError("Muon swap shard pipeline unit is missing its group assignment.")
            shard_size = dist.get_world_size(assignment.shard_pgs[0])
            batches = self.optimizer._split_into_memory_safe_batches(
                assignment.owned_params,
                shard_size,
                shard_size,
            )
            for batch_index, params in enumerate(batches):
                yield _ShardBatch(
                    unit.group_index,
                    assignment,
                    params,
                    batch_index == len(batches) - 1,
                )

    def _drain_local_batches(self, local_batches: Dict[Any, Any]) -> None:
        """Run local work left after the shard communication windows."""
        for (group_index, _), queue in local_batches.items():
            while queue:
                self.optimizer._run_local_batch(group_index, queue)

    def _run_units(
            self,
            units: Iterable[MuonSwapUnit],
            broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Run units through the serial swap path in schedule order."""
        for unit in units:
            self._run_unit(unit, broadcaster)

    def _shard_pipeline_key(self, unit: MuonSwapUnit) -> Any:
        """Return Muon's overlap key for one sharded swap unit."""
        if unit.kind != _HSDP or unit.hsdp_assign is None:
            return None
        return self.optimizer._shard_pipeline_key((unit.group_index, unit.hsdp_assign))

    def _local_overlap_key(
            self,
            unit: MuonSwapUnit,
            pipeline_local_keys: set[Tuple[int, torch.device]],
    ) -> Optional[Tuple[int, torch.device]]:
        """Return the matching shard run for independent local work."""
        if unit.kind == _HSDP:
            assignment = unit.hsdp_assign
            if assignment is None or assignment.is_shard or assignment.is_replicated:
                return None
        elif unit.kind != _NO_COMM:
            return None

        if unit.logical_device is None:
            return None
        local_key = unit.group_index, unit.logical_device
        return local_key if local_key in pipeline_local_keys else None

    def _run_unit(self, unit: MuonSwapUnit, broadcaster: AsyncReplicateBroadcaster) -> None:
        """Run one atomic update unit with the matching Muon method."""
        kind = unit.kind
        if kind not in (_NO_COMM, _HSDP):
            raise ValueError(f"Unknown Muon swap unit kind {kind!r}.")
        group = self.optimizer.param_groups[unit.group_index]
        ns_inputs = self.optimizer._update_muon_momentum(group, unit.params)
        if kind == _NO_COMM:
            self._apply_unshard_update(group, ns_inputs)
        else:
            hsdp_assign = unit.hsdp_assign
            if hsdp_assign is None:
                raise RuntimeError("Muon swap HSDP unit is missing its group assignment.")
            if hsdp_assign.is_shard:
                self.optimizer._process_shard_params(
                    group, ns_inputs, [hsdp_assign], unit.group_index,
                    buffer_cache={},
                )
            else:
                self._apply_unshard_update(group, ns_inputs)
        if self.optimizer.post_update_fn is not None and unit.post_update_params:
            self.optimizer._run_post_update_fn(group, unit.post_update_params)
        # Flush at the global assignment boundary, after owner callbacks, even
        # when this rank has no local updates in the last logical unit.
        if unit.flushes_broadcast:
            broadcaster.flush_group(unit.hsdp_assign)

    def _apply_unshard_update(
            self,
            group: Dict[str, Any],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
    ) -> None:
        """Run the unsharded NS and parameter update for one unit."""
        if not ns_inputs:
            return
        # Muon's own helper re-groups by shape and re-splits into memory-safe
        # batches; a unit's params are already one such batch, so the split is a
        # single group and the boundary cannot drift.
        self.optimizer._process_unshard_params(group, ns_inputs)

    def finish_step(self, step_context: Any) -> None:
        """Wait for every parameter broadcast issued during this step.

        Args:
            step_context: Context holding the step broadcaster.
        """
        step_context["broadcaster"].wait_all()

    def after_parameter_batch(
            self,
            batch: Sequence[MuonSwapUnit],
            step_context: Dict[str, Any],
    ) -> None:
        """Complete broadcasts before parameter slots leave this batch.

        The broadcaster unpacks completed receive buffers into the original
        parameter storage in ``wait_all``. Any parameter slot used by this
        batch must remain device-resident through that unpack. Ranks without
        local parameter slots can retain the usual cross-batch overlap.
        """
        if self.parameter_slots_for_batch(batch):
            step_context["broadcaster"].wait_all()


class _MuonCrossPartitionPipeline:
    """Incrementally replay Muon's shard pipeline over swap residency windows.

    The class only schedules Muon's existing gather, Newton-Schulz, broadcast
    and apply helpers.  It does not implement optimizer math.  A swap batch is
    reported complete after every momentum buffer in it has been consumed, so
    the packed runtime may reuse that batch's staging arena without breaking the
    communication pipeline.
    """

    def __init__(
            self,
            adapter: MuonSwapAdapter,
            broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Bind the adapter and initialize an empty native pipeline."""
        self.adapter = adapter
        self.optimizer = adapter.optimizer
        self.broadcaster = broadcaster
        self._remaining: Dict[int, int] = {}
        self._fed = set()
        self._reported = set()
        self._report_completion: Optional[Callable[[int], None]] = None
        self._candidate = None
        self._active_key = None
        self._active_batch = None
        self._active_inputs = None
        self._active_coords = None
        self._pending = None
        self._buffers = None
        self._devices = set()

    def consume_batch(
            self,
            batch_index: int,
            units: List[MuonSwapUnit],
            step_context: Any,
            report_completion: Callable[[int], None],
    ) -> None:
        """Feed one resident swap batch and immediately report releasable state."""
        del step_context
        self._report_completion = report_completion
        try:
            operations = self._plan_operations(batch_index, units)
            self._remaining[batch_index] = len(operations)
            for operation, key, unit, shard_batch in operations:
                if operation == "serial":
                    self._flush_segment()
                    self.adapter._run_unit(unit, self.broadcaster)
                    self._complete_operation(batch_index)
                    continue
                if self._active_key is not None and key != self._active_key:
                    self._flush_segment()
                self._push_shard(batch_index, key, unit, shard_batch)

            self._fed.add(batch_index)
            self._mark_ready(batch_index)
        finally:
            self._report_completion = None

    def _plan_operations(
            self,
            batch_index: int,
            units: List[MuonSwapUnit],
    ) -> List[Tuple[str, Any, MuonSwapUnit, Optional[_ShardBatch]]]:
        """Materialize operation counts before callbacks can complete a batch."""
        del batch_index
        operations = []
        for unit in units:
            key = self.adapter._shard_pipeline_key(unit)
            if key is None:
                operations.append(("serial", None, unit, None))
                continue
            shard_batches = list(self.adapter._iter_shard_batches((unit,)))
            if not shard_batches:
                operations.append(("serial", None, unit, None))
                continue
            self._devices.add(key[0])
            operations.extend(("shard", key, unit, shard_batch) for shard_batch in shard_batches)
        return operations

    def _push_shard(
            self,
            owner: int,
            key: Any,
            unit: MuonSwapUnit,
            batch: _ShardBatch,
    ) -> None:
        """Append one shard batch, starting overlap when its successor arrives."""
        if self._candidate is not None:
            candidate_owner, candidate_key, _, candidate_batch = self._candidate
            if candidate_key != key:
                self._flush_segment()
            else:
                self._start_pipeline(candidate_owner, candidate_key, candidate_batch)
                self._candidate = None
                self._advance_pipeline(owner, batch)
                return

        if self._active_batch is None:
            self._candidate = (owner, key, unit, batch)
            self._active_key = key
            return
        self._advance_pipeline(owner, batch)

    def _start_pipeline(self, owner: int, key: Any, batch: _ShardBatch) -> None:
        """Prepare the first shard batch once a second batch proves overlap useful."""
        self._active_key = key
        self._buffers = _ShardPipelineBuffers()
        self._active_batch = batch
        self._active_inputs, self._active_coords = self.optimizer._prepare_shard_batch(
            batch,
            self._buffers,
            lambda: None,
        )
        # Prepare has updated momentum and moved all following work onto
        # independent pipeline buffers, so the packed state may leave now.
        self._complete_operation(owner)

    def _advance_pipeline(self, owner: int, batch: _ShardBatch) -> None:
        """Gather the following shard while computing and broadcasting the active one."""
        inputs, coords = self.optimizer._prepare_shard_batch(
            batch,
            self._buffers,
            self._compute_active,
        )
        self._active_batch = batch
        self._active_inputs = inputs
        self._active_coords = coords
        self._complete_operation(owner)

    def _compute_active(self) -> None:
        """Run Muon's unchanged compute/broadcast body for the active shard."""
        batch = self._active_batch
        pg = batch.assignment.shard_pgs[0]
        with torch.profiler.record_function("muon.pipeline.ns"):
            updates = self.optimizer._compute_shard_updates(
                self._active_inputs,
                self.optimizer.param_groups[batch.group_idx],
                dist.get_world_size(pg),
            )

        if self._pending is not None:
            self.optimizer._apply_pipeline_batch(self._pending, self.broadcaster)

        with torch.profiler.record_function("muon.pipeline.broadcast"):
            packed = self.optimizer._pack_shard_updates(
                batch.params,
                updates,
                self._active_coords,
                (dist.get_rank(pg),),
                device=self._active_key[0],
                buffer_cache=self._buffers.broadcast,
            )
            works = self.optimizer._launch_shard_axis_broadcasts(packed, pg, 0, ())
        self._pending = _BroadcastShardBatch(batch, packed, works)

    def _flush_segment(self) -> None:
        """Finish the current key, retaining Muon's serial single-batch behavior."""
        if self._candidate is not None:
            owner, _, unit, _ = self._candidate
            self.adapter._run_unit(unit, self.broadcaster)
            self._complete_operation(owner)
            self._candidate = None
            self._active_key = None
            return
        if self._active_batch is None:
            self._active_key = None
            return

        self._compute_active()
        self.optimizer._apply_pipeline_batch(self._pending, self.broadcaster)
        self._active_key = None
        self._active_batch = None
        self._active_inputs = None
        self._active_coords = None
        self._pending = None
        self._buffers = None

    def _complete_operation(self, owner: int) -> None:
        """Account for one operation after its momentum state is no longer read."""
        remaining = self._remaining[owner] - 1
        if remaining < 0:
            raise RuntimeError(f"Muon swap batch {owner} completed more work than planned.")
        self._remaining[owner] = remaining
        self._mark_ready(owner)

    def _mark_ready(self, owner: int) -> None:
        """Immediately report a fully fed batch whose momentum is no longer read."""
        if owner not in self._fed or self._remaining.get(owner) != 0 or owner in self._reported:
            return
        if self._report_completion is None:
            raise RuntimeError("Muon swap completion was produced outside the packed runtime callback.")
        self._reported.add(owner)
        self._report_completion(owner)

    def finish(self, step_context: Any, report_completion: Callable[[int], None]) -> None:
        """Flush the final native pipeline and immediately release remaining state."""
        del step_context
        self._report_completion = report_completion
        try:
            self._flush_segment()
            incomplete = {owner: count for owner, count in self._remaining.items() if count}
            if incomplete:
                raise RuntimeError(f"Muon cross-partition pipeline left incomplete work: {incomplete}.")
        finally:
            self._report_completion = None

    def abort(self) -> None:
        """Drain submitted device collectives before pipeline scratch is released."""
        for device in self._devices:
            getattr(torch, device.type).synchronize(device)


def build_muon_swap_adapter(optimizer: Any, config: Any, runtime: Any) -> MuonSwapAdapter:
    """Build the Muon swap adapter for ``optimizer``.

    Args:
        optimizer: Muon optimizer instance.
        config: Resolved ``SwapOptimizerConfig``.
        runtime: Shared ``PipelineSwapRuntime``.

    Returns:
        The Muon swap adapter.

    Raises:
        ValueError: If ``optimizer`` is not a Muon optimizer.
    """
    if not isinstance(optimizer, Muon):
        raise ValueError(
            "Swap muon only supports hyper_parallel.core.optimizer.muon.Muon. "
            f"Got {type(optimizer)!r}."
        )
    return MuonSwapAdapter(optimizer, config, runtime)


def swap_muon(
        optimizer: Any,
        config: Any,
        *,
        parameter_bindings: Optional[Sequence[ParameterSwapBinding]] = None,
) -> Any:
    """Wrap a Muon optimizer with momentum-only state swap.

    Args:
        optimizer: Muon optimizer instance.
        config: Resolved ``SwapOptimizerConfig``. Packed swap preserves Muon's
            logical units and only coalesces their momentum transfers.
        parameter_bindings: Optional explicit main-to-model bindings for this leaf.

    Returns:
        The shared core swap-optimizer wrapper.
    """
    return CoreSwapOptimizer(
        optimizer,
        config,
        adapter_factory=build_muon_swap_adapter,
        parameter_bindings=parameter_bindings,
    )
