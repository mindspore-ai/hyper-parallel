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
"""HyperOffload pass over AOTAutograd forward/backward FX graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import fx
from torch._functorch.partitioners import default_partition

from hyper_parallel.auto_parallel.hyper_offload.api.config import OffloadConfig
from hyper_parallel.auto_parallel.hyper_offload.compilation.graph_adapter import GraphPlanningInput
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType, ResidencySchedule
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import AccessKind, ActivationTrace
from hyper_parallel.auto_parallel.hyper_offload.planning._peak_model import build_profile
from hyper_parallel.auto_parallel.hyper_offload.planning.peak import PeakResidencyPlanner
from hyper_parallel.auto_parallel.hyper_offload.compilation.transfers import (
    GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT, GRAPH_MEMORY_GUARD,
)


@dataclass(frozen=True)
class GraphOffloadPlan:
    """Compile-time placement decisions for one forward/backward graph pair."""

    selected: tuple[str, ...]
    host_bytes: int
    saved_bytes: int
    resident_saved_bytes: int
    activation_peak_bytes: int = 0
    resident_peak_bytes: int = 0
    trace: ActivationTrace | None = None
    schedule: ResidencySchedule | None = None


@dataclass
class _ActionPlacements:
    """Operation positions for each transfer action kind."""

    copies: dict
    reloads: dict
    releases: dict


@dataclass
class _LoweringState:
    """Mutable FX nodes and metadata shared while lowering a schedule."""

    captured: GraphPlanningInput
    schedule: ResidencySchedule
    forward: fx.GraphModule
    backward: fx.GraphModule
    resident: list[int]
    placements: dict
    outputs: list
    hosts: dict
    restored: dict
    budget: int


class HyperOffloadPass:
    """Plan and lower activation offload as an AOTAutograd partition pass.

    Install an instance as ``partition_fn`` in an existing AOTAutograd backend.
    The pass uses static metadata and the eager planner; it does not execute
    training for calibration. Graph compilers and the training loop stay owned
    by the caller. Each instance retains its compile-time plans for inspection.

    Args:
        config: Shared eager/graph activation budgets and planner.
        partition_fn: Existing AOT partitioner, or the default partitioner.
        min_offload_bytes: Keep smaller saved activations on device.
        async_transfers: Use dedicated transfer streams on accelerators.
    """

    def __init__(
        self, config: OffloadConfig, *, partition_fn: Callable = default_partition,
        min_offload_bytes: int = 0, async_transfers: bool = True,
    ) -> None:
        """Validate graph budgets and retain the caller's partitioner."""
        for name in ("max_resident_activation_mb", "max_offload_activation_mb"):
            budget = getattr(config, name)
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if isinstance(min_offload_bytes, bool) or not isinstance(min_offload_bytes, int) or min_offload_bytes < 0:
            raise ValueError("min_offload_bytes must be a nonnegative integer")
        if not isinstance(async_transfers, bool):
            raise ValueError("async_transfers must be a bool")
        self.async_transfers = async_transfers
        self.min_offload_bytes = min_offload_bytes
        self.config = config
        self.planner = config.planner if config.planner is not None else PeakResidencyPlanner()
        if not callable(partition_fn):
            raise ValueError("partition_fn must be callable")
        self.partition_fn = partition_fn
        self.plans: list[GraphOffloadPlan] = []

    def __call__(self, joint: fx.GraphModule, inputs: list, **kwargs: Any) -> tuple:
        """Partition a joint graph and apply offload before kernel compilation."""
        forward, backward = self.partition_fn(joint, inputs, **kwargs)
        self.plans.append(self.run(forward, backward, kwargs["num_fwd_outputs"]))
        return forward, backward

    def run(self, forward: fx.GraphModule, backward: fx.GraphModule, count: int) -> GraphOffloadPlan:
        """Transform a partitioned graph pair in place and return its static plan."""
        captured, schedule, resident = self._plan(forward, backward, count)
        selected = self._placements(captured, schedule)
        profile = build_profile(captured.trace)
        host_bytes = sum(captured.trace.storage_sizes[sid] for sid in selected)
        self._lower_schedule(captured, schedule, forward, backward, resident)
        for module in (forward, backward):
            module.graph.lint()
            module.recompile()
        return GraphOffloadPlan(
            tuple(captured.saved[sid].value.name for sid in selected), host_bytes, captured.saved_bytes,
            captured.saved_bytes - host_bytes, max(profile.resident_bytes, default=0),
            max(resident, default=0), captured.trace, schedule,
        )

    def _plan(
        self, forward: fx.GraphModule, backward: fx.GraphModule, count: int,
    ) -> tuple[GraphPlanningInput, ResidencySchedule, list[int]]:
        """Build static shared actions and their modeled resident storage."""
        captured = GraphPlanningInput.build(
            forward, backward, count, self.config.max_resident_activation_mb * 1024**2,
            self.config.max_offload_activation_mb * 1024**2, self.min_offload_bytes,
        )
        schedule = self.planner.build(captured.trace)
        self._apply_host_budget(captured, schedule)
        resident = list(build_profile(captured.trace).resident_bytes)
        for sid, (_, reload, release) in self._placements(captured, schedule).items():
            for index in range(release + 1, reload):
                resident[index] -= captured.trace.storage_sizes[sid]
        return captured, schedule, resident

    @staticmethod
    def _apply_host_budget(captured: GraphPlanningInput, schedule: ResidencySchedule) -> None:
        """Keep the common planner's ordered choices within the FX host cap.

        The shared eager planner does not own a host budget. FX adapts its
        schedule by retaining the earliest affordable transfer pairs, then
        lowering only those complete pairs.
        """
        copies = []
        for actions in schedule.post.values():
            for action in actions:
                if action.kind == ResidencyActionType.COPY_D2H:
                    copies.append(action)
        accepted, used = set(), 0
        for action in sorted(copies, key=lambda item: (item.op_id, item.storage_id)):
            size = captured.trace.storage_sizes[action.storage_id]
            if used + size <= captured.host_limit_bytes:
                accepted.add(action.storage_id)
                used += size
        candidates = {action.storage_id for action in copies}
        if len(accepted) == len(candidates):
            return
        for table in (schedule.pre, schedule.post):
            for op_id, actions in table.items():
                table[op_id] = [
                    action for action in actions
                    if action.storage_id not in candidates or action.storage_id in accepted
                ]

    @staticmethod
    def _placements(captured: GraphPlanningInput, schedule: ResidencySchedule) -> dict[int, tuple[int, int, int]]:
        """Validate common IR boundaries before mutating either graph."""
        placements = HyperOffloadPass._collect_action_placements(captured, schedule)
        # The eager planner can move transfers across wrapper and graph
        # boundaries. An AOT pair cannot: its source is consumed by the final
        # forward node, and backward placeholders are only available at graph
        # entry. Adapt these actions to the real FX lifetime boundary.
        HyperOffloadPass._move_to_graph_boundaries(captured, schedule, placements)
        if placements.copies.keys() != placements.reloads.keys():
            raise ValueError("planner must pair each graph offload with a reload")
        result = HyperOffloadPass._validate_placement_lifetimes(captured, placements)
        if sum(captured.trace.storage_sizes[sid] for sid in result) > captured.host_limit_bytes:
            raise ValueError("planner exceeded the graph host memory budget")
        return result

    @staticmethod
    def _collect_action_placements(captured, schedule):
        """Index valid planner actions by storage and transfer kind."""
        placements = _ActionPlacements({}, {}, {})
        action_tables = (
            (schedule.post, ResidencyActionType.COPY_D2H, placements.copies),
            (schedule.pre, ResidencyActionType.COPY_H2D, placements.reloads),
            (schedule.post, ResidencyActionType.RELEASE_DEVICE, placements.releases),
        )
        for table, expected, destination in action_tables:
            for index, actions in table.items():
                for action in actions:
                    if action.kind != expected:
                        continue
                    if expected == ResidencyActionType.RELEASE_DEVICE and action.storage_id not in placements.copies:
                        continue
                    if action.op_id != index or not 0 <= index < len(captured.nodes):
                        raise ValueError("planner emitted an invalid graph operation position")
                    if action.storage_id in destination:
                        if expected == ResidencyActionType.RELEASE_DEVICE:
                            destination[action.storage_id] = min(index, destination[action.storage_id])
                            continue
                        raise ValueError("FX supports one forward/backward eviction interval per storage")
                    destination[action.storage_id] = index
        return placements

    @staticmethod
    def _move_to_graph_boundaries(captured, schedule, placements):
        """Move paired transfers to boundaries representable by AOTAutograd."""
        if placements.copies.keys() != placements.reloads.keys():
            return
        for sid, copy_index in placements.copies.items():
            binding = captured.saved.get(sid)
            if binding is None or sid not in placements.releases:
                continue
            action_changes = (
                (schedule.post, copy_index, binding.last_forward, ResidencyActionType.COPY_D2H),
                (schedule.pre, placements.reloads[sid], binding.first_backward, ResidencyActionType.COPY_H2D),
                (schedule.pre, placements.reloads[sid], binding.first_backward, ResidencyActionType.RELEASE_HOST),
                (schedule.post, placements.releases[sid], binding.last_forward, ResidencyActionType.RELEASE_DEVICE),
            )
            for table, old_index, new_index, kind in action_changes:
                table[old_index] = [
                    action for action in table.get(old_index, [])
                    if not (action.storage_id == sid and action.kind == kind)
                ]
                if table is schedule.post:
                    schedule.add_post(new_index, kind, sid)
                else:
                    schedule.add_pre(new_index, kind, sid)
            placements.copies[sid] = binding.last_forward
            placements.reloads[sid] = binding.first_backward
            placements.releases[sid] = binding.last_forward

    @staticmethod
    def _validate_placement_lifetimes(captured, placements):
        """Check paired offload intervals against FX lifetimes."""
        result = {}
        for sid, copy in placements.copies.items():
            binding = captured.saved.get(sid)
            if binding is None or sid not in placements.releases:
                raise ValueError("planner selected a storage interval unsupported by FX lowering")
            reload, release = placements.reloads[sid], placements.releases[sid]
            birth = next(index for index, op in enumerate(captured.trace.ops)
                         if any(access.storage_id == sid and access.kind == AccessKind.WRITE for access in op.accesses))
            if not (birth <= copy <= binding.last_forward <= release < captured.backward_start - 1
                    and captured.backward_start <= reload <= binding.first_backward):
                raise ValueError("planner emitted a transfer outside its graph lifetime boundaries")
            result[sid] = copy, reload, release
        return result

    @staticmethod
    def _insert_memory_guards(
        captured: GraphPlanningInput, forward: fx.GraphModule, backward: fx.GraphModule,
        resident: list[int], budget: int,
    ) -> None:
        """Reserve growing working sets against sources still held by D2H.

        Prefix peaks bound all work between guards. A logical source retirement
        separately reserves the rest of its forward graph. Use a dedicated
        token because mutating a model input would change autograd view versions.
        """
        for module, start, end in (
            (forward, 0, captured.backward_start),
            (backward, captured.backward_start, len(captured.nodes)),
        ):
            anchor = next((node for node in module.graph.nodes
                           if node.op in ("placeholder", "get_attr")
                           and isinstance(node.meta.get("val"), torch.Tensor)
                           and node.meta["val"].device.type != "cpu"), None)
            if anchor is None:
                continue
            first = next(node for node in module.graph.nodes if node.op not in ("placeholder", "get_attr"))
            with module.graph.inserting_before(first):
                token = module.graph.call_function(
                    torch.ops.aten.empty.memory_format, ([0],),
                    {"device": anchor.meta["val"].device, "dtype": torch.uint8},
                )
                token.meta["val"] = anchor.meta["val"].new_empty((0,), dtype=torch.uint8)
            guarded = -1
            for index in range(start, end):
                node = captured.nodes[index]
                if node.op in ("placeholder", "get_attr") or resident[index] <= guarded:
                    continue
                with module.graph.inserting_before(node):
                    module.graph.call_function(GRAPH_MEMORY_GUARD, (token, resident[index], budget))
                guarded = resident[index]

    def _lower_schedule(
        self, captured: GraphPlanningInput, schedule: ResidencySchedule,
        forward: fx.GraphModule, backward: fx.GraphModule, resident: list[int],
    ) -> dict[int, tuple[int, int, int]]:
        """Lower shared actions, accounting for pending D2H at memory pressure."""
        placements = self._placements(captured, schedule)
        budget = max(resident, default=0)
        budget = max(captured.trace.memory_limit_bytes or 0, budget)
        if self.async_transfers:
            self._insert_memory_guards(captured, forward, backward, resident, budget)
        output_node = next(node for node in forward.graph.nodes if node.op == "output")
        state = _LoweringState(
            captured, schedule, forward, backward, resident, placements,
            list(output_node.args[0]), {}, {}, budget,
        )
        # Emit by operation rather than storage so queued copies preserve the
        # common planner's ordering when several transfers share a boundary.
        for index, anchor in enumerate(captured.nodes):
            graph = self._graph_for_index(state, index)
            self._lower_pre_actions(state, index, anchor, graph)
            self._insert_prefetch_waits(state, index, anchor, graph)
            self._lower_post_actions(state, index, anchor, graph)
        output_node.args = (tuple(state.outputs),)
        return placements

    @staticmethod
    def _graph_for_index(state, index):
        """Choose the FX graph containing the shared operation index."""
        return state.forward.graph if index < state.captured.backward_start else state.backward.graph

    def _lower_pre_actions(self, state, index, anchor, graph):
        """Insert host releases and device reloads before one graph node."""
        for action in state.schedule.pre_actions(index):
            sid = action.storage_id
            if sid not in state.placements:
                continue
            binding = state.captured.saved[sid]
            value = binding.value.meta["val"]
            if action.kind == ResidencyActionType.RELEASE_HOST:
                if self.async_transfers and value.device.type != "cpu":
                    with graph.inserting_before(anchor):
                        graph.call_function(GRAPH_RELEASE_HOST, (binding.placeholder, state.restored[sid]))
            elif action.kind == ResidencyActionType.COPY_H2D:
                self._insert_reload(state, sid, binding, value, anchor, graph)

    def _insert_reload(self, state, sid, binding, value, anchor, graph):
        """Insert a reload and redirect backward placeholder users."""
        with graph.inserting_before(anchor):
            if self.async_transfers and value.device.type != "cpu":
                reload = graph.call_function(GRAPH_PREFETCH, (binding.placeholder,), {"device": value.device})
            else:
                # ATen names its non-aliasing copy operator _to_copy; preserve that FX target.
                reload = graph.call_function(
                    torch.ops.aten._to_copy.default,  # pylint: disable=protected-access
                    (binding.placeholder,),
                    {"device": value.device, "non_blocking": value.device.type != "cpu"},
                )
            reload.meta = dict(binding.value.meta)
        for user in list(binding.placeholder.users):
            if user is not reload:
                user.replace_input_with(binding.placeholder, reload)
        state.restored[sid] = reload

    def _insert_prefetch_waits(self, state, index, anchor, graph):
        """Wait at the first backward consumer of each prefetched tensor."""
        if not self.async_transfers:
            return
        for sid, reload in state.restored.items():
            binding = state.captured.saved[sid]
            if index == binding.first_backward and binding.value.meta["val"].device.type != "cpu":
                with graph.inserting_before(anchor):
                    graph.call_function(GRAPH_WAIT, (reload,))

    def _lower_post_actions(self, state, index, anchor, graph):
        """Insert offloads and retire device sources after one graph node."""
        cursor = anchor
        for action in state.schedule.post_actions(index):
            sid = action.storage_id
            if sid not in state.placements:
                continue
            binding = state.captured.saved[sid]
            value = binding.value.meta["val"]
            if action.kind == ResidencyActionType.COPY_D2H:
                cursor = self._insert_offload(state, sid, binding, value, cursor, graph)
            elif (self.async_transfers and value.device.type != "cpu"
                  and action.kind in (ResidencyActionType.RELEASE_DEVICE,
                                     ResidencyActionType.TRY_RELEASE_DEVICE)
                  and index < state.captured.backward_start):
                cursor = self._insert_retire(state, sid, action, index, cursor, graph)

    def _insert_offload(self, state, sid, binding, value, cursor, graph):
        """Insert D2H transfer and replace the saved forward output."""
        options = {"device": torch.device("cpu")}
        if value.device.type != "cpu":
            options.update(pin_memory=True, non_blocking=True)
        with graph.inserting_after(cursor):
            if self.async_transfers and value.device.type != "cpu":
                host = graph.call_function(GRAPH_OFFLOAD, (binding.value,), {})
            else:
                # ATen names its non-aliasing copy operator _to_copy; preserve that FX target.
                # pylint: disable-next=protected-access
                host = graph.call_function(torch.ops.aten._to_copy.default, (binding.value,), options)
        host.meta = dict(binding.value.meta)
        host.meta["val"] = binding.value.meta["val"].to(device="cpu", copy=True)
        binding.placeholder.meta = dict(binding.placeholder.meta)
        binding.placeholder.meta["val"] = host.meta["val"]
        state.hosts[sid] = host
        state.outputs = [host if entry is binding.value else entry for entry in state.outputs]
        return host

    @staticmethod
    def _insert_retire(state, sid, action, index, cursor, graph):
        """Queue source retirement while respecting the modeled memory peak."""
        with graph.inserting_after(cursor):
            return graph.call_function(
                GRAPH_RETIRE, (state.hosts[sid],),
                {"blocking": action.kind == ResidencyActionType.RELEASE_DEVICE,
                 "resident_bytes": max(state.resident[index + 1:state.captured.backward_start], default=0),
                 "budget_bytes": state.budget},
            )
