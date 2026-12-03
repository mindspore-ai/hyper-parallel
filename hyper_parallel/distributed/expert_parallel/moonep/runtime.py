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
"""Context-callable expert execution service shared by a compatible model group."""
from __future__ import annotations

from functools import partial
import hashlib
from numbers import Integral
from typing import Any, Callable

import torch
import torch.distributed as dist

from .routing.plan import record_collective_plan_statistics
from .expert_parameters import CollectiveExpertParameterResources
from .moonep_collective import MoonEPCollectiveExecution
from .checkpoint_replay import bind_execution
from .lifecycle import ExecutionKey, ExpertExecutionPolicy, MoonEPExecutionLifecycle
from .routing.device_routing_tables import HostControl, gather_route_counts

class CollectiveExpertBinding:
    """接收原始router结果，在实际experts模块边界内执行脚本MoonEP。"""

    def __init__(
        self,
        owner: torch.nn.Module,
        read_weights: Callable,
        *,
        ep_group: Any,
        ep_size: int,
        num_experts: int,
        top_k: int,
        replica_capacity: int | None = None,
        activation: str = "clipped",
        swiglu_limit: float = 0.0,
        prefetch_depth: int = 1,
        token_dedup: bool = False,
        chunk_rows: int | None = None,
        max_route_tokens_per_rank: int | None = None,
        gradient_accumulation_fusion: bool | None = None,
    ) -> None:
        """绑定布局读取器；例如 EP=4 时按规划同步分发并回传 token。"""
        if ep_size < 1 or num_experts < 1 or num_experts % ep_size or not 0 < top_k <= num_experts:
            raise ValueError("非法EP、专家数或top-k")
        self.gradient_accumulation_fusion = gradient_accumulation_fusion
        self.owner, self.read_weights = owner, read_weights
        self.group, self.ranks, self.experts, self.top_k = ep_group, ep_size, num_experts, top_k
        self.rank = dist.get_rank(ep_group) if ep_size > 1 else 0
        self.home_count = num_experts // ep_size
        self.replica_capacity = self.home_count if replica_capacity is None else replica_capacity
        if (
            isinstance(self.replica_capacity, bool)
            or not isinstance(self.replica_capacity, Integral)
            or self.replica_capacity < 0
        ):
            raise ValueError("副本容量必须是非负整数")
        self.activation, self.limit = activation, swiglu_limit
        if isinstance(prefetch_depth, bool) or not isinstance(prefetch_depth, Integral) or prefetch_depth < 0:
            raise ValueError("standalone prefetch_depth must be a nonnegative integer")
        self.prefetch_depth = prefetch_depth
        if not isinstance(token_dedup, bool):
            raise ValueError("token_dedup must be a boolean")
        self.token_dedup = token_dedup
        self.max_route_tokens_per_rank = max_route_tokens_per_rank
        self.runtime = None
        self.layer = -1
        self.weight_group, self.gradient_group = ep_group, ep_group
        self.gradient_owner = None
        self.chunk_rows = chunk_rows


class MoonEPExecutionService(MoonEPExecutionLifecycle):
    """Own one retained trace and lease registry; Context borrows this object."""

    def __init__(
        self,
        executors: list,
        *,
        standalone_prefetch: bool = False,
    ) -> None:
        """Bind common owners and construct optional physical resources lazily."""
        super().__init__(executors)
        self.policy = ExpertExecutionPolicy(standalone_prefetch)
        self._routing_admitted = False
        self._route_buffers = {}
        self._configure_groups()
        self.resources = CollectiveExpertParameterResources(executors, self.statistics)
        self.stages = ()

    def _select_collective(self, executor):
        """Load only the configured execution path."""
        if executor.token_dedup:
            from .dedup.dedup_collective import DedupCollectiveExecution

            implementation = DedupCollectiveExecution
        elif executor.chunk_rows is not None:
            from .chunk.chunk_execution import ChunkCollectiveExecution

            implementation = ChunkCollectiveExecution
        else:
            implementation = MoonEPCollectiveExecution
        return implementation(executor, self.resources, self.statistics)

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Create one original invocation in the retained trace."""
        if self.policy.closed or self.policy.poisoned:
            raise RuntimeError("MoonEP is closed or has failed")
        key = super().create_execution_key(executor)
        self.policy.record_new_execution(key)
        return key

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Publish a lease only after the backend has prepared the home and replica views."""
        if key.version != self.version:
            raise RuntimeError("An old execution cannot read weights after an optimizer update")
        if key in self.weight_leases:
            self.statistics["weight_lease_hits"] += 1
            return self.weight_leases[key]
        binding, plan = self.executions[key]
        lease = self.resources.prepare_expert_weights(binding, plan, key, ready_events=ready_events)
        self.weight_leases[key] = lease
        self.statistics["materializations"] += 1
        self.statistics["max_live_weight_leases"] = max(
            self.statistics["max_live_weight_leases"], len(self.weight_leases)
        )
        return lease

    def acquire_expert_weight_views(self, key: ExecutionKey) -> Any:
        """Borrow fresh views of the currently restored home parameters."""
        lease = self.require_weight_lease(key)
        binding, plan = self.executions[key]
        return self.resources.acquire_expert_weight_views(binding, plan, lease)

    def release_expert_weight_lease(self, key: ExecutionKey) -> None:
        """Release the physical lease before retiring its shared invocation."""
        lease = self.weight_leases[key]
        self.resources.release_expert_weight_lease(lease)
        del self.weight_leases[key]

    def complete_expert_execution(self, key: ExecutionKey) -> None:
        """Retire per-call resources while keeping the parameter version intact."""
        executor, plan = super().complete_expert_execution(key)
        self.policy.retire_completed_execution(self, key, executor, plan)
        self.stages[key.layer].retire_plan(plan)

    def finish_step(self) -> None:
        """Require complete gradient delivery before advancing the parameter version."""
        if self.policy.closed:
            raise RuntimeError("MoonEP service is closed")
        self.policy.validate_parameter_version_end(self)
        self.resources.weight_workspace.clear()
        self.fsdp_prefetch_candidates.clear()
        self.version += 1

    def external_memory_bytes(self) -> int:
        """Report memory allocated outside the Torch allocator."""
        return 0

    def close(self) -> None:
        """Validate ownership and drain the selected physical backend."""
        if self.policy.closed:
            return
        self.policy.validate_parameter_version_end(self)
        self._route_buffers.clear()
        self.fsdp_prefetch_candidates.clear()
        self.policy.closed = True

    def admit_backward(self, key: ExecutionKey, grad: torch.Tensor | None = None) -> torch.Tensor | None:
        """Admit the true backward before FSDP prefetch or checkpoint replay can issue W."""
        if self.policy.closed or self.policy.poisoned or not self.trace or self.trace[-1] != key:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward requires the last live forward execution")
        if key.version != self.version or key not in self.executions:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward received a retired execution")
        return grad

    def prepare_backward_weight_access(self, executor: Any, key: ExecutionKey) -> None:
        """Restore standalone weights at their original replay and prefetch boundary."""
        if executor.layer not in self.fsdp_layers:
            self.prepare_expert_weights(key)
            self.policy.prefetch_previous(self, key)

    def prepare_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        *,
        expert_weights: Any = None,
    ) -> None:
        """Build the original route once; checkpoint replay reuses its retained plan."""
        if not self._routing_admitted:
            self._admit_routing_configuration(executor, hidden.device)
        self._collective_forward_execution(executor, key, hidden, ids, scores, expert_weights=expert_weights)

    def _admit_routing_configuration(self, executor, device):
        """Agree on the mode and fixed frame sizes before variable route or native payloads."""
        error = None
        layers = ()
        backend_identity = ()
        try:
            layers = tuple(
                (item.token_dedup, item.max_route_tokens_per_rank, item.top_k, item.experts, item.replica_capacity,
                 getattr(item, "chunk_rows", None))
                for item in self.executors
            )
            for enabled, cap, top_k, experts, _, chunked in layers:
                if type(enabled) is not bool or (enabled and (chunked is not None or not 0 < experts < 2**31)):
                    raise ValueError("Complete MoonEP dedup requires a managed, unchunked expert layout")
                if enabled:
                    from .dedup.dedup_plan import RouteFrameBuffers, route_capacity

                    route_capacity(cap, top_k, executor.ranks)
            for enabled, cap, top_k, experts, _, _ in layers:
                if enabled and (cap, top_k, experts) not in self._route_buffers:
                    self._route_buffers[cap, top_k, experts] = RouteFrameBuffers.allocate(
                        cap, top_k, executor.ranks, device, experts
                    )
            self.stages = tuple(self._select_collective(item) for item in self.executors)
        except Exception as exc:
            error = exc
        digest = hashlib.sha256(repr((4, layers, backend_identity)).encode()).digest()
        record = torch.tensor((0, len(layers), *digest, int(error is not None)),
                              dtype=torch.int32, device="cpu")
        if device.type != "cpu":
            record = record.pin_memory().to(device, non_blocking=True)
        gathered, work = gather_route_counts(record, executor.ranks, executor.group, async_op=True)
        if work is not None:
            work.wait()
        with torch.profiler.record_function("moonep::routing_startup"):
            records = HostControl(gathered).tolist() if executor.ranks > 1 else None
        if error is not None or (records and any(row[-1] or row[:-1] != records[0][:-1] for row in records)):
            self.policy.poisoned = True
            self._route_buffers.clear()
            raise RuntimeError("MoonEP EP ranks disagreed on the backend, dedup layout, capacity or ABI"
                               + (f": {error}" if error is not None else "")) from error
        self._routing_admitted = True

    def execute_experts(
        self,
        execution_layer_index: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_shape: tuple | None = None,
    ) -> torch.Tensor:
        """Execute original tokens through the selected collective path."""
        executor = self.executors[execution_layer_index]
        key = self.resolve_forward_execution_key(executor, hidden_states, topk_ids, topk_weights, expert_weights)
        output = self._execute_expert_graph(executor, key, hidden_states, topk_ids, topk_weights, expert_weights)
        if output_shape is not None:
            output = output.reshape(output_shape)
        return output

    def _configure_groups(self) -> None:
        """Reuse EP payload groups and register the common FSDP gradient owner."""
        for executor in self.executors:
            executor.weight_group = executor.gradient_group = executor.group
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                groups = {
                    param.mesh_info.shard_process_group for param in scheduler.hsdp_state.hsdp_params
                    if param.shard_world_size > 1
                }
                if len(groups) > 1:
                    raise ValueError("All expert weights in a unit must share the EFS group")
                executor.gradient_owner = executor.owner._prepare_fsdp_runtime(self, executor)

    @staticmethod
    def wait_gradient_return(packet: Any) -> Any:
        """Wait gradient return."""
        return CollectiveExpertParameterResources.wait_gradient_return(packet)

    def _execute_expert_graph(
        self: Any,
        executor: Any,
        key: Any,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        expert_weights: Any,
    ) -> torch.Tensor:
        """Preserve graph-external weighting and inference retirement for each ABI."""
        weights = expert_weights if expert_weights is not None else executor.read_weights()
        return self.stages[key.layer].run_forward(self, key, hidden, scores, weights)

    def finish_raw(self, key, raw):
        """Retire inference calls before path-specific output combination."""
        requires_backward = torch.is_grad_enabled() and raw.requires_grad
        if not requires_backward:
            self.complete_expert_execution(key)

    def register_fsdp_layer(self, layer: int) -> None:
        """Record a validated independent expert FSDP unit."""
        self.fsdp_layers.add(layer)

    def notify_fsdp_prefetch(self, binding: Any, owner: Any, state: Any, direction: str) -> None:
        """Admit a candidate only for a schedule with a shared compute-stream order."""
        if (direction != "backward" or not self.fsdp_backward_prefetch_enabled
                or self.policy.closed or self.policy.poisoned or state.scheduler_ctx.defer_grad_finalize):
            return
        key = self.policy.select_prefetch_execution(self, binding)
        if key is not None:
            self.record_fsdp_prefetch(key, owner, state.device)

    def prepare_fsdp_home(self, binding: Any, *, backward: bool) -> None:
        """Use the current invocation's routing inputs or retained backward plan."""
        pending = self.forward_inputs.get(binding.layer)
        if pending is not None:
            key, values = pending
            if key in self.weight_leases:
                return
            self.prepare_forward_execution(binding, key, *values)
        elif backward and self.trace and self.trace[-1].layer == binding.layer:
            key = self.trace[-1]
        else:
            return
        if self.prepare_restored_weights(key):
            self.statistics["fsdp_ep_demand_preparations" if pending is not None
                            else "fsdp_ep_backward_preparations"] += 1

    def capture_fsdp_forward_inputs(self, binding: Any, values: tuple) -> None:
        """Own invocation creation and the original pending/live-call guards."""
        if len(values) != 3 or binding.layer in self.forward_inputs:
            raise RuntimeError("MoonEP requires one pending (hidden, ids, scores) invocation per expert module")
        key = bind_execution(binding, lambda: self.create_execution_key(binding))
        if torch.is_grad_enabled() and any(
            retained.layer == key.layer and retained != key for retained in self.executions
        ):
            raise RuntimeError("FSDP MoonEP requires backward before reusing the same expert module")
        self.forward_inputs[binding.layer] = key, values

    def prepare_home_layout(self, binding: Any, key: ExecutionKey, *, ready_events: tuple = ()) -> None:
        """Keep planner's pre-publication notification a no-op, as in the original path."""
        if key in self.executions:
            self.resources.prepare_home_layout(binding, key, ready_events=ready_events)

    def _collective_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        *,
        expert_weights: Any = None,
    ) -> None:
        """Build the original route from the restoration hook; replay reuses it.

        Args:
            key: Invocation captured before FSDP's parameter restoration.
            hidden: Source token activations, used only for metadata dimensions.
            ids: Original Top-K expert IDs.
            scores: Original differentiable routing weights, retaining their dtype.
            expert_weights: Unused; replica materialization reads restored owner parameters.
        """
        del expert_weights
        if key in self.executions:
            return
        with torch.profiler.record_function("moonep::plan"):
            try:
                admit_dedup = (
                    partial(self._admit_full_dedup, executor, key, hidden, ids, scores)
                    if executor.token_dedup else None
                )
                plan = self.stages[key.layer].build_token_plan(
                    key, hidden, ids, scores, graphs=self.resources.planning_graphs,
                    prepare_home_layout=partial(self.prepare_home_layout, executor, key), admit_dedup=admit_dedup,
                )
                self.statistics["plans"] += 1
                record_collective_plan_statistics(self.statistics, plan)
                self.executions[key] = executor, plan
            except BaseException:
                self.resources.cancel_home_layout(key)
                if executor.token_dedup:
                    self.policy.poisoned = True
                raise

    def _admit_full_dedup(self, executor, key, hidden, ids, scores, *, invalid=False, prefetch_home_layout=None):
        from .dedup.dedup_plan import admit_full_dedup

        invalid = (
            invalid or self.policy.poisoned or self.policy.closed
            or key.version != self.version or key.invocation != self.sequence or key.layer != executor.layer
            or not self.trace or self.trace[-1] != key
        )
        buffers = self._route_buffers[executor.max_route_tokens_per_rank, executor.top_k, executor.experts]
        route = admit_full_dedup(
            executor, key, hidden, ids, scores, invalid=invalid, buffers=buffers,
            prefetch_home_layout=prefetch_home_layout,
        )
        self.statistics["dedup_route_frames"] += 1
        self.statistics["dedup_choice_rows"] += sum(route.source.selection_counts)
        self.statistics["dedup_group_rows"] += sum(route.source.group_counts)
        return route

    def begin_checkpoint_replay(self, backward_key: ExecutionKey, *, error: Any = None) -> None:
        """Allow replay before the output gradient hook without consuming the true B key."""
        if error is None and (
            backward_key.version != self.version
            or backward_key not in self.executions
            or backward_key not in self.trace
        ):
            error = RuntimeError("MoonEP replay requires a live original invocation")
        if error is not None:
            raise error
        if self.trace[-1] == backward_key:
            self.admit_backward(backward_key)
    def release_replay_lease(self, key: ExecutionKey) -> None:
        """Return only a live intermediate R lease, retaining its original plan/trace."""
        if key not in self.executions or key not in self.trace:
            raise RuntimeError("MoonEP replay release requires a live original invocation")
        self.require_weight_lease(key)
        self.release_expert_weight_lease(key)
        if key.layer in self.fsdp_layers:
            self.fsdp_prefetch_candidates.pop(key, None)
            self.replay_released.add(key)
