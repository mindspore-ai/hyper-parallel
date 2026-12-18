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

import hashlib
from numbers import Integral
from typing import Any, Callable

import torch
import torch.distributed as dist

from .expert_parameters import CollectiveExpertParameterResources
from .gradient_exchange import ExpertGradientExchange
from .moonep_collective import MoonEPCollectiveExecution
from .checkpoint_replay import bind_execution, is_recording
from .lifecycle import ExecutionKey, ExpertExecutionPolicy, MoonEPExecutionLifecycle
from .routing.device_routing_tables import HostControl, gather_route_counts, route_histogram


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
        gradient_accumulation_fusion: bool | None = None,
        initial_token_capacity: int | None = None,
        initial_receive_capacity: int | None = None,
        device_route_token_bound: int | None = None,
        placement_policy: str = "balanced",
        early_prepare: bool = False,
        compact_ids: bool = False,
        precision: str = "bf16",
    ) -> None:
        """绑定布局读取器；例如 EP=4 时按规划同步分发并回传 token。"""
        if ep_size < 1 or num_experts < 1 or num_experts % ep_size or not 0 < top_k <= num_experts:
            raise ValueError("非法EP、专家数或top-k")
        self.gradient_accumulation_fusion = gradient_accumulation_fusion
        self.initial_token_capacity = initial_token_capacity
        self.initial_receive_capacity = initial_receive_capacity
        if device_route_token_bound is not None and (
            precision != "mxfp8" or type(device_route_token_bound) is not int or device_route_token_bound <= 0
        ):
            raise ValueError("device_route_token_bound requires a positive integer and indexed MXFP8 Push")
        if placement_policy not in ("balanced", "traffic", "selective"):
            raise ValueError("Unsupported MoonEP placement_policy")
        if type(early_prepare) is not bool or type(compact_ids) is not bool:
            raise TypeError("early_prepare and compact_ids must be boolean")
        if (early_prepare or placement_policy == "selective") and device_route_token_bound is None:
            raise ValueError("Early preparation and selective placement require device_route_token_bound")
        if (compact_ids or placement_policy != "balanced") and (
                precision != "mxfp8" or (ep_size, num_experts, replica_capacity) != (8, 16, 2)):
            raise ValueError("Compact IDs and traffic policies require indexed MXFP8 EP8 with 16 experts and B=2")
        self.placement_policy = placement_policy
        self.early_prepare = early_prepare
        self.compact_ids = compact_ids
        self.device_route_token_bound = device_route_token_bound
        self.precision = precision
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
        self.runtime = None
        self.layer = -1
        self.weight_group = ep_group
        self.gradient_owner = None


class MoonEPExecutionService(MoonEPExecutionLifecycle):
    """Own one retained trace and lease registry; Context borrows this object."""

    def __init__(
        self,
        executors: list,
        *,
        standalone_prefetch: bool = False,
        use_megamoe: bool = False,
    ) -> None:
        """Bind common owners and construct optional physical resources lazily."""
        super().__init__(executors)
        self.gradient_merge_stream = None
        self._gradient_exchanges: dict[tuple, ExpertGradientExchange | None] = {}
        self.policy = ExpertExecutionPolicy(standalone_prefetch)
        self._routing_admitted = False
        self.use_megamoe = use_megamoe
        self.megamoe = None
        self.checkpointed: set[ExecutionKey] = set()
        self._configure_groups()
        self.resources = CollectiveExpertParameterResources(executors)
        self.stages = ()

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Create one original invocation."""
        if self.policy.closed or self.policy.poisoned:
            raise RuntimeError("MoonEP is closed or has failed")
        key = super().create_execution_key(executor)
        self.policy.record_new_execution(key)
        if self.use_megamoe and is_recording():
            self.checkpointed.add(key)
        return key

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Publish a lease only after the backend has prepared the home and replica views."""
        if key.version != self.version:
            raise RuntimeError("An old execution cannot read weights after an optimizer update")
        if key in self.weight_leases:
            return self.weight_leases[key]
        binding, plan = self.executions[key]
        lease = self.resources.prepare_expert_weights(binding, plan, key, ready_events=ready_events)
        self.weight_leases[key] = lease
        return lease

    def acquire_expert_weight_views(self, key: ExecutionKey, *, backward: bool = False) -> Any:
        """Borrow fresh views of the currently restored home parameters."""
        lease = self.require_weight_lease(key)
        binding, plan = self.executions[key]
        if binding.precision == "mxfp8":
            return self.resources.acquire_mxfp8_weights(binding, plan, lease, self.use_megamoe, backward)
        return self.resources.acquire_expert_weight_views(lease)

    def release_expert_weight_lease(self, key: ExecutionKey) -> None:
        """Release the physical lease before retiring its shared invocation."""
        lease = self.weight_leases[key]
        self.resources.release_expert_weight_lease(lease)
        del self.weight_leases[key]

    def complete_expert_execution(self, key: ExecutionKey) -> None:
        """Retire per-call resources while keeping the parameter version intact."""
        self.checkpointed.discard(key)
        super().complete_expert_execution(key)
        self.policy.retire_completed_execution(key)

    @torch.no_grad()
    def prefetch_mxfp8_after_return(self):
        """Use the next restored home lease after submitting the current replica return."""
        if not self.trace or not self.use_megamoe or self.policy.closed or self.policy.poisoned:
            return
        target = self.trace[-1]
        lease = self.weight_leases.get(target)
        if lease is None or lease.consumed or target.version != self.version:
            return
        binding, plan = self.executions[target]
        if binding.precision == "mxfp8":
            if target in self.checkpointed:
                self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=False)
            self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=True)

    def finish_step(self) -> None:
        """Require complete gradient delivery before advancing the parameter version."""
        if self.policy.closed:
            raise RuntimeError("MoonEP service is closed")
        self.policy.validate_parameter_version_end(self)
        self.resources.weight_workspace.clear()
        self.fsdp_prefetch_candidates.clear()
        self.version += 1

    def close(self) -> None:
        """Validate ownership and drain the selected physical backend."""
        if self.policy.closed:
            return
        self.policy.validate_parameter_version_end(self)
        if self.megamoe is not None:
            self.megamoe.close()
        self.fsdp_prefetch_candidates.clear()
        self._gradient_exchanges.clear()
        self.policy.closed = True

    def admit_backward(self, key: ExecutionKey) -> None:
        """Admit the true backward before FSDP prefetch or checkpoint replay can issue W."""
        if self.policy.closed or self.policy.poisoned or not self.trace or self.trace[-1] != key:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward requires the last live forward execution")
        if key.version != self.version or key not in self.executions:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward received a retired execution")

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
    ) -> None:
        """Build the original route once; checkpoint replay reuses its retained plan."""
        if not self._routing_admitted:
            self._admit_routing_configuration(executor, hidden.device)
        self._collective_forward_execution(executor, key, hidden, ids, scores)

    def _admit_routing_configuration(self, executor, device):
        """Agree on the execution mode and geometry before routing tokens."""
        error = None
        layers = ()
        megamoe = None
        try:
            layers = tuple((item.top_k, item.experts, item.replica_capacity, getattr(item, "precision", "bf16"),
                            getattr(item, "placement_policy", "balanced"), getattr(item, "device_route_token_bound", None),
                            getattr(item, "compact_ids", False), getattr(item, "early_prepare", False))
                           for item in self.executors)
            if self.use_megamoe:
                # HyperMulticore is optional for collective-only installations.
                from .megamoe_execution import MegaMoeExecution

                for item in self.executors:
                    if (getattr(item, "placement_policy", "balanced") != "balanced"
                            or getattr(item, "compact_ids", False)) and getattr(
                                item.owner, "expert_gradient_forward_routing", None) is not None:
                        raise ValueError("EP8 host optimizations require the single EP gradient plane")
                megamoe = MegaMoeExecution(executor)
            else:
                self.stages = tuple(MoonEPCollectiveExecution(item, self.resources) for item in self.executors)
        except Exception as exc:
            error = exc
        digest = hashlib.sha256(repr((6, layers, self.use_megamoe)).encode()).digest()
        record = torch.tensor((len(layers), *digest, int(error is not None)),
                              dtype=torch.int32, device="cpu")
        if device.type != "cpu":
            record = record.pin_memory().to(device, non_blocking=True)
        gathered, work = gather_route_counts(record, executor.ranks, executor.group, async_op=True)
        if work is not None:
            work.wait()
        records = HostControl(gathered).tolist() if executor.ranks > 1 else None
        if error is not None or (records and any(row[-1] or row[:-1] != records[0][:-1] for row in records)):
            self.policy.poisoned = True
            raise RuntimeError("MoonEP EP ranks disagreed on the backend, routing geometry or ABI"
                               + (f": {error}" if error is not None else "")) from error
        self.megamoe = megamoe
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
        """Execute the selected path on original tokens and router outputs."""
        executor = self.executors[execution_layer_index]
        key = self.resolve_forward_execution_key(executor, hidden_states, topk_ids, topk_weights)
        output = self._execute_expert_graph(executor, key, hidden_states, topk_weights, expert_weights)
        if output_shape is not None:
            output = output.reshape(output_shape)
        return output

    def _configure_groups(self) -> None:
        """Reuse EP payload groups and register the common FSDP gradient owner."""
        for executor in self.executors:
            executor.weight_group = executor.group
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                groups = {
                    param.mesh_info.shard_process_group for param in scheduler.hsdp_state.hsdp_params
                    if param.shard_world_size > 1
                }
                if len(groups) > 1:
                    raise ValueError("All expert weights in a unit must share the EFS group")
                executor.gradient_owner = executor.owner._prepare_fsdp_runtime(self, executor)

    def _execute_expert_graph(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        expert_weights: Any,
    ) -> torch.Tensor:
        """Preserve graph-external weighting and inference retirement for each ABI."""
        weights = expert_weights if expert_weights is not None else executor.read_weights()
        if self.megamoe is not None:
            return self.megamoe.run_forward(self, key, hidden, scores, weights)
        return self.stages[key.layer].run_forward(self, key, hidden, scores, weights)

    def finish_raw(self, key, raw):
        """Retire inference calls before path-specific output combination."""
        if not (torch.is_grad_enabled() and raw.requires_grad):
            self.complete_expert_execution(key)

    def gradient_exchange_for(
        self, ep_group: dist.ProcessGroup, shard_group: dist.ProcessGroup, device: torch.device,
    ) -> ExpertGradientExchange | None:
        """Share the plane group and exchange stream across layers with the same EP and EFS groups."""
        key = (ep_group, shard_group)
        if key not in self._gradient_exchanges:
            self._gradient_exchanges[key] = ExpertGradientExchange.from_groups(ep_group, shard_group, device)
        return self._gradient_exchanges[key]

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
        submit_col = False
        if pending is not None:
            key, values = pending
            if key in self.weight_leases:
                return
            # Replay already owns a route and follows backward lease scheduling.
            submit_col = self.use_megamoe and binding.precision == "mxfp8" and key not in self.executions
            self.prepare_forward_execution(binding, key, *values)
        elif backward and self.trace and self.trace[-1].layer == binding.layer:
            key = self.trace[-1]
        else:
            return
        self.prepare_restored_weights(key)
        if submit_col:
            _, plan = self.executions[key]
            lease = self.require_weight_lease(key)
            with torch.profiler.record_function("MoonEP.forward_col.route_ready"):
                self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=False)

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

    def _collective_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        """Build the original route from the restoration hook; replay reuses it.

        Args:
            key: Invocation captured before FSDP's parameter restoration.
            hidden: Source token activations, used only for metadata dimensions.
            ids: Original Top-K expert IDs.
            scores: Original differentiable routing weights, retaining their dtype.
        """
        if key in self.executions:
            return
        try:
            if self.megamoe is not None:
                home = executor.read_weights()
                gathered, work, error = self._exchange_route_counts(executor, key, hidden, ids, scores, home)
                if getattr(executor, "early_prepare", False):
                    plan = self.megamoe.build_token_plan(executor, ids, gathered, work, error, hidden=hidden)
                else:
                    plan = self.megamoe.build_token_plan(executor, ids, gathered, work, error)
            else:
                plan = self.stages[key.layer].build_token_plan(
                    hidden, ids, scores, graphs=self.resources.planning_graphs,
                )
            self.executions[key] = executor, plan
        except BaseException:
            if self.megamoe is not None:
                self.policy.poisoned = True
            raise

    def _exchange_route_counts(
        self, executor: Any, key: ExecutionKey, hidden: torch.Tensor, ids: torch.Tensor,
        scores: torch.Tensor, home: tuple,
    ) -> tuple[torch.Tensor, dist.Work | None, Exception | None]:
        """Exchange extent and execution identity together before replica or token payloads."""
        error = None
        flat = ids.reshape(-1)
        try:
            self.megamoe.validate_inputs(hidden, ids, scores, home, executor)
            if ids.numel() > 2**20 or not 1 <= executor.experts <= 2**20:
                raise ValueError("expert counts exceed the exact histogram extent")
            local = route_histogram(flat, executor.experts)
        except Exception as exc:
            error = exc
            local = torch.zeros(executor.experts, dtype=torch.int64, device=ids.device)
        expected = (key.invocation - 1) % len(self.executors)
        invalid = (
            error is not None or self.policy.poisoned or self.policy.closed
            or key.version != self.version or key.invocation != self.sequence or key.layer != executor.layer
            or not self.trace or self.trace[-1] != key
        )
        mask = sum(int(value.requires_grad) << i for i, value in enumerate((hidden, scores, *home)))
        identity = (key.layer, key.invocation, key.version, len(self.executors), expected, int(torch.is_grad_enabled()), mask)
        duplicate = None
        if error is None and ids.shape[1] > 1:
            sorted_choices = ids.float().sort(dim=1).values
            duplicate = (sorted_choices[:, 1:] == sorted_choices[:, :-1]).any()
        header = torch.tensor((*identity, int(invalid)), dtype=torch.int64)
        payload = torch.cat((local, header.pin_memory(device=ids.device).to(ids.device, non_blocking=True)))
        payload[-1].bitwise_or_((local.sum() != ids.numel()).long())
        if duplicate is not None:
            payload[-1].bitwise_or_(duplicate.long())
        routing = getattr(executor.owner, "expert_gradient_forward_routing", None)
        group = executor.group if routing is None else routing.group
        size = executor.ranks if routing is None else len(routing.peers)
        gathered, work = gather_route_counts(payload, size, group, async_op=True)
        return gathered, work, error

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
