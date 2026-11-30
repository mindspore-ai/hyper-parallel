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

from typing import Any
from dataclasses import replace

import torch
import torch.distributed as dist

from .backends.collective.chunked_stage_operations import ChunkedCollectiveStages
from .backends.collective.expert_execution_plan import prepare_collective_execution_plan
from .backends.collective.expert_parameter_resources import CollectiveExpertParameterResources
from .backends.collective.stage_operations import DedupCollectiveStages, DenseCollectiveStages
from .backends.megakernel.expert_execution_plan import prepare_megakernel_execution_plan
from .backends.megakernel.peer_token_grouping import compile_group_plan
from .routing.token_deduplication import (
    complete_token_deduplication_metadata,
    failed_local_dedup,
    prepare_forward_dedup,
    prepare_source_token_deduplication,
)
from .backends.megakernel.megakernel_execution_resources import MegakernelExecutionResources
from .backends.megakernel.stage_operations import MegakernelStageOperations
from .expert_autograd_functions import (
    ChunkExpertFunction,
    DedupExpertFunction,
    DenseExpertFunction,
    MegakernelExpertFunction,
)
from .backends.collective.expert_parameter_resources import combine_selection_outputs
from .backends.megakernel.expert_execution_plan import validate_megakernel_expert_inputs
from .device_token_dispatch import DeviceDispatchPlan
from .routing.token_deduplication import ForwardTokenDedup
from .checkpoint_replay import bind_execution, is_replaying
from .execution_lifecycle import ExecutionKey, MoonEPExecutionLifecycle
from .execution_policy import CollectiveExecutionPolicy, MegakernelExecutionPolicy


class MoonEPExecutionService(MoonEPExecutionLifecycle):
    """Own one retained trace and lease registry; Context borrows this object."""

    def __init__(
        self, executors: list, *, execution_backend: str = "collective_managed", standalone_prefetch: bool = False
    ) -> None:
        """init  ."""
        if execution_backend not in ("collective_managed", "megakernel_managed"):
            raise ValueError("Source adapters support collective_managed or megakernel_managed")
        super().__init__(executors)
        self.execution_backend = execution_backend
        if execution_backend == "collective_managed":
            self.policy = CollectiveExecutionPolicy(standalone_prefetch)
            self.resources = CollectiveExpertParameterResources(executors, self.statistics)
            self._configure_groups()
        else:
            self.policy = MegakernelExecutionPolicy()
            self.resources = MegakernelExecutionResources(executors, self.statistics)
            for executor in executors:
                executor.gradient_owner = (
                    executor.owner._prepare_fsdp_runtime(self, executor)
                    if getattr(executor.owner, "hsdp_scheduler", None) is not None
                    else None
                )

        if self.controlled_backward:
            self.stages = tuple(
                MegakernelStageOperations(executor, self.resources, self.statistics) for executor in executors
            )
        else:
            self.stages = tuple(
                (
                    DenseCollectiveStages(executor, self.resources, self.statistics),
                    DedupCollectiveStages(executor, self.resources, self.statistics),
                    ChunkedCollectiveStages(executor, self.resources, self.statistics),
                )
                for executor in executors
            )

    @property
    def controlled_backward(self) -> bool:
        """Whether this service requires the native controlled-backward entry."""
        return self.policy.controlled_backward

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Retain one original invocation using the selected backend schedule constraints."""
        self.policy.prepare_new_execution(self, executor)
        key = super().create_execution_key(executor)
        self.policy.record_new_execution(self, key)
        return key

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Own admission and publish a lease only after successful physical preparation."""
        if self.controlled_backward:
            self._restore_megakernel_weights_at_demand(key)
            if key in self.weight_leases:
                return self.weight_leases[key]
            if len(self.weight_leases) >= self.resources.weight_slots:
                raise RuntimeError("demanded weight leases exceed the registered prefetch window")
        else:
            if key.version != self.version:
                raise RuntimeError("旧执行键不能读取更新后的权重")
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
        """Resolve the retained identity before borrowing backend-specific views."""
        lease = self.require_weight_lease(key)
        binding, plan = self.executions[key]
        return self.resources.acquire_expert_weight_views(binding, plan, lease)

    def release_expert_weight_lease(self, key: ExecutionKey) -> None:
        """Preserve each backend's missing-lease and failure publication ordering."""
        if self.controlled_backward:
            lease = self.weight_leases.pop(key, None)
            if lease is not None:
                self.resources.release_expert_weight_lease(lease)
        else:
            lease = self.weight_leases[key]
            self.resources.release_expert_weight_lease(lease)
            del self.weight_leases[key]

    def select_prefetch_execution(self, executor: Any) -> ExecutionKey | None:
        """Select a retained invocation under the original ambiguity and lease-window rules."""
        return self.policy.select_prefetch_execution(self, executor)

    def complete_expert_execution(self, key: ExecutionKey) -> None:
        """Retire the retained plan after its original backward completion boundary."""
        self.policy.prepare_execution_completion(self, key)
        executor, plan = super().complete_expert_execution(key)
        self.policy.retire_completed_execution(self, key, executor, plan)

    def finish_step(self) -> None:
        """Require complete gradient delivery before advancing the parameter version."""
        if self.policy.closed:
            raise RuntimeError("MoonEP service is closed")
        self.policy.validate_parameter_version_end(self)
        if self.controlled_backward:
            self.resources._retire_backward_scratch()
        else:
            self.resources.weight_workspace.clear()
        self.version += 1

    def backward(self, loss: torch.Tensor, *, retain_graph: bool = False, create_graph: bool = False) -> None:
        """Run the backend-supported backward entry with its original control admission."""
        self.policy.backward(self, loss, retain_graph=retain_graph, create_graph=create_graph)

    def close(self) -> None:
        """Validate control ownership, then drain physical resources exactly once."""
        if self.policy.closed:
            return
        if self.controlled_backward:
            if self.policy._initialization_failed:
                self.resources.discard_failed_initialization()
                raise RuntimeError(
                    "sparse resource initialization failed; local unsubmitted references were dropped, "
                    "but collective resources require whole-job termination"
                )
            self.finish_step()
        else:
            self.policy.validate_parameter_version_end(self)
        self.resources.close()
        self.policy.closed = True

    def prepare_backward_weight_access(self, executor: Any, key: ExecutionKey) -> None:
        """Restore standalone weights at their original replay and prefetch boundary."""
        if executor.layer not in self.fsdp_layers:
            self.prepare_expert_weights(key)
        if not self.controlled_backward and getattr(executor.owner, "hsdp_scheduler", None) is None:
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
        prepare = self._megakernel_forward_execution if self.controlled_backward else self._collective_forward_execution
        prepare(executor, key, hidden, ids, scores, expert_weights=expert_weights)

    def execute_experts(
        self,
        execution_layer_index: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute original tokens; consume the key captured by the restoration hook."""
        executor = self.executors[execution_layer_index]
        key = self.resolve_forward_execution_key(executor, hidden_states, topk_ids, topk_weights, expert_weights)
        return self._execute_expert_graph(executor, key, hidden_states, topk_ids, topk_weights, expert_weights)

    def _configure_groups(self) -> None:
        """复用 DeviceMesh 的 EP/EFS 域；例如 EP4×EFS2 不再创建相同成员的新组。"""
        for executor in self.executors:
            # Chunk dispatch/return and replica payloads share one ordered group.
            backend = getattr(executor, "chunked", None)
            payload_group = executor.group if backend is None else backend.group
            executor.weight_group = executor.gradient_group = payload_group
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                state = scheduler.hsdp_state
                groups = {
                    param.mesh_info.shard_process_group for param in state.hsdp_params if param.shard_world_size > 1
                }
                if len(groups) > 1:
                    raise ValueError("一个专家单元的参数必须使用同一EFS分片组")
                executor.gradient_owner = (
                    executor.owner._prepare_fsdp_runtime(self, executor)
                    if getattr(executor.owner, "hsdp_scheduler", None) is not None
                    else None
                )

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
        if self.controlled_backward:
            scores = scores.contiguous()
            home = executor.read_weights() if expert_weights is None else expert_weights
            validate_megakernel_expert_inputs(executor, self, hidden, ids, scores, home)
            raw = MegakernelExpertFunction.apply(hidden.reshape(-1, hidden.shape[-1]), scores, *home, key, self)
            variant = 'native'
        else:
            _, plan = self.executions[key]
            weights = expert_weights if expert_weights is not None else executor.read_weights()
            if executor.chunked is not None:
                needed = torch.is_grad_enabled() and any((value.requires_grad for value in (hidden, scores, *weights)))
                raw = ChunkExpertFunction.apply(hidden, scores, *weights, key, self, executor.chunked, plan, needed)
                variant = 'chunk'
            elif plan.token_transport is not None and (
                not isinstance(plan.token_transport, (ForwardTokenDedup, DeviceDispatchPlan))
            ):
                raw = DedupExpertFunction.apply(hidden, scores, *weights, key, self)
                variant = 'dedup'
            else:
                source_rows = plan.dispatch_order // executor.top_k
                raw = DenseExpertFunction.apply(hidden, *weights, key, self, source_rows)
                if isinstance(plan.token_transport, ForwardTokenDedup):
                    self.statistics['dedup_saved_rows'] += plan.token_transport.saved_rows
                variant = 'dense'
        requires_backward = torch.is_grad_enabled() and raw.requires_grad
        self.policy.retire_forward_resources_after_output(self, key, requires_backward=requires_backward)
        if not requires_backward:
            self.complete_expert_execution(key)
        if variant == 'dedup':
            self.statistics['dedup_saved_rows'] += plan.token_transport.saved_rows
            return raw.to(hidden.dtype).reshape_as(hidden)
        if variant == 'dense':
            return combine_selection_outputs(hidden, raw, scores, plan, source_rows)
        return raw.reshape_as(hidden) if variant == 'native' else raw

    def register_fsdp_layer(self, layer: int) -> None:
        """Record a validated independent expert FSDP unit."""
        self.fsdp_layers.add(layer)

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

    def _initialize_megakernel_resources(self, executor: Any, home: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Admit storage and borrow the existing EP payload group and stream once."""
        if self.policy.closed:
            raise RuntimeError("sparse runtime has been closed")
        if self.policy.poisoned:
            raise RuntimeError("sparse runtime is poisoned; whole-job termination is required")
        if self.resources.workspace is not None:
            return
        if not dist.is_initialized():
            raise ValueError("sparse executor requires initialized distributed communication")
        try:
            self.resources._validate_topology(executor)
            geometry = self.resources._validate_initial_home(executor, home)
        except BaseException:
            self.policy.poisoned = True
            raise
        try:
            self.resources._initialize_resources(executor, home, geometry)
        except BaseException:
            self.policy.poisoned = True
            self.policy._initialization_failed = True
            raise

    def _restore_megakernel_weights_at_demand(self, key: ExecutionKey, *, admission_error: Any = None) -> None:
        """Restore retired replica buffers before replay without reading parameters.

        Args:
            key: First admitted sparse backward execution, also reused by replay.

        The same admission is reused by demand preparation without checkpointing.
        Repeated calls after restoration neither allocate nor communicate.
        """
        if self.resources.weight_domain.parked:
            error = admission_error
            try:
                if error is not None:
                    raise error
                self.policy.validate_backward(self, key)
                if self.policy.backward_position != 0:
                    raise RuntimeError("retired weights may resume only at the first sparse backward demand")
            except Exception as exc:
                error = exc
            try:
                self.resources.restore_weight_storage(error)
            except BaseException:
                self.policy.poisoned = True
                raise
            self.statistics["weight_storage_restores"] += 1

    def retire_forward_scratch(self, key: ExecutionKey, *, requires_backward: bool = False) -> None:
        """Release temporary projection storage after the last original forward.

        Saved X/Z/returned values have independent storage. C has joined V and
        T before arena.end; allocator stream records protect queued consumers.
        Dropping only arena references keeps these regions out of the loss peak.
        Replay and backward regrow them during their normal phase admission.
        W retires only when the caller confirms the returned result needs backward;
        grad mode alone does not cover frozen inputs and parameters.
        """
        if is_replaying() or key.layer != len(self.executors) - 1:
            return
        if key.version != self.version or key.invocation != self.sequence or not self.trace or self.trace[-1] != key:
            self.policy.poisoned = True
            raise RuntimeError("forward scratch retirement requires the current final execution")
        self.resources.retire_forward_scratch()
        if requires_backward:
            try:
                if self.weight_leases:
                    raise RuntimeError("weight retirement requires every forward lease to be released")
                self.resources.retire_weight_storage()
            except BaseException:
                self.policy.poisoned = True
                raise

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
        if ids.shape != scores.shape or ids.numel() != hidden.numel() // hidden.shape[-1] * executor.top_k:
            raise ValueError("MoonEP路由维度与token数不匹配")
        if key not in self.executions:
            with torch.profiler.record_function("moonep::plan"):
                try:
                    self.executions[key] = executor, prepare_collective_execution_plan(
                        executor, self, ids.reshape(-1).long(), key
                    )
                except BaseException:
                    self.resources.cancel_home_layout(key)
                    raise
            if isinstance(self.executions[key][1].token_transport, DeviceDispatchPlan):
                self.prepare_expert_weights(key)
                self.resources.initialize_dispatch(executor, hidden)
            elif executor.token_dedup and (executor.forward_ratio > 0.0 or executor.backward_ratio > 0.0):
                # Start replica materialization before the metadata exchange so W can cover it.
                self.prepare_expert_weights(key)
                _, base_plan = self.executions[key]
                if executor.backward_ratio == 0.0:
                    dedup = prepare_forward_dedup(
                        base_plan.dispatch_order,
                        base_plan.token_send,
                        base_plan.token_recv,
                        executor.top_k,
                        executor.group,
                        forward_ratio=executor.forward_ratio,
                        target_order=base_plan.sort_order,
                    )
                else:
                    local_error = None
                    try:
                        local = prepare_source_token_deduplication(
                            base_plan.dispatch_order,
                            base_plan.token_send,
                            base_plan.token_recv,
                            executor.top_k,
                            forward_ratio=executor.forward_ratio,
                            backward_ratio=executor.backward_ratio,
                        )
                    except Exception as exc:
                        local_error = exc
                        local = failed_local_dedup(
                            base_plan.token_send, base_plan.token_recv, device=ids.device, top_k=executor.top_k
                        )
                    try:
                        dedup = complete_token_deduplication_metadata(
                            local,
                            executor.group,
                            device=ids.device,
                            width=hidden.shape[-1],
                            score_lanes=max(1, scores.element_size() // hidden.element_size()),
                            source_inverse=base_plan.unpermute_indices,
                            target_order=base_plan.sort_order,
                        )
                    except Exception as exc:
                        raise RuntimeError("nonfused dedup metadata exchange failed on an EP rank") from (
                            local_error if local_error is not None else exc
                        )
                self.executions[key] = executor, replace(base_plan, token_transport=dedup)
                self.statistics["dedup_route_samples"] += 1
                self.statistics["dedup_dense_fallbacks"] += int(dedup.saved_rows == 0)

    def _megakernel_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
        *,
        expert_weights: Any = None,
    ) -> None:
        """Admit inputs and build the original native route from a restoration hook.

        Args:
            key: Invocation captured before FSDP restores home parameter storage.
            hidden: BF16 source token activations.
            ids: Original INT64 Top-K expert IDs.
            scores: BF16 or FP32 differentiable routing scores.
            expert_weights: Optional current home views for standalone execution.
        """
        home = executor.read_weights() if expert_weights is None else expert_weights
        self._initialize_megakernel_resources(executor, home)
        error = None
        try:
            validate_megakernel_expert_inputs(executor, self, hidden, ids, scores, home)
        except Exception as exc:
            error = exc
        if key not in self.executions:
            plan = prepare_megakernel_execution_plan(executor, self, ids, key=key, error=error)
            if executor.dedup_protocol == 'peer_token_v2':
                try:
                    groups = compile_group_plan(plan, executor, hidden.reshape(-1, hidden.shape[-1]), scores, key, self)
                except BaseException:
                    self.policy.poisoned = True
                    raise
                plan = replace(plan, grouped=groups)
            self.executions[key] = executor, plan
        elif error is not None:
            self.policy.poisoned = True
            raise RuntimeError(
                "sparse replay argument validation failed; whole-job termination is required "
                "because replay errors are not collectively converged"
            ) from error

    def begin_checkpoint_replay(self, backward_key: ExecutionKey, *, error: Any = None) -> None:
        """Admit a whole-region replay without reading homes or advancing the B token."""
        try:
            if error is not None:
                raise error
            if (
                backward_key.version != self.version
                or backward_key not in self.executions
                or backward_key not in self.trace
            ):
                raise RuntimeError("MoonEP replay requires a live original invocation")
            if self.controlled_backward:
                self.policy.validate_backward(self, backward_key)
        except Exception as exc:
            error = exc
        if self.controlled_backward:
            if self.resources.weight_domain.parked:
                self._restore_megakernel_weights_at_demand(backward_key, admission_error=error)
                return
            if error is not None:
                self.policy.poisoned = True
        if error is not None:
            raise error

    def release_replay_lease(self, key: ExecutionKey) -> None:
        """Return only a live intermediate R lease, retaining its original plan/trace."""
        if key not in self.executions or key not in self.trace:
            raise RuntimeError("MoonEP replay release requires a live original invocation")
        self.require_weight_lease(key)
        self.release_expert_weight_lease(key)
        if key.layer in self.fsdp_layers:
            self.replay_released.add(key)
