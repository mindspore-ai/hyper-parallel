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
"""MoonEP member sharing the ordinary expert algorithm and FSDP parameter lifecycle."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import Tensor, nn

from hyper_parallel.trainer.runtime.monitor.interface import report_statistics
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import validate_ep_layout
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
    match_grouped_experts_inputs,
)
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.expert_parallel.moonep.expert_parameters import (
    launch_replica_gradient_return,
    unpack_replica_gradient_rows,
)
from hyper_parallel.distributed.expert_parallel.moonep.fsdp import (
    _ExpertGradientBucket, _GradientDelivery, can_merge_into_bucket, install_expert_gradient_shards,
    pack_expert_gradients, reduce_expert_gradients, supports_direct_exchange,
)
from hyper_parallel.distributed.expert_parallel.moonep.gradient_exchange import (
    AllToAllExpertGradientExchange,
    ExpertGradientExchange,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.plan import ExecutionPlan
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.distributed.expert_parallel.moonep.runtime import (
    MoonEPExecutionService,
    CollectiveExpertBinding,
)
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec


class MoonEPGroupedExperts(GroupedExpertsModule):
    """Balance execution with temporary replicas while retaining home Shard(0) Parameters."""

    def __init__(
        self,
        *,
        config: GroupedExpertsConfig | None = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Any = None,
        moonep_replica_capacity: int | None = None,
        overlap_shared_expert: bool = True,
        activation_dtype: str = "input", swiglu_limit: float | None = None,
        execution_backend: str = "collective_autograd",
        execution_options: dict | None = None,
    ) -> None:
        """Construct the shared algorithm without acquiring runtime resources.

        Args:
            config: Canonical expert algorithm configuration, exclusive with module.
            module: Packed source whose parameters and training state are retained.
            module_fqn: Source expert boundary for replacement metadata.
            context: Builder-provided model configuration and initialization facts.
            moonep_replica_capacity: Remote expert slots per rank; None means E/EP.
            overlap_shared_expert: Enable context-owned shared FC1/FC2 scheduling.
            activation_dtype: SwiGLU precision when adopting a packed source without a canonical config.
            swiglu_limit: Clamp override when adopting a packed source without a canonical config.
            execution_backend: Differentiable collective, managed collective or upstream MegaMoE.
            execution_options: Managed prefetch, gradient accumulation and direct exchange settings.
        """
        super().__init__(
            config=config, module=module, module_fqn=module_fqn, context=context,
            activation_dtype=activation_dtype, swiglu_limit=swiglu_limit,
        )
        if execution_backend not in ("collective_autograd", "collective_managed", "megamoe_managed"):
            raise ValueError(f"Unknown MoonEP execution_backend: {execution_backend}")
        self.execution_backend = execution_backend
        self.fsdp_lifecycle_hooks_enabled = execution_backend != "collective_autograd"
        self._fsdp_forward_signature = None
        if self.fsdp_lifecycle_hooks_enabled:
            self._moonep_gradient_pending = None
            self._moonep_parameter_layout = None
        self._expert_gradient_exchange: ExpertGradientExchange | None = None
        self.execution_options = dict(execution_options or {})
        if isinstance(self.execution_options.get("replica_cost_rows"), list):
            self.execution_options["replica_cost_rows"] = tuple(self.execution_options["replica_cost_rows"])
        self.precision = self.execution_options.get("precision", "bf16")
        if self.precision not in ("bf16", "mxfp8"):
            raise ValueError("Managed MoonEP precision must be bf16 or mxfp8")
        if execution_backend == "collective_autograd" and self.execution_options:
            raise ValueError("execution_options require a managed MoonEP backend")
        self._resolve_gradient_exchange = self.execution_options.get("direct_gradient_exchange", True)
        if not isinstance(self._resolve_gradient_exchange, bool):
            raise ValueError("direct_gradient_exchange must be a boolean")
        allowed_options = {
            "prefetch_depth", "gradient_accumulation_fusion", "direct_gradient_exchange", "activation", "swiglu_limit",
            "precision", "cache_backward_weights", "placement_policy",
            "device_route_token_bound", "device_route_receive_factor", "balance_target", "replica_planner",
            "defer_replica_gradients", "overlap_home_copy",
        }
        if execution_backend == "collective_managed":
            if self.execution_options.get("replica_planner", "host") != "host":
                raise ValueError("NF uses the HyperParallel planner. Remove replica_planner or select megamoe_managed.")
            placement = self.execution_options.get("placement_policy", "balanced")
            if placement not in ("balanced", "bounded"):
                raise ValueError("NF supports balanced or bounded placement")
            if placement != "bounded" and "device_route_token_bound" in self.execution_options:
                raise ValueError("NF only uses device_route_token_bound with bounded placement")
        if execution_backend == "megamoe_managed":
            allowed_options.update(("weight_transport", "initial_token_capacity", "initial_receive_capacity",
                                    "early_prepare", "compact_ids", "overlap_router", "replica_cost_rows",
                                    "gather_physical_ids",
                                    "async_router", "prioritize_replay", "readiness_planner", "gradient_overlap_rows"))
        unsupported_options = self.execution_options.keys() - allowed_options
        if unsupported_options:
            raise ValueError(f"Unsupported managed MoonEP options: {sorted(unsupported_options)}")
        if execution_backend != "collective_autograd":
            unsupported = []
            if self.config.routing_weight_mode != "output":
                unsupported.append("routing_weight_mode must be output")
            if self.config.activation is not None:
                unsupported.append("custom activation is unsupported")
            if self.config.top_k is None:
                unsupported.append("static top_k is required")
            if overlap_shared_expert:
                unsupported.append("overlap_shared_expert must be False")
            if unsupported:
                raise ValueError("Managed MoonEP: " + "; ".join(unsupported))
        self.execution_binding = None
        self._runtime_owner = False
        self._runtime_closed = False
        self.moonep_replica_capacity = moonep_replica_capacity
        self.overlap_shared_expert = overlap_shared_expert
        self.ep_context: MoonEPContext | None = None

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the job-owned MoonEP context with matching home ownership.

        Args:
            binding: Existing expert mesh and MoonEP runtime context.
        """
        context = binding.ep_context
        if not isinstance(context, MoonEPContext) or context.num_experts != self.config.num_experts:
            raise ValueError("MoonEP experts require a MoonEP context with the same global expert count")
        if self.ep_context is not None and self.ep_context is not context:
            raise ValueError("MoonEP experts already have a different communication owner")
        self.ep_context = context

    def set_expert_gradient_exchange(self, exchange: ExpertGradientExchange) -> None:
        """Override the default gradient exchange after FSDP wrapping and before the first forward.

        Args:
            exchange: Shared exchange for all participating expert layers in this plane.
        """
        if not self.fsdp_lifecycle_hooks_enabled or self.ep_context is None:
            raise ValueError("Direct expert gradient exchange requires managed MoonEP")
        parameters = self.hsdp_scheduler.hsdp_state.hsdp_params
        exchange.validate_groups(self.ep_context.mesh.get_group(), parameters[0].mesh_info.shard_process_group)
        self._expert_gradient_exchange = exchange
        self._resolve_gradient_exchange = False

    @property
    def expert_gradient_forward_routing(self) -> AllToAllExpertGradientExchange | None:
        """Expose the expanded forward vote for the direct AllToAllV exchange."""
        exchange = self._expert_gradient_exchange
        return None if exchange is None else exchange.forward_routing

    def forward(
        self, hidden_states: Tensor, topk_ids: Tensor | None = None, topk_weights: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Run the inherited permute/compute/unpermute with a per-call MoonEP plan.

        Args:
            hidden_states: Source tokens [...,H].
            topk_ids: Logical expert IDs [T,K], unchanged by physical balancing.
            topk_weights: Differentiable route probabilities [T,K].
            **kwargs: Recognized source routing aliases.

        Returns:
            Routed token outputs [...,H]; routing weights are applied exactly once.
        """
        if self.ep_context is None:
            raise ValueError("MoonEP experts must be bound before forward")
        topk_ids, topk_weights = match_grouped_experts_inputs(topk_ids, topk_weights, kwargs)
        output_shape = tuple(hidden_states.shape)
        hidden_states = self.validate_and_flatten_inputs(hidden_states, topk_ids, topk_weights)
        if self.execution_backend == "collective_autograd":
            report_statistics("expert_routes", self, indices=topk_ids, attempted=topk_ids.numel())
        return self.ep_context.execute_experts(self, hidden_states, topk_ids, topk_weights, output_shape)

    def read_expert_weights(self) -> tuple[Tensor, Tensor]:
        """Borrow transposed compute views without changing parameter ownership."""
        return tuple((weight.to_local() if isinstance(weight, DTensor) else weight).mT
                     for weight in (self.gate_up_proj, self.down_proj))

    def runtime_group_key(self) -> tuple:
        """Isolate services by actual EP mesh, backend, dimensions and execution policy."""
        config = self.config
        return (id(self.ep_context.mesh.get_group()) if self.ep_context is not None else id(self),
                self.execution_backend, config.num_experts, config.hidden_size, config.intermediate_size,
                config.top_k, config.swiglu_limit, self.moonep_replica_capacity,
                tuple(sorted(self.execution_options.items())), self.gate_up_proj.dtype)

    def prepare_runtime_group(self, modules: list[nn.Module]) -> None:
        """Bind one compatible service after FSDP and parameter materialization."""
        if self.execution_backend == "collective_autograd":
            return
        if any(module.execution_binding is not None for module in modules):
            raise ValueError("MoonEP runtimes are already prepared")
        bindings = []
        for module in modules:
            if module.ep_context is None:
                raise ValueError("Bind MoonEP before preparing runtimes")
            geometry = dict(
                ep_group=module.ep_context.mesh.get_group(),
                ep_size=module.ep_context.mesh.size(),
                num_experts=module.config.num_experts,
                top_k=module.config.top_k,
                replica_capacity=module.moonep_replica_capacity,
            )
            options = dict(module.execution_options)
            options.pop("direct_gradient_exchange", None)
            options.update(
                activation="swiglu" if module.config.swiglu_limit is None else "clipped",
                swiglu_limit=module.config.swiglu_limit or 0.0,
            )
            bindings.append(CollectiveExpertBinding(module, module.read_expert_weights, **geometry, **options))
        standalone_prefetch = (
            bindings[0].prefetch_depth > 0
            and not any(getattr(module, "hsdp_scheduler", None) is not None for module in modules)
        )
        service = MoonEPExecutionService(
            bindings, standalone_prefetch=standalone_prefetch,
            use_megamoe=self.execution_backend == "megamoe_managed",
        )
        for module, binding in zip(modules, bindings):
            module.execution_binding = binding
        for index, module in enumerate(modules):
            module.ep_context.execution_service = service
            module.ep_context.execution_layer_index = index
        self._runtime_owner = True

    def bind_moonep_router(self, gate):
        """Only opt in for a gate whose final indices feed this expert module directly."""
        binding = self.execution_binding
        if binding is None or not binding.overlap_router:
            return
        import weakref
        service = self.ep_context.execution_service
        if getattr(gate, "_moonep_on_selected", None) is not None:
            raise ValueError("MoonEP router overlap requires an unshared gate")
        if not callable(getattr(gate, "_finish_routing", None)):
            raise ValueError("MoonEP router overlap requires a Gate with final TopK notification")
        gate._moonep_on_selected = lambda ids: service.on_selected(binding, ids)
        self._bound_gate = weakref.ref(gate)

    def close_runtime(self) -> None:
        """Close the group once, then release each holder's borrowed service."""
        if self._runtime_closed or self.ep_context is None:
            return
        service = self.ep_context.execution_service
        if self._runtime_owner and service is not None:
            service.close()
        if hasattr(self, "_bound_gate"):
            gate = self._bound_gate()
            if gate is not None:
                del gate._moonep_on_selected
            del self._bound_gate
        self.ep_context.execution_service = None
        self._runtime_closed = True

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare fixed home ownership and the collective MoonEP protocol."""
        return ParallelModuleSpec(
            "grouped_experts.forward.moonep", "ep", {"forward": ("hidden_states", "topk_ids", "topk_weights")},
            validate=validate_ep_layout,
            options={"num_experts": self.config.num_experts, "moonep": True,
                     "moonep_replica_capacity": self.moonep_replica_capacity,
                     "overlap_shared_expert": self.overlap_shared_expert},
        )

    def _check_parameters(self, state: Any) -> None:
        """Reject user accumulation hooks whose autograd callback would be bypassed."""
        for parameter, _ in self._layouts(state):
            if getattr(parameter.unsharded_param, '_post_accumulate_grad_hooks', None):
                raise ValueError('FSDP MoonEP owns weight gradients; user post-accumulate hooks are unsupported')
            if getattr(parameter.unsharded_param, '_backward_hooks', None):
                raise ValueError('FSDP MoonEP owns weight gradients; user gradient hooks are unsupported')

    @staticmethod
    def _local(value: torch.Tensor) -> torch.Tensor:
        """取 DTensor 的本地张量；例如 EP 专家分片的梯度变为本卡 [P,I,H]。"""
        return value.to_local() if isinstance(value, DTensor) else value

    def _layouts(self, state: Any) -> tuple[tuple[Any, bool], tuple[Any, bool]]:
        """按真实共享存储绑定两组参数和 GMM 视图；例如 [P,2I,H] 需要转置 dW。"""
        if self._moonep_parameter_layout is not None:
            return self._moonep_parameter_layout
        parameters = state.hsdp_params
        layouts = []
        for view in self.execution_binding.read_weights():
            view = self._local(view)
            matches = []
            for parameter in parameters:
                local = self._local(parameter.unsharded_param)
                if (
                    view.untyped_storage().data_ptr() != local.untyped_storage().data_ptr()
                    or view.storage_offset() != local.storage_offset()
                ):
                    continue
                if view.shape == local.shape and view.stride() == local.stride():
                    matches.append((parameter, False))
                elif (
                    local.ndim == 3
                    and view.shape == local.transpose(1, 2).shape
                    and (view.stride() == local.transpose(1, 2).stride())
                ):
                    matches.append((parameter, True))
            if len(matches) != 1:
                raise RuntimeError('专家 GMM 视图必须唯一对应真实 FSDP 参数或其二维转置')
            layouts.append(matches[0])
        if len(layouts) != 2 or layouts[0][0] is layouts[1][0]:
            raise RuntimeError('专家梯度扩展要求 gate/up 和 down 分别对应独立参数')
        self._moonep_parameter_layout = tuple(layouts)
        return self._moonep_parameter_layout

    def _bind_default_gradient_exchange(self, state: Any, runtime: MoonEPExecutionService) -> None:
        """Resolve the policy once after FSDP has initialized dtypes and restored the actual shapes."""
        binding = self.execution_binding
        self._resolve_gradient_exchange = False
        if binding.ranks <= 1 or binding.replica_capacity == 0 or binding.gradient_accumulation_fusion is False:
            return
        planner = getattr(binding, "replica_planner", None)
        if planner == "moonep" and binding.weight_transport == "hccl":
            # The collective-only route has no cross-EFS guest manifest.
            return
        if supports_direct_exchange(state.hsdp_params, expert_axis=getattr(binding, "weight_transport", None) == "peer"):
            shard_group = state.hsdp_params[0].mesh_info.shard_process_group
            self._expert_gradient_exchange = runtime.gradient_exchange_for(binding.group, shard_group, state.device)

    def uses_accumulated_grad(self, state: Any) -> bool:
        """Use FP32 accumulators for direct exchange and honor explicit fusion settings.

        The owner marker is attached by VeOmni only when its gradient accumulation
        fusion switch is enabled.
        """
        enabled = getattr(self.execution_binding, 'gradient_accumulation_fusion', None)
        if enabled is False:
            return False
        if self._expert_gradient_exchange is not None:
            return True
        marked = all(
            (
                getattr(parameter.unsharded_param, '_veomni_fused_wgrad_owner', None) is parameter
                for parameter, _ in self._layouts(state)
            )
        )
        if enabled is True and (not marked):
            if any((parameter.reduce_comm_dtype() != torch.float32 for parameter, _ in self._layouts(state))):
                raise ValueError('MoonEP fused wgrad requires FP32 FSDP reduction')
            return True
        return marked

    @torch.no_grad()
    def accumulation_buffers(self, state: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow real FSDP FP32 accumulators without resetting earlier microsteps."""
        buffers = []
        for parameter, _ in self._layouts(state):
            if parameter.unsharded_param.grad is not None:
                raise RuntimeError('MoonEP fused gradients require exclusive ownership of the expert parameter')
            if parameter.reduce_comm_dtype() != torch.float32:
                raise ValueError('MoonEP fused wgrad requires FP32 FSDP reduction')
            local = self._local(parameter.unsharded_param)
            if parameter.unsharded_accumulated_grad is None:
                parameter.unsharded_accumulated_grad = torch.zeros_like(local, dtype=torch.float32)
            target = parameter.unsharded_accumulated_grad_data
            if target.dtype != torch.float32 or target.shape != local.shape or (not target.is_contiguous()):
                raise ValueError('MoonEP accumulation requires contiguous FP32 parameter gradient buffers')
            buffers.append(target)
        return tuple(buffers)

    def publish_expert_gradients(
        self,
        home: tuple[torch.Tensor, torch.Tensor] | None,
        replicas: tuple[torch.Tensor, torch.Tensor],
        plan: ExecutionPlan,
        *,
        home_dtype: torch.dtype | None = None,
    ) -> None:
        """Publish private expert gradients for the next FSDP reduction boundary."""
        if self._moonep_gradient_pending is not None:
            raise RuntimeError("MoonEP must consume the previous backward before publishing another")
        state = self.execution_binding.owner.hsdp_scheduler.hsdp_state
        self._check_parameters(state)
        device = replicas[0].device
        ready = None
        if device.type != "cpu":
            backend = torch.get_device_module(device)
            ready = backend.Event()
            ready.record(backend.current_stream(device))
        # Wire order must be identical even on ranks with no guests. Select it
        # from the common execution configuration, never from local strides.
        binding = self.execution_binding
        transpose_wire = (
            self.execution_backend == "megamoe_managed"
            and getattr(binding, "weight_transport", None) == "peer"
            and getattr(binding, "placement_policy", None) == "bounded"
            and getattr(binding, "precision", None) == "mxfp8"
            and all(p.shard_world_size == 1 for p in state.hsdp_params)
        )
        self._moonep_gradient_pending = _GradientDelivery(home, replicas, plan, ready, home_dtype, transpose_wire)

    def _install_home(self, layouts: tuple, home: tuple) -> None:
        """Preserve ordinary parameter dtype and BF16 accumulation boundaries."""
        for (parameter, transposed), contribution in zip(layouts, home):
            value = parameter.unsharded_param
            if not value.requires_grad:
                continue
            if contribution.device.type != 'cpu':
                backend = torch.get_device_module(contribution.device)
                contribution.record_stream(backend.current_stream(contribution.device))
            if transposed:
                contribution = contribution.transpose(1, 2).contiguous()
            if contribution.shape != self._local(value).shape or contribution.dtype != value.dtype:
                raise ValueError('MoonEP home gradient must match the physical parameter shape and dtype')
            if value.grad is None:
                if isinstance(value, DTensor):
                    contribution = DTensor.from_local(
                        contribution, value.device_mesh, value.placements, shape=value.shape
                    )
                value.grad = contribution
            else:
                self._local(value.grad).add_(contribution)

    def _merge_replica_gradients(
        self, layouts: tuple, delivery: _GradientDelivery, received: Tensor, packed: _ExpertGradientBucket | None,
    ) -> None:
        """Merge returned rows into the owning experts in their parameter layouts."""
        binding = self.execution_binding
        sparse = (getattr(binding, "placement_policy", None) == "bounded"
                  or getattr(binding, "cache_backward_weights", False))
        if sparse and not delivery.plan.send_slots:
            # Ranks without exported experts still joined the collective.
            return
        contributions = unpack_replica_gradient_rows(
            received, delivery.replicas, getattr(delivery, "transpose_wire", False),
        )
        plan = delivery.plan
        accumulated = delivery.home is None
        for (parameter, transposed), contribution in zip(layouts, contributions):
            if not parameter.unsharded_param.requires_grad:
                continue
            if transposed:
                contribution = contribution.mT
            if packed is not None:
                packed.add_replica_rows(parameter, contribution, plan.send_slots)
            elif accumulated:
                target = self._local(parameter.unsharded_accumulated_grad_data)
                for remote_row, local_row in enumerate(plan.send_slots):
                    target[local_row].add_(contribution[remote_row])
            else:
                target = self._local(parameter.unsharded_param.grad)
                if sparse:
                    # Repeated BF16 index_add_ on A5 may accumulate peers in
                    # different orders. Sum each exported row in wire order
                    # and round once, without promoting the entire home table.
                    for slot in dict.fromkeys(plan.send_slots):
                        row = target[slot]
                        merged = row.to(torch.float32)
                        for index, owner in enumerate(plan.send_slots):
                            if owner == slot:
                                # A strided transpose in FP32 add can hold up the
                                # main stream after MHC. Materialize only this row.
                                merged.add_(contribution[index].contiguous())
                        if merged is not row:
                            row.copy_(merged)
                    continue
                merge_dtype = torch.promote_types(target.dtype, contribution.dtype)
                merged = target.to(merge_dtype)
                merged.index_add_(0, plan.send_ids, contribution.to(merge_dtype).contiguous())
                if merged is not target:
                    target.copy_(merged)

    def _start_gradient_delivery(self, layouts: tuple, delivery: _GradientDelivery):
        """Submit A2AV and install the local contribution while it runs."""
        device = delivery.replicas[0].device
        if delivery.ready is not None:
            stream = torch.get_device_module(device).current_stream(device)
            stream.wait_event(delivery.ready)
            for contribution in delivery.replicas:
                contribution.record_stream(stream)

        plan = delivery.plan
        exchange = None
        if plan.any_migration:
            exchange = launch_replica_gradient_return(
                delivery.replicas, plan, getattr(self.execution_binding, "return_group", self.execution_binding.weight_group),
                delivery.transpose_wire,
            )
        if delivery.home is not None:
            home = delivery.home
            if delivery.home_dtype is not None:
                # Preserve the original rounding boundary before any replica sums.
                if delivery.ready is not None:
                    for source in home:
                        source.record_stream(stream)
                home = tuple(value.to(delivery.home_dtype).contiguous() for value in home)
            self._install_home(layouts, home)
        return exchange

    def _consume_gradient_delivery(
        self, layouts: tuple, delivery: _GradientDelivery, pack_parameters: tuple,
    ) -> tuple[_ExpertGradientBucket, ...]:
        """Merge before EFS reads the gradients."""
        exchange = self._start_gradient_delivery(layouts, delivery)
        prepared = ()
        if exchange is not None:
            _outgoing, received, work = exchange
            plan = delivery.plan
            if pack_parameters:
                prepared = pack_expert_gradients(pack_parameters)
            work.wait()
            if delivery.ready is not None and delivery.home is not None and plan.send_ids.device.type != "cpu":
                backend = torch.get_device_module(received.device)
                plan.send_ids.record_stream(backend.current_stream(received.device))
            self._merge_replica_gradients(layouts, delivery, received, prepared[0] if prepared else None)
        return prepared

    def _can_defer_return(self, state: Any, params: tuple, delivery: _GradientDelivery) -> bool:
        """No-sync accumulates in full FP32 buffers even when the final delivery is sharded."""
        local_accumulation = (
            not state.reduce_grads and delivery.home is None
            and getattr(self.execution_binding, "weight_transport", None) == "peer"
            and all(p.unsharded_accumulated_grad is not None and p.unsharded_accumulated_grad.dtype == torch.float32
                    for p in params)
        )
        return (
            delivery.ready is not None and delivery.plan.any_migration
            and getattr(self.execution_binding, "defer_replica_gradients", False)
            and (self.precision == "mxfp8" or (
                self.precision == "bf16" and getattr(self.execution_binding, "replica_planner", None) == "moonep"
            ))
            and len(params) == 2 and delivery.replicas[0].device.type == "npu"
            and not state.scheduler_ctx.defer_grad_finalize
            and (all(t.dtype == torch.float32 for t in delivery.replicas)
                 or (delivery.home is not None and all(t.dtype == torch.bfloat16 for t in delivery.replicas)))
            and (local_accumulation or all(p.shard_world_size == p.replicate_world_size == 1 for p in params))
        )

    def _defer_return(self, state: Any, params: tuple, delivery: _GradientDelivery) -> tuple:
        """Queue G and its merge on one service stream, then publish the consumer fence."""
        runtime = self.execution_binding.runtime
        device = delivery.replicas[0].device
        backend = torch.get_device_module(device)
        if getattr(self.execution_binding, "prioritize_replay", False):
            runtime.prefetch_replay_before_return()
        if runtime.gradient_merge_stream is None:
            runtime.gradient_merge_stream = backend.Stream(device=device)
        stream = runtime.gradient_merge_stream
        current = backend.current_stream(device)
        stream.wait_stream(current)
        # _consume_gradient_delivery records home, replica and index tensors
        # on the actual merge stream. Only pre-existing grad storage is extra.
        for param in params:
            for grad in (param.unsharded_accumulated_grad, param.unsharded_param.grad):
                if grad is not None:
                    self._local(grad).record_stream(stream)
        with backend.stream(stream):
            layouts = self._layouts(state)
            # Only exported experts receive rows. Other ranks may finish
            # accumulation/scaling before joining the same collective.
            no_incoming = (getattr(self.execution_binding, "placement_policy", None) == "bounded"
                           and not delivery.plan.send_slots)
            if no_incoming:
                _outgoing, _received, work = self._start_gradient_delivery(layouts, delivery)
            else:
                self._consume_gradient_delivery(layouts, delivery, ())
            for param in params:
                param.accumulate_unsharded_grad_if_needed()
                if state.reduce_grads:
                    # EFS1 only reshapes/scales locally. Preserve the native dtype and order.
                    param.reduce_scatter_grad(reduce_op=state.reduce_op_type)
                    output = param.reduce_scatter_comm_ctx.reduce_scatter_output
                else:
                    # Move the grad here so the scheduler's subsequent call is a no-op.
                    param.to_accumulated_grad_if_needed()
                    output = param.unsharded_accumulated_grad
                self._local(output).record_stream(current)
            if no_incoming:
                work.wait()
            done = stream.record_event()
        if state.reduce_grads:
            for param in params:
                param.reduce_scatter_comm_ctx.shared = done
        else:
            # No FSDP reduction slot on non-final microsteps. Join before backward returns.
            torch.autograd.Variable._execution_engine.queue_callback(lambda: current.wait_event(done))
        self._moonep_gradient_pending = None
        runtime.prefetch_mxfp8_after_return()
        return params if state.reduce_grads else ()

    @torch.no_grad()
    def fsdp_reduce_gradients(self, state: Any) -> tuple:
        """Deliver expert gradient shards through the configured exchange."""
        if self.execution_binding is None or self.execution_binding.gradient_owner is None:
            return ()
        params = tuple(
            parameter for parameter in state.hsdp_params
            if parameter.sharded_param.requires_grad and hasattr(parameter, "_unsharded_param")
        )
        delivery = self._moonep_gradient_pending
        exchange = self._expert_gradient_exchange
        if exchange is not None and state.reduce_grads and delivery is not None:
            if delivery.home is not None or not can_merge_into_bucket(
                    params, expert_axis=getattr(self.execution_binding, "weight_transport", None) == "peer"):
                raise ValueError("Direct expert gradient exchange requires FP32 accumulators and regular EFS shards")
            output, sizes, completion = exchange.reduce(
                params, self._layouts(state), delivery.replicas, delivery.plan, delivery.ready,
            )
            self._moonep_gradient_pending = None
            install_expert_gradient_shards(state, params, sizes, output, completion)
            return params
        if (delivery is not None and (exchange is None or not state.reduce_grads)
                and self._can_defer_return(state, params, delivery)):
            return self._defer_return(state, params, delivery)
        prepared = ()
        if delivery is not None:
            pack_parameters = params if (
                delivery.home is None and state.reduce_grads and can_merge_into_bucket(params)
            ) else ()
            prepared = self._consume_gradient_delivery(self._layouts(state), delivery, pack_parameters)
            self._moonep_gradient_pending = None
        for parameter in params:
            parameter.accumulate_unsharded_grad_if_needed()
        result = reduce_expert_gradients(state, params, prepared)
        if delivery is not None and getattr(self.execution_binding, "prefetch_axes", False):
            self.execution_binding.runtime.prefetch_mxfp8_after_return()
        return result

    def fsdp_pre_forward(self, _state: Any, args: tuple, kwargs: dict) -> None:
        """Capture FSDP's cast routing inputs before restoring expert parameters."""
        if self.execution_backend == 'collective_autograd':
            return
        self._require_fsdp_runtime()
        if len(args) >= 3:
            values = args[:3]
        else:
            bound = self._fsdp_forward_signature.bind(*args, **kwargs).arguments
            if 'hidden_states' in bound and 'topk_ids' in self._fsdp_forward_signature.parameters:
                ids, scores = match_grouped_experts_inputs(
                    bound.get('topk_ids'), bound.get('topk_weights'), bound.get('kwargs', {})
                )
                values = (bound['hidden_states'], ids, scores)
            else:
                values = tuple(bound.values())
        self.ep_context.execution_service.capture_fsdp_forward_inputs(self.execution_binding, values)

    def fsdp_prefetch_submitted(self, state: Any, direction: str) -> None:
        """Notify the runtime of a submitted forward or backward home prefetch."""
        if self.execution_binding is not None and self.ep_context is not None:
            runtime = self.ep_context.execution_service
            if runtime is not None:
                runtime.notify_fsdp_prefetch(self.execution_binding, self, state, direction)

    def fsdp_post_unshard(self, state: Any) -> None:
        """Prepare the needed invocation with fully installed home parameters."""
        if self.execution_backend == 'collective_autograd':
            return
        if self.execution_binding is None or self.ep_context is None or self.ep_context.execution_service is None:
            if self._runtime_closed:
                raise RuntimeError('MoonEP runtime is closed')
            return
        runtime = self.ep_context.execution_service
        try:
            if self._resolve_gradient_exchange and self.execution_binding.layer in runtime.forward_inputs:
                self._bind_default_gradient_exchange(state, runtime)
            runtime.prepare_fsdp_home(self.execution_binding, backward=state.scheduler_ctx.root_bp_state)
        except BaseException:
            runtime.fsdp_prefetch_candidates.clear()
            runtime.policy.poisoned = True
            raise

    def _require_fsdp_runtime(self) -> None:
        """Fail at the real execution boundary if post-materialization prepare was omitted."""
        if (
            self._runtime_closed
            or self.execution_binding is None
            or self.ep_context is None
            or self.ep_context.execution_service is None
        ):
            raise RuntimeError(
                "prepare_module_runtimes must bind MoonEP after parameter materialization and before forward"
            )

    def has_pending_expert_gradients(self) -> bool:
        """Whether a producer delivery still needs the FSDP pre-reduce boundary."""
        return getattr(self, "_moonep_gradient_pending", None) is not None

    def _prepare_fsdp_runtime(self, runtime: Any, binding: Any) -> Any:
        scheduler = getattr(self, 'hsdp_scheduler', None)
        if scheduler is None:
            return None
        if len(scheduler.modules) != 1 or scheduler.cell is not self:
            raise ValueError('MoonEP experts must form an independent FSDP unit')
        parameters = [parameter.sharded_param for parameter in scheduler.hsdp_state.hsdp_params]
        if len(parameters) != 2:
            raise ValueError('FSDP MoonEP units must own exactly the two expert weight parameters')
        if any((getattr(parameter, '_post_accumulate_grad_hooks', None) for parameter in parameters)):
            raise ValueError('FSDP MoonEP does not support parameter post-accumulate hooks')
        if any((getattr(parameter, '_backward_hooks', None) for parameter in parameters)):
            raise ValueError('FSDP MoonEP does not support parameter gradient hooks')
        if (
            getattr(binding, 'gradient_accumulation_fusion', None) is True
            and any((parameter.requires_grad for parameter in parameters))
            and (not all((parameter.requires_grad for parameter in parameters)))
        ):
            raise ValueError('Explicit fused MoonEP accumulation requires both expert weights to be trainable')
        state = scheduler.hsdp_state
        if len({parameter.shard_world_size for parameter in state.hsdp_params}) != 1:
            raise ValueError("MoonEP expert parameters must share an EFS group")
        self._fsdp_forward_signature = inspect.signature(self.forward)
        runtime.register_fsdp_layer(binding.layer)
        return self
