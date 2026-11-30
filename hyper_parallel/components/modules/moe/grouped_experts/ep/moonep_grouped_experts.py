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
from contextlib import contextmanager

from typing import Any

import torch
from torch import Tensor, nn

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import validate_ep_layout
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
    match_grouped_experts_inputs,
)
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.expert_parallel.moonep.gradient_delivery import _GradientDelivery
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.distributed.expert_parallel.moonep.context_execution_service import MoonEPExecutionService
from hyper_parallel.distributed.expert_parallel.moonep.expert_binding import (
    CollectiveExpertBinding,
    MegakernelExpertBinding,
)
from hyper_parallel.distributed.expert_parallel.moonep.schedules.chunked_token_pipeline import ChunkedTokenPipeline
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec


class MoonEPGroupedExperts(GroupedExpertsModule):
    """Balance execution with temporary replicas while retaining home Shard(0) Parameters."""

    fsdp_all_gather_hook_params: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        config: GroupedExpertsConfig | None = None,
        module: nn.Module | None = None,
        module_fqn: str = "",
        context: Any = None,
        moonep_replica_capacity: int | None = None,
        overlap_shared_expert: bool = True,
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
            execution_backend: Differentiable collective, managed collective or native routed strategy.
            execution_options: Explicit backend policy and physical token pipeline options.
        """
        super().__init__(config=config, module=module, module_fqn=module_fqn, context=context)
        if execution_backend == "native_routed":
            execution_backend = "megakernel_managed"
        if execution_backend not in ("collective_autograd", "collective_managed", "megakernel_managed"):
            raise ValueError(f"Unknown MoonEP execution_backend: {execution_backend}")
        self.execution_backend = execution_backend
        self.fsdp_lifecycle_hooks_enabled = execution_backend != "collective_autograd"
        self._fsdp_forward_signature = None
        if self.fsdp_lifecycle_hooks_enabled:
            self._moonep_gradient_pending = []
            self._moonep_parameter_layout = None
        self.execution_options = dict(execution_options or {})
        if execution_backend == "collective_autograd" and self.execution_options:
            raise ValueError("execution_options require collective_managed or megakernel_managed")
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
            options = dict(module.execution_options)
            chunk_rows = options.pop("chunk_rows", None)
            binding_type = (
                MegakernelExpertBinding if self.execution_backend == "megakernel_managed" else CollectiveExpertBinding
            )
            if binding_type is CollectiveExpertBinding:
                options.update(
                    activation="swiglu" if module.config.swiglu_limit is None else "clipped",
                    swiglu_limit=module.config.swiglu_limit or 0.0,
                )
            else:
                options["swiglu_limit"] = module.config.swiglu_limit
            binding = binding_type(
                module,
                module.read_expert_weights,
                ep_group=module.ep_context.mesh.get_group(),
                ep_size=module.ep_context.mesh.size(),
                num_experts=module.config.num_experts,
                top_k=module.config.top_k,
                replica_capacity=module.moonep_replica_capacity,
                **options,
            )
            if chunk_rows is not None:
                if binding_type is not CollectiveExpertBinding or binding.token_dedup:
                    raise ValueError("chunk_rows requires collective_managed without dedup")
                binding.chunked = ChunkedTokenPipeline(binding.group, chunk_rows)
            module.execution_binding = binding
            bindings.append(binding)
        standalone_prefetch = (
            self.execution_backend == "collective_managed"
            and not any(getattr(module, "hsdp_scheduler", None) is not None for module in modules)
            and bindings[0].prefetch_depth > 0
        )
        service = MoonEPExecutionService(
            bindings, execution_backend=self.execution_backend, standalone_prefetch=standalone_prefetch
        )
        for index, module in enumerate(modules):
            module.ep_context.execution_service = service
            module.ep_context.execution_layer_index = index
        self._runtime_owner = True

    def close_runtime(self) -> None:
        """Close the group once, then release each holder's borrowed service."""
        if self._runtime_closed or self.ep_context is None:
            return
        service = self.ep_context.execution_service
        if self._runtime_owner and service is not None:
            service.close()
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

    def uses_accumulated_grad(self, state: Any) -> bool:
        """Honor explicit executor policy or the model's fused-wgrad installation.

        The owner marker is attached by VeOmni only when its gradient accumulation
        fusion switch is enabled.
        """
        enabled = getattr(self.execution_binding, 'gradient_accumulation_fusion', None)
        if enabled is False:
            return False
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

    def publish_expert_gradients(self, home: tuple[torch.Tensor, torch.Tensor] | None, remote: Any = None) -> None:
        """Publish private dW or completed g writes before custom backward returns.

        Args:
            home: Complete local home dW, or None for direct FP32 accumulation.
            remote: Optional pending replica return owned by this invocation.
        """
        if self._moonep_gradient_pending:
            raise RuntimeError('MoonEP must consume the previous gradient delivery before another backward')
        state = self.execution_binding.owner.hsdp_scheduler.hsdp_state
        self._check_parameters(state)
        device = self._local(self._layouts(state)[0][0].unsharded_param).device
        ready = None
        if device.type != 'cpu':
            backend = torch.get_device_module(device)
            ready = backend.Event()
            ready.record(backend.current_stream(device))
        self._moonep_gradient_pending.append(_GradientDelivery(home, remote, ready))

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

    @torch.no_grad()
    def fsdp_pre_reduce(self, state: Any) -> Any:
        """Deliver complete expert gradients before FSDP's native reduction.

        Collective execution merges on the caller's stream. Megakernel execution
        returns a context that queues G merge and native reduction on the EP
        stream, with a parameter fence at the existing result-consumption point.

        Args:
            state: 即将执行原生归约的 FSDP 参数状态。

        Returns:
            An optional context manager for the caller's native post_backward.
        """
        if not getattr(self, "_moonep_gradient_pending", ()):
            return
        if self.execution_backend == 'megakernel_managed':
            return self._megakernel_reduction_context(state)
        self._check_parameters(state)
        layouts = self._layouts(state)
        for delivery in self._moonep_gradient_pending:
            if delivery.ready is not None:
                device = self._local(layouts[0][0].unsharded_param).device
                torch.get_device_module(device).current_stream(device).wait_event(delivery.ready)
            accumulated = delivery.home is None
            if accumulated:
                if any((parameter.unsharded_param.grad is not None for parameter, _ in layouts)):
                    raise RuntimeError('MoonEP g must not also receive an autograd parameter gradient')
                if any(
                    (
                        parameter.unsharded_param.requires_grad and parameter.unsharded_accumulated_grad_data is None
                        for parameter, _ in layouts
                    )
                ):
                    raise RuntimeError('MoonEP must publish actual accumulated gradient storage')
            else:
                self._install_home(layouts, delivery.home)
            packet = delivery.remote
            if packet is None:
                continue
            remote_gate_up, remote_down = self.ep_context.execution_service.wait_gradient_return(packet)
            if packet.receive_buffer.device.type != 'cpu':
                stream = torch.get_device_module(packet.receive_buffer.device).current_stream()
                packet.plan.send_ids.record_stream(stream)
            for (parameter, transposed), contribution in zip(layouts, (remote_gate_up, remote_down)):
                if not parameter.unsharded_param.requires_grad:
                    continue
                if accumulated:
                    target = parameter.unsharded_accumulated_grad_data
                    if target is None:
                        raise RuntimeError('MoonEP accumulated gradient is missing before replica merge')
                    if transposed:
                        contribution = contribution.transpose(1, 2)
                    if len(packet.plan.send_slots) != contribution.shape[0] or any(
                        (slot < 0 or slot >= target.shape[0] for slot in packet.plan.send_slots)
                    ):
                        raise RuntimeError('replica gradient return has an invalid host owner mapping')
                    for index, slot in enumerate(packet.plan.send_slots):
                        target[slot].add_(contribution[index])
                else:
                    if parameter.unsharded_param.grad is None:
                        raise RuntimeError('FSDP parameter gradient is missing before replica merge')
                    target = self._local(parameter.unsharded_param.grad)
                    if transposed:
                        contribution = contribution.transpose(1, 2).contiguous()
                    target.index_add_(0, packet.plan.send_ids, contribution)
            self.ep_context.execution_service.statistics['gradient_waits'] += 1
        self._moonep_gradient_pending.clear()

    @contextmanager
    def _megakernel_reduction_context(self, state: Any):
        """Keep G, owner merge and native reduction off the compute stream.

        The parameter's reduction fence joins this stream at FSDP's existing
        reduction-consumption boundary, including expert shard groups of size
        one. Temporary gradient storage belongs to the delivery, not the arena.
        """
        self._check_parameters(state)
        layouts = self._layouts(state)
        domain = self.ep_context.execution_service.resources.gradient_domain
        device = self._local(layouts[0][0].unsharded_param).device
        backend = torch.get_device_module(device)
        asynchronous = (
            state.reduce_grads and not state.comm_fusion_policy.enable_comm_fusion
            and not state.scheduler_ctx.defer_grad_finalize
        )
        stream = domain.stream if asynchronous else backend.current_stream(device)
        with torch.no_grad(), backend.stream(stream):
            for delivery in self._moonep_gradient_pending:
                if delivery.home is None and any(
                    parameter.unsharded_param.grad is not None or parameter.unsharded_accumulated_grad_data is None
                    for parameter, _ in layouts
                ):
                    raise RuntimeError('MoonEP accumulated gradient delivery requires exclusive FP32 owner buffers')
                if delivery.ready is not None:
                    stream.wait_event(delivery.ready)
                home = domain.complete_gradients(delivery.remote)
                if delivery.home is not None:
                    self._install_home(layouts, home)
                self.ep_context.execution_service.statistics['gradient_waits'] += 1
            self._moonep_gradient_pending.clear()
            yield
            if asynchronous:
                ready = backend.Event()
                ready.record(stream)
                for parameter, _ in layouts:
                    parameter.reduce_scatter_comm_ctx.ready_event = ready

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

    def fsdp_post_unshard(self, _state: Any) -> None:
        """Prepare replicas after home parameters become ready."""
        if self.execution_backend == 'collective_autograd':
            return
        if self.execution_binding is None or self.ep_context is None or self.ep_context.execution_service is None:
            if self._runtime_closed:
                raise RuntimeError('MoonEP runtime is closed')
            return
        pending = self.ep_context.execution_service.forward_inputs.get(self.execution_binding.layer)
        if pending is not None:
            key, values = pending
            if key in self.ep_context.execution_service.weight_leases:
                return
            self.ep_context.execution_service.prepare_forward_execution(self.execution_binding, key, *values)
        elif (
            self.ep_context.execution_service.trace
            and self.ep_context.execution_service.trace[-1] in self.ep_context.execution_service.replay_released
            and self.ep_context.execution_service.trace[-1].layer == self.execution_binding.layer
        ):
            key = self.ep_context.execution_service.trace[-1]
        else:
            key = self.ep_context.execution_service.select_prefetch_execution(self.execution_binding)
        if (
            key is None
            or key in self.ep_context.execution_service.weight_leases
            or (pending is None and key in self.ep_context.execution_service.pending_weight_preparations)
        ):
            return
        self.ep_context.execution_service.prepare_restored_weights(key)
        statistic = 'fsdp_ep_demand_preparations' if pending is not None else 'fsdp_ep_prefetches'
        self.ep_context.execution_service.statistics[statistic] += 1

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
        return bool(getattr(self, "_moonep_gradient_pending", ()))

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
        self._fsdp_forward_signature = inspect.signature(self.forward)
        runtime.register_fsdp_layer(binding.layer)
        return self

    def fsdp_pre_all_gather(
        self,
        mesh: Any,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: nn.Module,
        mp_policy: Any,
        *,
        param_name: str,
        local_tensor: torch.Tensor,
        gather_info: Any,
    ) -> tuple[tuple[torch.Tensor, ...], Any]:
        """Choose the physical representation of this local expert weight for this request.

        The receiver is the expert module (HP's module adaptation), while local_tensor
        is the actual ND shard. Data and scales are real collective payloads.

        Args:
            mesh: The FSDP sharding submesh.
            outer_size: Original logical parameter size.
            outer_stride: Original contiguous logical parameter stride.
            module: Actual canonical parameter-owning module.
            mp_policy: FSDP mixed-precision policy, including per-parameter overrides.
            param_name: Selected local parameter name on this module.
            local_tensor: Actual N-D local shard for this request.
            gather_info: Frozen phase, reshard policy, dtype and diagnostic FQN for this request.
        """
        del mesh, outer_stride, module
        if param_name not in self.fsdp_all_gather_hook_params:
            raise ValueError("parameter was not selected for the module all-gather pair")
        if hasattr(local_tensor, "row_data") and hasattr(local_tensor, "col_data"):
            leading = local_tensor.shape[0] * (local_tensor.shape[1] if local_tensor.ndim == 3 else 1)
            if leading % 64:
                raise ValueError("MXFP8 local flattened leading dimension must be divisible by 64")
            direction = getattr(local_tensor, "fsdp_forward_direction", None) or "col"
            directions = (
                ("row", "col")
                if gather_info.phase == "backward" or not gather_info.reshard_after_forward
                else (direction,)
            )
            payloads = []
            for selected in directions:
                if selected not in ("row", "col"):
                    raise ValueError("MXFP8 forward direction must be row or col")
                data, scale = getattr(local_tensor, selected + "_data"), getattr(local_tensor, selected + "_scale")
                if data is None or scale is None:
                    raise ValueError(f"missing MXFP8 {selected} data/scale for {gather_info.param_fqn}")
                payloads.extend((data, scale))
            return tuple(payloads), ("mxfp8", directions, tuple(outer_size))
        if type(local_tensor) not in (torch.Tensor, torch.nn.Parameter):
            raise ValueError("MoonEP module gather requires a dense or supported MXFP8 weight representation")
        dtype = getattr(gather_info, "param_dtype", None) or mp_policy.param_dtype
        payload = local_tensor if dtype is None else local_tensor.to(dtype)
        return (payload,), ("dense", (), tuple(outer_size))

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: torch.Tensor | None = None,
        param_name: str,
        local_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None:
        """Rebuild a logical expert parameter, preserving the stable out and gradient owner.

        Args:
            all_gather_outputs: All gathered physical payloads in the pre hook's original order.
            metadata: The pre hook's unchanged opaque metadata.
            param_dtype: Target logical compute dtype.
            out: Stable reconstructed Parameter on reuse; None on the first reconstruction.
            param_name: Selected local parameter name on this module.
            local_tensor: Actual N-D local shard for this request.
        """
        if param_name not in self.fsdp_all_gather_hook_params:
            raise ValueError("parameter was not selected for the module all-gather pair")
        representation, directions, shape = metadata
        if representation == "dense":
            value = all_gather_outputs[0].view(shape)
            if param_dtype is not None and value.dtype != param_dtype:
                value = value.to(param_dtype)
            if out is None:
                return value, (value,)
            destination = out.to_local() if isinstance(out, DTensor) else out
            with torch.no_grad(), torch.autograd._unsafe_preserve_version_counter(destination):
                destination.copy_(value)
            return None
        if representation != "mxfp8" or len(all_gather_outputs) != 2 * len(directions):
            raise ValueError("invalid expert all-gather representation or payload count")
        fields = {"row_data": None, "row_scale": None, "col_data": None, "col_scale": None}
        for index, direction in enumerate(directions):
            fields[direction + "_data"], fields[direction + "_scale"] = all_gather_outputs[2 * index : 2 * index + 2]
        if out is None:
            value = type(local_tensor)(
                shape=shape,
                dtype=param_dtype or local_tensor.dtype,
                device=all_gather_outputs[0].device,
                quantizer=local_tensor.quantizer,
                group_list=getattr(local_tensor, "group_list", None),
                fsdp_forward_direction=getattr(local_tensor, "fsdp_forward_direction", None),
                **fields,
            )
            return value, tuple(all_gather_outputs)
        destination = out.to_local() if isinstance(out, DTensor) else out
        if tuple(destination.shape) != shape:
            raise ValueError("MXFP8 out must retain the original logical parameter shape")
        for name, value in fields.items():
            setattr(destination, name, value)
        return None
