# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
"""EP stage declarations and delegation; the default member owns all expert mathematics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
    match_grouped_experts_inputs,
)
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.trainer.runtime.monitor.interface import report_statistics


def validate_ep_layout(
    *, module: GroupedExpertsModule, sharding: ModuleShardingSpec, context: FamilyShardingContext,
) -> None:
    """Validate the final canonical expert boundary, rather than a model's source layout.

    Source adapters must convert names, shapes and mathematics before this point.
    Dense TP is allowed; each EP owner keeps complete experts (ETP=1).
    """
    if set(sharding.params) != {"gate_up_proj", "down_proj"}:
        raise ValueError("EP experts require complete canonical expert ownership")
    if any(axes != {"ep": Shard(0)} for axes in sharding.params.values()):
        raise ValueError("TP-extend-EP requires only contiguous expert Shard(0), without expert TP sharding")
    config = module.config
    expected = {"gate_up_proj": (config.num_experts, 2 * config.intermediate_size, config.hidden_size),
                "down_proj": (config.num_experts, config.hidden_size, config.intermediate_size)}
    if any(tuple(module.get_parameter(name).shape) != shape for name, shape in expected.items()):
        raise ValueError("TP-extend-EP requires complete canonical expert matrices")
    if module.config.num_experts % context.axis_sizes["ep"]:
        raise ValueError("EP size must divide the global expert count")


class _RouteSlots(torch.autograd.Function):
    """Return the exact inverse permutation consumed by the HP unpermutation backward."""

    @staticmethod
    def forward(ctx, x, ids, num_experts, kernels):
        ctx.kernels = kernels
        ctx.top_k = ids.shape[-1]
        states, inv, counts, _ = kernels.npu_moe_init_routing_v2(
            x.contiguous(),
            ids.int().contiguous(),
            active_num=ids.numel(),
            expert_num=num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=[0, num_experts],
            row_idx_type=0,
        )
        ctx.save_for_backward(inv)
        ctx.rows = x.shape[0]
        return states, inv, counts

    @staticmethod
    def backward(ctx, dy, _dindex, _dcount):
        (inv,) = ctx.saved_tensors
        return ctx.kernels.npu_moe_token_permute_grad_v2(
            dy.contiguous(), inv, ctx.rows, dy.dtype, ctx.top_k,
        ), None, None, None


def _gmm(kernels, x, weight, ends):
    """Compute expert projections and input gradients with cumulative offsets."""
    return kernels.npu_grouped_matmul(
        x=[x], weight=[weight], bias=[], group_list=ends, split_item=3, group_type=0, group_list_type=0
    )[0]


def _dw(kernels, dy, x, ends):
    """Produce a contiguous weight gradient while unweighted input slot gradients travel."""
    return kernels.npu_grouped_matmul(
        x=[dy.T], weight=[x], bias=[], group_list=ends, split_item=2, group_type=2, group_list_type=0
    )[0]


def _transfer(x, send, receive, group, asynchronous=False):
    result = x.new_empty(sum(receive), x.shape[-1])
    work = dist.all_to_all_single(
        result, x, output_split_sizes=receive, input_split_sizes=send, group=group, async_op=asynchronous
    )
    return result, work


def _restore(kernels, values, inverse):
    """Each local slot has exactly one peer-major destination."""
    return kernels.npu_moe_token_permute_grad_v2(values.contiguous(), inverse, values.size(0), values.dtype, 1)


class _OverlappedExperts(torch.autograd.Function):
    """Dispatch, apply two grouped projections and restore source slots without weighting."""

    @staticmethod
    def forward(ctx, src, counts, gate, down, ep, kernels):
        bins, send, recv = ep._exchange_counts(counts, False)
        group = ep.mesh.get_group()
        ctx.transport = group, send, recv
        ctx.kernels = kernels
        received, _ = _transfer(src, send, recv, group)
        if received.shape[0] == 0:
            ctx.save_for_backward(gate, down)
            return _transfer(received, recv, send, group)[0]
        x, _, order, local = kernels.npu_moe_re_routing(
            received, bins.contiguous(), expert_token_num_type=1, idx_type=0
        )
        ends = local.cumsum(0, dtype=torch.int64)
        raw = _gmm(kernels, x, gate.transpose(-1, -2), ends)
        mid = kernels.npu_swiglu(raw, dim=-1)
        values = _gmm(kernels, mid, down.transpose(-1, -2), ends)
        inv = order.float().argsort().int()
        ctx.save_for_backward(gate, down, x, ends, raw, mid, order, inv)
        return _transfer(_restore(kernels, values, inv), recv, send, group)[0]

    @staticmethod
    def backward(ctx, dy):
        kernels = ctx.kernels
        group, send, recv = ctx.transport
        grad, _ = _transfer(dy.contiguous(), send, recv, group)
        saved = ctx.saved_tensors
        gate, down = saved[:2]
        if grad.shape[0] == 0:
            grad_input = grad
        else:
            x, ends, raw, mid, order, inv = saved[2:]
            dvalues = grad.index_select(0, order.long())
            dmid = _gmm(kernels, dvalues, down, ends)
            draw = kernels.npu_swiglu_backward(dmid, raw, dim=-1)
            grad_input = _restore(kernels, _gmm(kernels, draw, gate, ends), inv)
        dx, work = _transfer(grad_input, recv, send, group, asynchronous=True)
        try:
            if grad.shape[0]:
                ddown = _dw(kernels, dvalues, mid, ends)
                dgate = _dw(kernels, draw, x, ends)
            else:
                ddown, dgate = torch.zeros_like(down), torch.zeros_like(gate)
        finally:
            work.wait()
        return dx, None, dgate, ddown, None, None


class EPGroupedExperts(GroupedExpertsModule):
    """Reuse the default algorithm and override only transport/binding stages."""

    def __init__(
        self, *, config: GroupedExpertsConfig | None = None, module: nn.Module | None = None,
        module_fqn: str = "", context: Mapping[str, Any] | None = None,
        overlap_shared_expert: bool = True, exchange_expert_counts: bool = False,
        activation_dtype: str = "input", swiglu_limit: float | None = None,
    ) -> None:
        """Construct canonical parameters without acquiring communication resources.

        Args:
            config: Canonical global algorithm configuration, exclusive with module.
            module: Canonical member or packed expert source, exclusive with config.
            module_fqn: Source module path used in diagnostics.
            context: Job facts and source/ancestor configuration.
            overlap_shared_expert: Enable context-owned shared FC1/FC2 scheduling.
            exchange_expert_counts: Reconstruct sorted slots from counts.
            activation_dtype: SwiGLU precision when adopting a packed source without a canonical config.
            swiglu_limit: Clamp override when adopting a packed source without a canonical config.
        """
        super().__init__(config=config, module=module, module_fqn=module_fqn, context=context,
                         activation_dtype=activation_dtype, swiglu_limit=swiglu_limit)
        self.ep_context: EPContext | None = None
        self.overlap_shared_expert = overlap_shared_expert
        self.exchange_expert_counts = exchange_expert_counts
        self._backward_overlap = False

    def enable_backward_overlap(self) -> None:
        """Overlap input-gradient all-to-all with SwiGLU weight gradients on Ascend."""
        if (self.ep_context is None or not self.ep_context.exchange_expert_counts
                or self.config.routing_weight_mode != "output" or self.config.activation is not None
                or self.config.activation_dtype != "input" or self.config.swiglu_limit is not None):
            raise ValueError("EP backward overlap needs count exchange and output-weighted, unclamped SwiGLU")
        self._backward_overlap = True

    def forward(
        self, hidden_states: Tensor, topk_ids: Tensor | None = None, topk_weights: Tensor | None = None,
        **kwargs: Tensor,
    ) -> Tensor:
        """Use the native routed expert path unless the bound EP context enables overlap."""
        if not self._backward_overlap:
            return super().forward(hidden_states, topk_ids, topk_weights, **kwargs)
        # Only the opt-in Ascend implementation depends on the NPU extension.
        import torch_npu as kernels

        ids, probs = match_grouped_experts_inputs(topk_ids, topk_weights, kwargs)
        x = self.validate_and_flatten_inputs(hidden_states, ids, probs)
        if x.dtype != torch.bfloat16 or x.device.type != "npu":
            raise ValueError("EP backward overlap requires BF16 NPU activations")
        report_statistics("expert_routes", self, indices=ids, attempted=ids.numel())
        gate, down = self.gate_up_proj, self.down_proj
        gate = gate.to_local() if hasattr(gate, "to_local") else gate
        down = down.to_local() if hasattr(down, "to_local") else down
        src, pos, counts = _RouteSlots.apply(x, ids, self.config.num_experts, kernels)
        slots = _OverlappedExperts.apply(src, counts, gate, down, self.ep_context, kernels)
        return kernels.npu_moe_token_unpermute(slots, pos, probs.contiguous()).view_as(hidden_states)

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the common binder's EP context, rejecting missing or conflicting resources.

        Args:
            binding: Job-owned EP resources with matching global expert ownership.
        """
        # MoonEP subclasses EPContext but its dispatch consumes a different plan protocol.
        if binding.ep_context.__class__ is not EPContext or binding.ep_context.num_experts != self.config.num_experts:
            raise ValueError("binding requires an EP context with the same global expert count")
        if self.ep_context is not None and self.ep_context is not binding.ep_context:
            raise ValueError("EP experts already have a different communication owner")
        self.ep_context = binding.ep_context

    def dispatch(
        self, hidden_states: Tensor, expert_ids: Tensor, tokens_per_expert: Tensor,
        routing_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, list[int], list[int], Tensor]:
        """Send locally prepared slots through the borrowed EP context.

        Args:
            hidden_states: Source expert-major activations [S,H].
            expert_ids: Global expert IDs [S], sorted in ascending order.
            tokens_per_expert: Source counts [E]; EP recomputes counts from the transported IDs.
            routing_weights: Optional differentiable before_fc2 probabilities [S].

        Returns:
            Owner-local hidden/counts/weights, this call's split lists and received-row inverse mapping.
        """
        del tokens_per_expert
        if self.ep_context is None:
            raise RuntimeError("bind_parallel must run before EP dispatch")
        return self.ep_context.dispatch(hidden_states, expert_ids, routing_weights)

    def combine(
        self, values: Tensor, send_splits: list[int] | None, recv_splits: list[int] | None, recv_inverse: Tensor | None,
    ) -> Tensor:
        """Return slots using this call's explicit inverse-transport arguments.

        Args:
            values: Owner-local expert outputs in expert-major order.
            send_splits: Per-peer source send sizes from dispatch.
            recv_splits: Per-peer source receive sizes from dispatch.
            recv_inverse: Mapping from peer-major rows to local expert-major rows [R].

        Returns:
            Source expert-major outputs [S,H], before token unpermutation.
        """
        if self.ep_context is None or send_splits is None or recv_splits is None or recv_inverse is None:
            raise RuntimeError("EP combine requires a bound context and this call's transport arguments")
        return self.ep_context.combine(values, send_splits, recv_splits, recv_inverse)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Describe transport signatures and ownership without allocating runtime resources.

        Returns:
            An EP protocol declaration. The binder validates the class methods and
            layout, constructs a context on the job's EP mesh, then calls bind_parallel.
        """
        return ParallelModuleSpec(
            protocol="grouped_experts.slots.ep",
            binding_kind="ep",
            stages={
                "dispatch": ("hidden_states", "expert_ids", "tokens_per_expert", "routing_weights"),
                "combine": ("values", "send_splits", "recv_splits", "recv_inverse"),
            },
            validate=validate_ep_layout,
            options={"num_experts": self.config.num_experts, "overlap_shared_expert": self.overlap_shared_expert,
                     "exchange_expert_counts": self.exchange_expert_counts},
        )
