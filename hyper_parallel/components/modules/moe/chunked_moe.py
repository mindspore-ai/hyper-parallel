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
"""Explicit first-order chunk training for the canonical routed and shared experts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional.npu_grouped_swiglu_vjp import grouped_swiglu_vjp
from hyper_parallel.components.modules.moe.chunked_moe_schedule import backward_window, chunk_forward
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.modules.moe.shared_expert import SharedExpertModule
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.trainer.runtime.monitor.interface import report_statistics

_MODES = ("none", "forward", "backward", "both")
_RETURN_MODES = ("none", "shared")


def _validate_backward_options(overlap_grad, cache_bytes):
    if not isinstance(overlap_grad, bool):
        raise ValueError("chunk_overlap_grad must be a bool")
    if not isinstance(cache_bytes, int) or isinstance(cache_bytes, bool) or not 0 <= cache_bytes < 2 ** 63:
        raise ValueError("chunk_cache_bytes must be a nonnegative int64")


def validate_chunk_config(chunk_size: int | None, chunk_overlap: str, *, chunk_overlap_grad: bool = False,
                          chunk_return_overlap: str = "none", chunk_cache_bytes: int = 0) -> None:
    """Validate the opt-in training schedule.

    Args:
        chunk_size: Positive number of source tokens per block, or None to disable.
        chunk_overlap: One of none, forward, backward or both.
        chunk_overlap_grad: Wait for the output gradient only when needed by the NPU VJP.
        chunk_return_overlap: Optionally overlap the return exchanges with the shared backward.
        chunk_cache_bytes: Per-layer, per-rank limit for retaining the last received expert input.
    """
    if chunk_size is not None and (
            isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0):
        raise ValueError("chunk_size must be a positive integer or None")
    if chunk_overlap not in _MODES:
        raise ValueError("chunk_overlap must be none, forward, backward or both")
    _validate_backward_options(chunk_overlap_grad, chunk_cache_bytes)
    if chunk_return_overlap not in _RETURN_MODES:
        raise ValueError("chunk_return_overlap must be none or shared")
    if chunk_size is None and (chunk_overlap != "none" or chunk_overlap_grad
                               or chunk_return_overlap != "none" or chunk_cache_bytes):
        raise ValueError("Chunk overlap and caching require a positive chunk_size")


def _mesh(experts):
    # Quantized and MoonEP subclasses have different compute or transport contracts.
    if experts.__class__ is GroupedExpertsModule:
        return None
    if experts.__class__ is not EPGroupedExperts or experts.ep_context is None:
        raise ValueError("Chunk MoE requires ordinary local or bound EP grouped experts")
    mesh = experts.ep_context.mesh
    if list(mesh.rank_list) != dist.get_process_group_ranks(mesh.get_group()):
        raise ValueError("Chunk MoE requires matching mesh and EP process-group rank order")
    return mesh if mesh.size() > 1 else None


def _validate_peers(module, flat, scores, mesh):
    if mesh is None:
        return
    config = module.experts.config
    signature = flat.new_tensor(
        [flat.shape[0], module.chunk_size, config.num_experts, scores.shape[1], _MODES.index(module.chunk_overlap),
         int(config.routing_weight_mode == "before_fc2"), scores.element_size(),
         _RETURN_MODES.index(module.chunk_return_overlap), int(module.chunk_overlap_grad), module.chunk_cache_bytes,
         flat.shape[-1], flat.element_size()],
        dtype=torch.int64,
    )
    copies = signature.new_empty(mesh.size() * signature.numel())
    dist.all_gather_into_tensor(copies, signature, group=mesh.get_group(), async_op=True).wait()
    if not torch.equal(copies.view(mesh.size(), -1), signature.expand(mesh.size(), -1)):
        raise ValueError("Chunk MoE requires matching token counts, chunk sizes, routing and overlap across EP")


def _validate_inputs(hidden):
    if not torch.is_grad_enabled():
        raise ValueError("Chunk MoE training requires grad mode, including during the first forward")
    if isinstance(hidden, DTensor) or hidden.ndim < 2 or not hidden.numel():
        raise ValueError("Chunk MoE requires nonempty local source tokens")
    if hidden.device.type not in ("cpu", "npu") or torch.is_autocast_enabled(hidden.device.type):
        raise ValueError("Chunk MoE supports CPU reference or BF16 NPU training without autocast")
    if hidden.device.type == "npu" and hidden.dtype != torch.bfloat16:
        raise ValueError("Chunk MoE on NPU requires BF16")


def _validate_modules(module):
    validate_chunk_config(module.chunk_size, module.chunk_overlap, chunk_overlap_grad=module.chunk_overlap_grad,
                          chunk_return_overlap=module.chunk_return_overlap, chunk_cache_bytes=module.chunk_cache_bytes)
    config = module.experts.config
    if config.activation is not None or config.swiglu_limit is not None or config.activation_dtype != "input":
        raise ValueError("Chunk MoE requires unclamped input-precision routed SwiGLU")
    if module.shared_experts is not None and not isinstance(module.shared_experts, SharedExpertModule):
        raise ValueError("Chunk MoE requires a standard shared expert or no shared branch")
    if any(getattr(child, "hsdp_scheduler", None) is not None for child in module.modules() if child is not module):
        raise ValueError("Chunk MoE requires FSDP on the whole MoE or a parent, not an independent child")


def _local_weights(module, hidden, mesh):
    experts = module.experts
    shared = tuple(module.shared_experts.parameters()) if module.shared_experts is not None else ()
    weights = []
    for index, param in enumerate((experts.gate_up_proj, experts.down_proj, *shared)):
        if getattr(param, "main_grad", None) is not None:
            raise ValueError("Chunk MoE returns parameter gradients through autograd, not external main_grad")
        if isinstance(param, DTensor):
            if (index >= 2 or mesh is None or tuple(param.placements) != (Shard(0),)
                    or param.device_mesh.rank_list != mesh.rank_list):
                raise ValueError("Chunk MoE requires contiguous Shard(0) expert ownership and local shared weights")
            param = param.to_local()
        if param.device != hidden.device or param.dtype != hidden.dtype:
            raise ValueError("Chunk MoE expects compute weights with the activation dtype and device")
        weights.append(param)
    degree = mesh.size() if mesh is not None else 1
    if any(weight.shape[0] * degree != experts.config.num_experts for weight in weights[:2]):
        raise ValueError("Expert shards must evenly cover the global expert table")
    return tuple(weights)


@dataclass(frozen=True)
class _Runtime:
    experts: GroupedExpertsModule
    shared: SharedExpertModule | None
    mesh: Any
    chunk_size: int
    forward_overlap: bool
    backward_overlap: bool
    split_shared: bool
    weighted: bool
    return_mode: str
    overlap_grad: bool
    cache_bytes: int


def _buffers(parameters):
    return [
        torch.zeros_like(param, dtype=torch.float64 if param.dtype == torch.float64 else torch.float32,
                         memory_format=torch.contiguous_format) if param.requires_grad else None
        for param in parameters
    ]


def _reference_vjp(runtime, inputs, counts, weights, buffers):
    x, p, gradient = inputs
    enabled = [index for index, param in enumerate(weights) if param.requires_grad]
    with torch.enable_grad():
        x, p = x.detach().requires_grad_(), p.detach().requires_grad_()
        rows = runtime.experts.compute_experts(x, counts, *weights, p if runtime.weighted else None)
        if not runtime.weighted:
            rows = (rows * p[:, None]).to(x.dtype)
        grads = torch.autograd.grad(rows, (x, p, *(weights[i] for i in enabled)), gradient)
    for index, value in zip(enabled, grads[2:]):
        buffers[index].add_(value)
    return grads[:2]


def _shared_backward(shared, x, dy, params, buffers):
    enabled = [index for index, param in enumerate(params) if param.requires_grad]
    with torch.enable_grad():
        x = x.detach().requires_grad_()
        value = shared(x)
        if isinstance(value, tuple):
            value, bias = value
            if bias is not None:
                value = value + bias
        grads = torch.autograd.grad(value, (x, *(params[i] for i in enabled)), dy)
    for index, grad in zip(enabled, grads[1:]):
        buffers[index].add_(grad)
    return grads[0]


def _reverse(runtime, window, plan, flat, scores, dy, parameters, buffers):
    section = slice(plan.start, plan.end)
    inputs = window.inputs(plan, scores[section], dy[section], runtime.backward_overlap, runtime.overlap_grad)
    if flat.device.type == "npu":
        row_grads = grouped_swiglu_vjp(*inputs, *parameters[:2], plan.counts, *buffers[:2])
    else:
        row_grads = _reference_vjp(runtime, inputs, plan.counts, parameters[:2], buffers[:2])
    del inputs
    restored = None
    if runtime.return_mode == "shared":
        window.launch_return(plan, *row_grads)
    else:
        restored = window.restore(plan, *row_grads)
    del row_grads
    shared_dx = None
    if runtime.shared is not None:
        shared_dx = _shared_backward(runtime.shared, flat[section], dy[section], parameters[2:], buffers[2:])
    dx, dp = window.finish_return(plan) if restored is None else restored
    if shared_dx is not None:
        dx.add_(shared_dx)
    return dx, dp


class _ChunkedMoE(torch.autograd.Function):
    """Consume one original route plan per block and return dp to the model-owned gate."""

    @staticmethod
    def forward(ctx: Any, runtime: _Runtime, hidden: torch.Tensor, ids: torch.Tensor,
                scores: torch.Tensor, *parameters: torch.Tensor) -> torch.Tensor:
        """Run the selected schedule without keeping routed or shared inner activations.

        Args:
            ctx: Per-invocation autograd context.
            runtime: Captured schedule and module resources.
            hidden: Local source input.
            ids: Original top-k expert indices.
            scores: Original differentiable top-k probabilities.
            *parameters: Local packed expert projections and shared parameters.

        Returns:
            Combined output in source shape.
        """
        ctx.runtime, ctx.consumed = runtime, False
        flat = hidden.reshape(-1, hidden.shape[-1])
        output, ctx.plans = chunk_forward(runtime, flat, ids, scores, parameters[:2])
        last = ctx.plans[-1]
        ctx.save_for_backward(hidden, scores, last.cached_input, *parameters)
        last.cached_input = None
        return output.reshape_as(hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, cotangent: torch.Tensor) -> tuple:
        """Consume all plans in reverse, including shared and routed parameter gradients.

        Args:
            ctx: Context holding the input, probabilities and unconsumed plans.
            cotangent: Gradient in original local token order.

        Returns:
            Input, score and parameter gradients with None for non-differentiable arguments.
        """
        if ctx.consumed:
            raise RuntimeError("Chunk MoE plans support one backward per forward")
        ctx.consumed = True
        hidden, scores, cached, *parameters = ctx.saved_tensors
        if cached is not None:
            ctx.plans[-1].cached_input = cached
            del cached
            # The first reverse visit is the only consumer. Release the saved
            # reference early when autograd does not need to retain the graph.
            ctx.maybe_clear_saved_tensors()
        flat = hidden.reshape(-1, hidden.shape[-1])
        dy = cotangent.reshape_as(flat)
        dx = torch.empty_like(flat) if ctx.needs_input_grad[1] else None
        dp = torch.empty_like(scores) if ctx.needs_input_grad[3] else None
        buffers = _buffers(parameters)
        with backward_window(flat, ctx.plans, ctx.runtime.mesh, scores.shape[1]) as window:
            while ctx.plans:
                plan = ctx.plans.pop()
                gx, gp = _reverse(ctx.runtime, window, plan, flat, scores, dy, parameters, buffers)
                if dx is not None:
                    dx[plan.start:plan.end].copy_(gx)
                if dp is not None:
                    dp[plan.start:plan.end].copy_(gp)
                del plan, gx, gp
        gradients = [value.to(param.dtype) if value is not None else None for value, param in zip(buffers, parameters)]
        return None, dx.reshape_as(hidden) if dx is not None else None, None, dp, *gradients


def chunked_moe(module: torch.nn.Module, hidden: torch.Tensor, ids: torch.Tensor,
                scores: torch.Tensor) -> torch.Tensor:
    """Execute already routed chunks, preserving the original gate and auxiliary graph.

    Args:
        module: Common or DeepSeek-V3 MoE with canonical grouped and shared experts.
        hidden: Local unexpanded input [...,H].
        ids: Model-selected [N,K] expert indices.
        scores: Corresponding [N,K] route weights, including any auxiliary gradients.

    Returns:
        Output in the original shape. Each invocation supports one first-order backward.
    """
    _validate_modules(module)
    _validate_inputs(hidden)
    mesh = _mesh(module.experts)
    flat = module.experts.validate_and_flatten_inputs(hidden, ids, scores)
    _validate_peers(module, flat, scores, mesh)
    parameters = _local_weights(module, hidden, mesh)
    forward = module.chunk_overlap in ("forward", "both")
    split = forward and mesh is not None and module.experts.ep_context.overlap_shared_expert
    runtime = _Runtime(module.experts, module.shared_experts, mesh, module.chunk_size, forward,
                       module.chunk_overlap in ("backward", "both"), split,
                       module.experts.config.routing_weight_mode == "before_fc2", module.chunk_return_overlap,
                       module.chunk_overlap_grad and mesh is not None and flat.device.type == "npu",
                       module.chunk_cache_bytes)
    report_statistics("expert_routes", module.experts, indices=ids, attempted=ids.numel())
    return _ChunkedMoE.apply(runtime, hidden, ids, scores, *parameters)
