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

"""First-order native output projection with privately owned logits storage.

The complete projection and its native autograd graph are retained. Only the
FP32 CE workspace is chunked. Backward overwrites the private BF16/FP32 logits
with their gradient and invokes one native projection backward, preserving the
head reduction order without exposing a mutable logits tensor to callers.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional
from hyper_parallel.components.functional.native_rounding import write_ce_gradient

__all__ = ["NativeProjectionCausalLMLoss", "native_projection_cross_entropy"]


def _validate_options(chunk_size: int, ignore_index: int) -> None:
    """Validate non-tensor options before allocating a projection."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive token count")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ValueError("ignore_index must be an integer")


def _validate_tensors(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> None:
    """Reject incompatible local projection inputs at the component boundary."""
    if hidden.dim() != 3 or targets.dim() != 2 or hidden.shape[:2] != targets.shape:
        raise ValueError("targets must match hidden batch and sequence dimensions")
    if weight.dim() != 2 or weight.shape[1] != hidden.shape[-1]:
        raise ValueError("head weight must have vocabulary and matching hidden dimensions")
    if hidden.numel() == 0 or weight.shape[0] == 0:
        raise ValueError("projection dimensions must be nonempty")
    if not hidden.is_floating_point() or hidden.dtype != weight.dtype:
        raise TypeError("hidden and weight must have the same floating dtype")
    if targets.dtype != torch.long:
        raise TypeError("targets must have dtype torch.long")
    if not hidden.device == weight.device == targets.device:
        raise ValueError("hidden, weight and targets must share a device")


class _NativeProjectionMean(torch.autograd.Function):
    """Own projection storage and consume it in one first-order backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        denominator: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        ce_backward: str,
    ) -> torch.Tensor:
        """Build an isolated native head graph without retaining FP32 CE rows.

        Args:
            ctx: Autograd context retaining the required source tensors.
            hidden: Input hidden activations.
            weight: Read-only source projection or normalization weight.
            targets: Aligned target token indices with ignored positions.
            denominator: Nonignored token normalization count.
            chunk_size: Maximum rows in each temporary loss workspace.
            ignore_index: Target index excluded from the loss.
            ce_backward: Explicit native or optional fused loss-gradient backend."""
        with torch.enable_grad():
            hidden_leaf = hidden.detach().requires_grad_(True)
            weight_leaf = weight.detach().requires_grad_(True)
            projection = functional.linear(hidden_leaf, weight_leaf)
        source = projection.detach().reshape(-1, projection.shape[-1])
        labels = targets.reshape(-1)
        loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, labels.numel(), chunk_size):
            loss.add_(
                functional.cross_entropy(
                    source[start : start + chunk_size].float(),
                    labels[start : start + chunk_size],
                    ignore_index=ignore_index,
                    reduction="sum",
                )
            )
        # The projection is internal to this Function; no caller can retain or
        # consume its pre-backward values. Caller inputs remain read-only.
        ctx.projection = projection
        ctx.hidden_leaf = hidden_leaf
        ctx.weight_leaf = weight_leaf
        ctx.save_for_backward(labels, denominator)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.consumed = False
        ctx.ce_backward = ce_backward
        return loss / denominator

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Reuse private storage, then run one complete native head backward.

        Args:
            ctx: Autograd context retaining the required source tensors.
            upstream: Incoming scalar loss gradient."""
        if ctx.consumed:
            raise RuntimeError("native projection loss permits one backward per forward")
        labels, denominator = ctx.saved_tensors
        source = ctx.projection.detach().reshape(-1, ctx.projection.shape[-1])
        scale = upstream.float() / denominator
        use_fused = ctx.ce_backward == "npu_triton" and source.device.type == "npu" and source.dtype == torch.bfloat16
        scale_buffer = scale.expand(32).contiguous() if use_fused else None
        for start in range(0, labels.numel(), ctx.chunk_size):
            stop = start + ctx.chunk_size
            values = source[start:stop].float()
            log_probs = torch.ops.aten._log_softmax.default(values, 1, False)
            chunk_labels = labels[start:stop]
            if use_fused:
                write_ce_gradient(log_probs, chunk_labels, scale_buffer, source[start:stop], ctx.ignore_index)
            else:
                total_weight = chunk_labels.ne(ctx.ignore_index).sum().to(values.dtype)
                nll_gradient = torch.ops.aten.nll_loss_backward.default(
                    scale, log_probs, chunk_labels, None, 2, ctx.ignore_index, total_weight
                )
                derivative = torch.ops.aten._log_softmax_backward_data.default(nll_gradient, log_probs, 1, values.dtype)
                source[start:stop].copy_(derivative)
                del nll_gradient, derivative
            del values, log_probs
        with torch.enable_grad():
            hidden_gradient, weight_gradient = torch.autograd.grad(
                ctx.projection, (ctx.hidden_leaf, ctx.weight_leaf), grad_outputs=source.reshape(ctx.projection.shape)
            )
        ctx.consumed = True
        del ctx.projection, ctx.hidden_leaf, ctx.weight_leaf
        return hidden_gradient, weight_gradient, None, None, None, None, None


def native_projection_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 256,
    ignore_index: int = -100,
    num_items_in_batch: torch.Tensor | int | None = None,
    ce_backward: str = "native",
) -> torch.Tensor:
    """Return FP32 token-mean CE through one complete native output projection.

    Args:
        hidden: Local hidden states with shape ``[B, S, H]``.
        weight: Bias-free full-vocabulary head weight with shape ``[V, H]``.
        targets: Already aligned targets with shape ``[B, S]``.
        chunk_size: Maximum token rows in each temporary FP32 CE workspace.
        ignore_index: Target value excluded from the objective.
        num_items_in_batch: Optional constant scalar normalization count.
        ce_backward: Native native framework or opt-in exact NPU BF16 Triton writeback.
            CPU and FP32 validation retain the native native framework path.

    Returns:
        Scalar FP32 loss. Only one first-order backward is supported per forward.
        Full logits are private and never returned. Ignored-only inputs preserve
        native HF NaN loss and zero gradients."""
    _validate_options(chunk_size, ignore_index)
    if ce_backward not in ("native", "npu_triton"):
        raise ValueError("ce_backward must be native or npu_triton")
    _validate_tensors(hidden, weight, targets)
    denominator = (
        targets.ne(ignore_index).sum()
        if num_items_in_batch is None
        else torch.as_tensor(num_items_in_batch, device=hidden.device)
    )
    if denominator.numel() != 1 or denominator.requires_grad:
        raise ValueError("normalization count must be a constant scalar")
    return _NativeProjectionMean.apply(hidden, weight, targets, denominator, chunk_size, ignore_index, ce_backward)


class NativeProjectionCausalLMLoss(nn.Module):
    """Select a model-owned loss-only forward with native head reductions.

    Training returns loss without logits; inference retains the original model
    forward. This optional first-order component requires TP1/CP1/PP1 and no
    loss parallelism. A model family must explicitly provide its binding.
    """

    def __init__(self, chunk_size: int = 256, ce_backward: str = "native") -> None:
        """Configure the maximum number of temporary FP32 CE token rows."""
        super().__init__()
        _validate_options(chunk_size, -100)
        if ce_backward not in ("native", "npu_triton"):
            raise ValueError("ce_backward must be native or npu_triton")
        self.chunk_size = chunk_size
        self.ce_backward = ce_backward

    def bind_model(self, model: nn.Module, distributed_setup: Any = None) -> None:
        """Bind only through the selected model family's declared loss provider.

        Args:
            model: Complete source model whose parameter ownership is preserved.
            distributed_setup: Optional distributed topology used to validate supported layouts."""
        mesh = getattr(distributed_setup, "mesh_context", None)
        if any(int(getattr(mesh, axis, 1)) != 1 for axis in ("tp_size", "cp_size", "pp_size")):
            raise NotImplementedError("native projection loss requires TP1, CP1 and PP1")
        if bool(getattr(mesh, "loss_parallel", False)):
            raise NotImplementedError("native projection loss does not support loss parallel")
        # Loss providers import this component; defer registry lookup to avoid
        # the provider/component discovery cycle, as in ChunkedCausalLMLoss.
        from hyper_parallel.models.registry import get_model_adapter  # pylint: disable=C0415

        adapter = get_model_adapter(getattr(model.config, "model_type", ""))
        if adapter is None:
            architectures = getattr(model.config, "architectures", None) or ()
            adapter = get_model_adapter(architectures[0]) if architectures else None
        provider = None if adapter is None else adapter.loss
        loss_adapter = provider() if provider is not None else None
        binder = getattr(loss_adapter, "bind_native_projection_loss", None)
        if not callable(binder):
            raise ValueError("model family must declare bind_native_projection_loss")
        binder(model, self)

    def projection_loss(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        shift_labels: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | int | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Preserve HF target alignment and normalization without changing inputs.

        Args:
            hidden: Input hidden activations.
            weight: Read-only source projection or normalization weight.
            labels: Aligned target token indices with ignored positions.
            shift_labels: Shift labels supplied by the caller.
            num_items_in_batch: Num items in batch supplied by the caller.
            ignore_index: Target index excluded from the loss."""
        targets = shift_labels
        if targets is None:
            targets = functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        return native_projection_cross_entropy(
            hidden,
            weight,
            targets.to(hidden.device),
            self.chunk_size,
            ignore_index,
            num_items_in_batch,
            self.ce_backward,
        )

    def forward(self, *, model_output: Any, labels: torch.Tensor | None) -> torch.Tensor:
        """Return the model-owned FP32 loss through the ordinary Trainer API."""
        del labels
        return model_output.loss
