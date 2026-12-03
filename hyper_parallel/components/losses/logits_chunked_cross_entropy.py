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


"""Optional FP32 cross-entropy chunking with one native output-projection backward.

Unlike chunking the linear projection, this first-order loss retains the model's
full BF16 logits and returns one full logits gradient. The native head weight
and hidden-state gradient reductions therefore remain unchanged.
"""

from __future__ import annotations
from typing import Any

__all__ = ["LogitsChunkedCausalLMLoss"]

import torch
from torch import nn
from torch.nn import functional
from torch.autograd.function import once_differentiable


class _ChunkedLogitsMean(torch.autograd.Function):
    """Recompute FP32 row losses while returning one full logits gradient."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        targets: torch.Tensor,
        denominator: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        """Keep BF16 source logits and release temporary FP32 softmax rows.

        Args:
            ctx: Autograd context retaining the required source tensors.
            logits: Logits supplied by the caller.
            targets: Aligned target token indices with ignored positions.
            denominator: Nonignored token normalization count.
            chunk_size: Maximum rows in each temporary loss workspace.
            ignore_index: Target index excluded from the loss."""
        source = logits.reshape(-1, logits.shape[-1])
        labels = targets.reshape(-1)
        ctx.save_for_backward(source, labels, denominator)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.input_shape = logits.shape
        loss = torch.zeros((), dtype=torch.float32, device=logits.device)
        for start in range(0, source.shape[0], chunk_size):
            loss.add_(
                functional.cross_entropy(
                    source[start : start + chunk_size].float(),
                    labels[start : start + chunk_size],
                    reduction="sum",
                    ignore_index=ignore_index,
                )
            )
        return loss / denominator

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Scale FP32 CE gradients before the native BF16 logits cast.

        Args:
            ctx: Autograd context retaining the required source tensors.
            upstream: Incoming scalar loss gradient."""
        source, targets, denominator = ctx.saved_tensors
        gradient = torch.empty_like(source)
        scale = upstream.float() / denominator
        for start in range(0, source.shape[0], ctx.chunk_size):
            stop = start + ctx.chunk_size
            with torch.enable_grad():
                values = source[start:stop].detach().float().requires_grad_(True)
                loss = functional.cross_entropy(
                    values, targets[start:stop], reduction="sum", ignore_index=ctx.ignore_index
                )
                (derivative,) = torch.autograd.grad(loss, values, grad_outputs=scale)
            gradient[start:stop].copy_(derivative)
        return gradient.reshape(ctx.input_shape), None, None, None, None


class LogitsChunkedCausalLMLoss(nn.Module):
    """Bind optional CE-only chunking without modifying model input protocols."""

    def __init__(self, chunk_size: int = 4096) -> None:
        """Set the maximum number of token rows per FP32 CE workspace.

        Args:
            chunk_size: Positive maximum token count in each temporary workspace.
        """
        super().__init__()
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive token count")
        self.chunk_size = chunk_size

    def bind_model(self, model: nn.Module, distributed_setup: Any = None) -> None:
        """Use the public HF loss setter and preserve all model parameters.

        Args:
            model: Complete source model whose parameter ownership is preserved.
            distributed_setup: Optional distributed topology used to validate supported layouts."""
        mesh = getattr(distributed_setup, "mesh_context", None)
        if any(int(getattr(mesh, axis, 1)) != 1 for axis in ("tp_size", "cp_size", "pp_size")):
            raise NotImplementedError("CE-only chunking currently requires TP1, CP1 and PP1")
        if bool(getattr(mesh, "loss_parallel", False)):
            raise NotImplementedError("CE-only chunking does not support loss parallel")
        if not callable(getattr(model, "loss_function", None)):
            raise TypeError("CE-only chunking requires the public HF loss_function contract")
        model.loss_function = self.causal_loss

    def causal_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor | None,
        vocab_size: int,
        num_items_in_batch: torch.Tensor | None = None,
        ignore_index: int = -100,
        shift_labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Follow HF target shifting and FP32 normalization exactly once.

        Args:
            logits: Logits supplied by the caller.
            labels: Aligned target token indices with ignored positions.
            vocab_size: Vocab size supplied by the caller.
            num_items_in_batch: Num items in batch supplied by the caller.
            ignore_index: Target index excluded from the loss.
            shift_labels: Shift labels supplied by the caller."""
        del kwargs
        if logits.shape[-1] != vocab_size:
            raise ValueError("logits vocabulary must match vocab_size")
        if shift_labels is None:
            if labels is None:
                raise ValueError("labels or pre-shifted targets are required")
            shift_labels = functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        targets = shift_labels.to(logits.device)
        if targets.numel() != logits.numel() // vocab_size:
            raise ValueError("targets must match every logits token position")
        denominator = (
            targets.ne(ignore_index).sum()
            if num_items_in_batch is None
            else torch.as_tensor(num_items_in_batch, device=logits.device)
        )
        return _ChunkedLogitsMean.apply(logits, targets, denominator, self.chunk_size, ignore_index)

    def forward(self, *, model_output: Any, labels: torch.Tensor | None) -> torch.Tensor:
        """Return the native model output loss through the ordinary Trainer API."""
        del labels  # Labels were already consumed by the model loss function.
        return model_output.loss
