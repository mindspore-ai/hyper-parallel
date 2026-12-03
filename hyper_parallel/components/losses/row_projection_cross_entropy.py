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

"""Optional row-bounded native NPU output projection and cross entropy."""
from __future__ import annotations
from typing import Any
import torch
from torch.nn import functional
from torch.autograd.function import once_differentiable
from hyper_parallel.components.functional.native_rounding import write_ce_gradient
from hyper_parallel.components.losses.native_projection_cross_entropy import (
    NativeProjectionCausalLMLoss,
    native_projection_cross_entropy,
    _validate_tensors,
    _validate_options,
)


class _RowProjectionMean(torch.autograd.Function):
    """Retain source activations and reconstruct bounded private logits."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        denominator: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        """Project rows with bounded private logits, retaining source tensors only.

        Args:
            ctx: Autograd context retaining source tensors.
            hidden: Decoder activations.
            weight: Read-only projection weight.
            targets: Aligned token targets.
            denominator: Global token normalization count.
            chunk_size: Maximum projection rows.
            ignore_index: Excluded target value.
        """
        flat = hidden.reshape(-1, hidden.shape[-1])
        labels = targets.reshape(-1)
        loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, labels.numel(), chunk_size):
            logits = functional.linear(flat[start : start + chunk_size], weight)
            for offset in range(0, logits.shape[0], 256):
                stop = min(offset + 256, logits.shape[0])
                loss.add_(
                    functional.cross_entropy(
                        logits[offset:stop].float(),
                        labels[start + offset : start + stop],
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                )
            del logits
        ctx.save_for_backward(hidden, weight, labels, denominator)
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        return loss / denominator

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Preserve native hidden GEMMs and accumulate head gradients in FP32.

        Args:
            ctx: Autograd context retaining source tensors.
            upstream: Incoming scalar loss gradient.
        """
        hidden, weight, labels, denominator = ctx.saved_tensors
        flat = hidden.reshape(-1, hidden.shape[-1])
        hidden_grad = torch.empty_like(flat)
        weight_grad = torch.zeros((1, weight.shape[1], weight.shape[0]), device=weight.device, dtype=torch.float32)
        scale = (upstream.float() / denominator).expand(32).contiguous()
        group_counts = {}
        for start in range(0, labels.numel(), ctx.chunk_size):
            stop = min(start + ctx.chunk_size, labels.numel())
            h = flat[start:stop]
            source = functional.linear(h, weight)
            for offset in range(0, source.shape[0], 256):
                end = min(offset + 256, source.shape[0])
                destination = source[offset:end]
                log_probs = torch.ops.aten._log_softmax.default(destination.float(), 1, False)
                write_ce_gradient(log_probs, labels[start + offset : start + end], scale, destination, ctx.ignore_index)
                del destination, log_probs
            hidden_grad[start:stop].copy_(source @ weight)
            count = stop - start
            if count not in group_counts:
                group_counts[count] = torch.tensor([count], device=weight.device, dtype=torch.int64)
            torch.ops.npu.npu_grouped_matmul_add_(
                weight_grad,
                h,
                source,
                group_counts[count],
                transpose_x=True,
                transpose_weight=False,
                group_type=2,
                group_list_type=0,
            )
            del h, source
        return hidden_grad.reshape(hidden.shape), weight_grad[0].T.to(weight.dtype), None, None, None, None


class RowProjectionCausalLMLoss(NativeProjectionCausalLMLoss):
    """Bound NPU BF16 logits by rows, retaining native hidden-gradient GEMMs.

    Head weight gradients accumulate in FP32 across groups and can differ from
    the full projection's reduction order. This option requires trajectory
    validation; it never claims bitwise parameter-gradient equivalence.
    """

    def __init__(self, chunk_size: int = 12288) -> None:
        """Configure the maximum rows in one private BF16 projection.

        Args:
            chunk_size: Positive number of projection token rows.
        """
        super().__init__(chunk_size=chunk_size, ce_backward="npu_triton")

    def projection_loss(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        shift_labels: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | int | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Apply the same HF label shift and global token normalization.

        Args:
            hidden: Source decoder activations.
            weight: Read-only output head weight.
            labels: Unshifted target labels.
            shift_labels: Optional already aligned targets.
            num_items_in_batch: Optional external token count.
            ignore_index: Excluded target value.
        """
        targets = shift_labels
        if targets is None:
            targets = functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        targets = targets.to(hidden.device)
        _validate_tensors(hidden, weight, targets)
        _validate_options(self.chunk_size, ignore_index)
        if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
            return native_projection_cross_entropy(hidden, weight, targets, 256, ignore_index, num_items_in_batch)
        denominator = (
            targets.ne(ignore_index).sum()
            if num_items_in_batch is None
            else torch.as_tensor(num_items_in_batch, device=hidden.device)
        )
        if denominator.numel() != 1 or denominator.requires_grad:
            raise ValueError("normalization count must be a constant scalar")
        return _RowProjectionMean.apply(hidden, weight, targets, denominator, self.chunk_size, ignore_index)
