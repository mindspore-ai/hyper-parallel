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
"""BF16 Cut Cross Entropy (CCE) with optional projection retention on Ascend 910B."""

from pathlib import Path
from sysconfig import get_config_var
from typing import Any

import torch
import torch_npu  # noqa: F401  Register the device before the dispatcher extension.
from torch.autograd.function import once_differentiable

__all__ = ["cut_cross_entropy", "linear_cross_entropy"]

torch.ops.load_library(str(Path(__file__).with_name("_ops" + get_config_var("EXT_SUFFIX"))))


def _stripe_width(hidden: int) -> int:
    """Select an aligned weight slab for the 910B Cube groups."""
    if 2 * hidden * 5120 >= 5 * (192 << 20) // 4:
        return 2560
    return 3840 if 3840 <= hidden < 5120 else 5120


class _CutCrossEntropy(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Save validated labels and row statistics for one first-order backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int,
        cache_bytes: int,
        store_logits: bool,
    ) -> torch.Tensor:
        """Compute a summed loss and retain at most the requested projection cache.

        Args:
            ctx: Autograd context.
            hidden: Local BF16 hidden states.
            weight: Full BF16 vocabulary projection.
            labels: Aligned int64 labels.
            ignore_index: Label excluded from the loss.
            cache_bytes: Per-call budget for saved projection slabs.
            store_logits: Whether to retain every projected tile.
        """
        stripe = _stripe_width(hidden.size(-1))
        loss, maxima, sums, indices, saved = torch.ops.ascendc_cce._bounded_forward(
            hidden, weight, labels, ignore_index, stripe, cache_bytes,
            check_targets=True, compact=True, store_logits=store_logits,
            extended_grid=True, optimize_gemm=True, stage_weights=False,
        )
        row_map = indices if indices.numel() else None
        cache = saved if saved.numel() else None
        ctx.save_for_backward(hidden, weight, labels, maxima, sums, row_map, cache)
        ctx.ignore_index = ignore_index
        ctx.stripe = stripe
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Recompute unsaved vocabulary slabs and apply the upstream scalar.

        Args:
            ctx: Context saved by forward.
            upstream: Scalar gradient of the summed loss.
        """
        hidden, weight, labels, maxima, sums, row_map, cache = ctx.saved_tensors
        dx, dw = torch.ops.ascendc_cce.cce_grad(
            hidden, weight, labels, maxima, sums, upstream, ctx.ignore_index, ctx.stripe,
            check_targets=False, row_map=row_map, projection_cache=cache, recompute_grid=True, optimize_gemm=True,
        )
        return dx if ctx.needs_input_grad[0] else None, dw if ctx.needs_input_grad[1] else None, None, None, None, None


def cut_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    cache_bytes: int = 0,
    store_logits: bool = False,
) -> torch.Tensor:
    """Compute local summed cross-entropy with first-order gradients.

    Args:
        hidden: Contiguous BF16 activations of shape [batch, sequence, hidden].
        weight: Contiguous BF16 full vocabulary weight of shape [vocabulary, hidden].
        labels: Contiguous int64 targets of shape [batch, sequence].
        ignore_index: Label value that contributes zero loss and gradient.
        cache_bytes: Per-call budget for padded BF16 slabs, capped at half the vocabulary.
        store_logits: Retain all projection tiles during training. Requires a zero budget.

    Returns:
        A scalar FP32 loss sum on the input device.
    """
    if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or not 0 <= cache_bytes < 2**63:
        raise ValueError("cache_bytes must be a nonnegative int64")
    if not isinstance(store_logits, bool):
        raise TypeError("store_logits must be a bool")
    if store_logits and cache_bytes:
        raise ValueError("store_logits and cache_bytes are mutually exclusive")
    if not torch.is_grad_enabled() or not (hidden.requires_grad or weight.requires_grad):
        cache_bytes, store_logits = 0, False
    return _CutCrossEntropy.apply(hidden, weight, labels, ignore_index, cache_bytes, store_logits)


# Preserve the original function spelling for callers migrating to this package.
linear_cross_entropy = cut_cross_entropy
