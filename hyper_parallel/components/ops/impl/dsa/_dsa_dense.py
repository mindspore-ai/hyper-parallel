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
"""Dense DSA indexer loss using CANN's fused teacher and KL operators."""

from __future__ import annotations

from typing import Any, Tuple

import torch


def _host_lengths(lengths: torch.Tensor | tuple[int, ...] | None) -> list[int] | tuple[int, ...] | None:
    """Reuse host endpoints from DSA, converting only direct tensor callers for the native list API."""
    return lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths


def _dense_indexer_lse(
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    query_lengths: torch.Tensor | tuple[int, ...] | None,
    key_lengths: torch.Tensor | tuple[int, ...] | None,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return native indexer maximum and exponential sum, without gradients."""
    # Dense operators remain optional for CPU, sparse and Omni-only execution.
    from torch_npu import (  # pylint: disable=import-outside-toplevel
        npu_dense_lightning_indexer_softmax_lse,
    )

    with torch.no_grad():
        return npu_dense_lightning_indexer_softmax_lse(
            query_index.contiguous(), key_index.contiguous(), weights.contiguous(),
            actual_seq_qlen=_host_lengths(query_lengths),
            actual_seq_klen=_host_lengths(key_lengths),
            layout=layout, sparse_mode=3,
        )


def dsa_dense_indexer_lse(
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    head_weights: torch.Tensor,
    *,
    query_lengths: torch.Tensor | tuple[int, ...] | None = None,
    key_lengths: torch.Tensor | tuple[int, ...] | None = None,
    layout: str = "TND",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return detached FP32 indexer max/sum for fused dense KL.

    TND lengths are cumulative document ends without a leading zero; BSND
    lengths are per-batch valid lengths. Matching host tuples avoid reading device
    lengths back to the host. TND requires both query and key lengths.
    The two outputs are maximum and exponential sum, rather than logsumexp.

    Args:
        index_query: Indexer query states used to compute selection scores.
        index_key: Indexer key states in the corresponding document bank.
        head_weights: Per-query Indexer head mixing weights.
        query_lengths: Query document lengths in the selected layout.
        key_lengths: Key document lengths in the selected layout.
        layout: Operator input layout, TND or BSND.
    """
    return _dense_indexer_lse(
        index_query, index_key, head_weights, query_lengths, key_lengths, layout,
    )


class _DenseIndexerKLLoss(torch.autograd.Function):
    """Connect CANN's explicit dense KL gradients to indexer projections."""

    @staticmethod
    def forward(
        ctx: Any,
        index_query: torch.Tensor,
        index_key: torch.Tensor,
        head_weights: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        softmax_max: torch.Tensor,
        softmax_sum: torch.Tensor,
        indexer_lse: tuple[torch.Tensor, torch.Tensor],
        scale: float,
        query_rope: torch.Tensor | None,
        key_rope: torch.Tensor | None,
        query_lengths: torch.Tensor | tuple[int, ...] | None,
        key_lengths: torch.Tensor | tuple[int, ...] | None,
        layout: str,
        loss_coefficient: float,
    ) -> torch.Tensor:
        """Compute summed KL in CANN and retain token-mean indexer gradients.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            index_query: Indexer query states used to compute selection scores.
            index_key: Indexer key states in the corresponding document bank.
            head_weights: Per-query Indexer head mixing weights.
            query: Main-attention queries defining the detached teacher.
            key: Main-attention keys defining the detached teacher.
            softmax_max: Per-head teacher logit maxima returned by attention.
            softmax_sum: Per-head teacher exponential sums returned by attention.
            indexer_lse: Indexer score maxima and exponential sums.
            scale: Main-attention logit scaling factor.
            query_rope: Rotary part of the main-attention queries.
            key_rope: Rotary part of the main-attention keys.
            query_lengths: Query document lengths in the selected layout.
            key_lengths: Key document lengths in the selected layout.
            layout: Operator input layout, TND or BSND.
            loss_coefficient: Multiplier applied to the token-mean auxiliary loss.
        """
        query_ends = _host_lengths(query_lengths)
        key_ends = _host_lengths(key_lengths)
        token_count = index_query.shape[0] if layout == "TND" else (
            index_query.shape[0] * index_query.shape[1] if query_ends is None else sum(query_ends)
        )
        # Load only when the dense native path is selected.
        from torch_npu import (  # pylint: disable=import-outside-toplevel
            npu_dense_lightning_indexer_grad_kl_loss,
        )

        indexer_max, indexer_sum = indexer_lse
        grad_query, grad_key, grad_weights, loss = npu_dense_lightning_indexer_grad_kl_loss(
            query.contiguous(), key.contiguous(), index_query.contiguous(), index_key.contiguous(),
            head_weights.contiguous(), softmax_max.contiguous(), softmax_sum.contiguous(),
            indexer_max.contiguous(), indexer_sum.contiguous(), scale,
            query_rope=None if query_rope is None else query_rope.expand(
                *query.shape[:-1], query_rope.shape[-1]
            ).contiguous(),
            key_rope=None if key_rope is None else key_rope.expand(
                *key.shape[:-1], key_rope.shape[-1]
            ).contiguous(),
            actual_seq_qlen=query_ends, actual_seq_klen=key_ends,
            layout=layout, sparse_mode=3,
        )
        ctx.save_for_backward(
            grad_query.float() / token_count * loss_coefficient,
            grad_key.float() / token_count * loss_coefficient,
            grad_weights.float() / token_count * loss_coefficient,
        )
        return loss.squeeze() / token_count * loss_coefficient

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> Tuple:
        """Apply the upstream loss seed only to indexer gradients."""
        grad_query, grad_key, grad_weights = ctx.saved_tensors
        return (
            grad_query * grad_loss,
            grad_key * grad_loss,
            grad_weights * grad_loss,
            *((None,) * 12),
        )


def dsa_dense_indexer_kl_loss(
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    head_weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    indexer_lse: tuple[torch.Tensor, torch.Tensor],
    *,
    scale: float,
    query_rope: torch.Tensor | None = None,
    key_rope: torch.Tensor | None = None,
    query_lengths: torch.Tensor | tuple[int, ...] | None = None,
    key_lengths: torch.Tensor | tuple[int, ...] | None = None,
    layout: str = "TND",
    loss_coefficient: float = 1.0,
) -> torch.Tensor:
    """Return token-mean dense KL; propagate gradients only to indexer inputs.

    Main Attention Q/K use unabsorbed D128 states with equal head counts and
    separate RoPE. Maximum/sum use [N,T,1] or [B,N,S,1] FP32 layout.
    Pass the max/sum pair returned by dsa_dense_indexer_lse as indexer_lse.
    Teacher probabilities, explicit gradients and summed loss are computed
    inside the CANN fused operator.

    Args:
        index_query: Indexer query states used to compute selection scores.
        index_key: Indexer key states in the corresponding document bank.
        head_weights: Per-query Indexer head mixing weights.
        query: Main-attention queries defining the detached teacher.
        key: Main-attention keys defining the detached teacher.
        softmax_max: Per-head teacher logit maxima returned by attention.
        softmax_sum: Per-head teacher exponential sums returned by attention.
        indexer_lse: Indexer score maxima and exponential sums.
        scale: Main-attention logit scaling factor.
        query_rope: Rotary part of the main-attention queries.
        key_rope: Rotary part of the main-attention keys.
        query_lengths: Query document lengths in the selected layout.
        key_lengths: Key document lengths in the selected layout.
        layout: Operator input layout, TND or BSND.
        loss_coefficient: Multiplier applied to the token-mean auxiliary loss.
    """
    return _DenseIndexerKLLoss.apply(
        index_query, index_key, head_weights, query, key, softmax_max, softmax_sum,
        indexer_lse, scale, query_rope, key_rope, query_lengths, key_lengths,
        layout, float(loss_coefficient),
    )


__all__ = [
    "dsa_dense_indexer_kl_loss",
    "dsa_dense_indexer_lse",
]
