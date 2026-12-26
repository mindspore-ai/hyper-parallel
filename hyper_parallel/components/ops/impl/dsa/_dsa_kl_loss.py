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
"""DSA sparse-attention indexer KL loss."""

from __future__ import annotations

from typing import Any, Tuple

import torch


def _sparse_indexer_kl_loss_grad(
    query: torch.Tensor,
    key: torch.Tensor,
    query_index: torch.Tensor,
    key_index: torch.Tensor,
    weights: torch.Tensor,
    sparse_indices: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    scale: float,
    query_rope: torch.Tensor | None,
    key_rope: torch.Tensor | None,
    actual_seq_qlen: torch.Tensor | tuple[int, ...] | None,
    actual_seq_klen: torch.Tensor | tuple[int, ...] | None,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute teacher, indexer gradients and summed KL inside CANN."""
    # Keep the optional NPU dependency out of CPU and Omni-only imports.
    from torch_npu import (  # pylint: disable=import-outside-toplevel
        npu_sparse_lightning_indexer_grad_kl_loss,
    )

    return npu_sparse_lightning_indexer_grad_kl_loss(
        query.contiguous(), key.contiguous(), query_index.contiguous(), key_index.contiguous(),
        weights.contiguous(), sparse_indices.contiguous(), softmax_max.contiguous(),
        softmax_sum.contiguous(), scale,
        query_rope=None if query_rope is None else query_rope.contiguous(),
        key_rope=None if key_rope is None else key_rope.contiguous(),
        actual_seq_qlen=actual_seq_qlen.tolist() if isinstance(actual_seq_qlen, torch.Tensor) else actual_seq_qlen,
        actual_seq_klen=actual_seq_klen.tolist() if isinstance(actual_seq_klen, torch.Tensor) else actual_seq_klen,
        layout=layout, sparse_mode=3,
    )


class _DSAKLLoss(torch.autograd.Function):
    """Autograd bridge for the DSA indexer KL-loss custom operator."""

    @staticmethod
    def forward(
        ctx: Any,
        index_query: torch.Tensor,
        index_key: torch.Tensor,
        merge_weight: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        topk_indices: torch.Tensor,
        softmax_max: torch.Tensor,
        softmax_sum: torch.Tensor,
        query_rope: torch.Tensor,
        key_rope: torch.Tensor,
        actual_seq_qlen: torch.Tensor | tuple[int, ...],
        actual_seq_kvlen: torch.Tensor | tuple[int, ...],
        scale: float,
        loss_coeff: float,
    ) -> torch.Tensor:
        """Compute the KL loss and save its precomputed indexer gradients.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            index_query: Indexer query states used to compute selection scores.
            index_key: Indexer key states in the corresponding document bank.
            merge_weight: Per-query Indexer head mixing weights.
            query: Main-attention queries defining the detached teacher.
            key: Main-attention keys defining the detached teacher.
            topk_indices: Document-local sparse key indices; invalid slots are negative.
            softmax_max: Per-head teacher logit maxima returned by attention.
            softmax_sum: Per-head teacher exponential sums returned by attention.
            query_rope: Rotary part of the main-attention queries.
            key_rope: Rotary part of the main-attention keys.
            actual_seq_qlen: Cumulative query document ends without a leading zero.
            actual_seq_kvlen: Cumulative key document ends without a leading zero.
            scale: Main-attention logit scaling factor.
            loss_coeff: Multiplier applied to the token-mean auxiliary loss.
        """
        divisor = query.size(0)
        if divisor == 0:
            raise ValueError("DSA KL requires at least one valid query token")
        result = _sparse_indexer_kl_loss_grad(
            query,
            key,
            index_query,
            index_key,
            merge_weight,
            topk_indices,
            softmax_max,
            softmax_sum,
            scale,
            query_rope,
            key_rope,
            actual_seq_qlen,
            actual_seq_kvlen,
            "TND",
        )
        grad_index_query, grad_index_key, grad_merge_weight, inner_loss = result
        ctx.save_for_backward(
            grad_index_query.float() / divisor * loss_coeff,
            grad_index_key.float() / divisor * loss_coeff,
            grad_merge_weight.float() / divisor * loss_coeff,
        )
        return inner_loss.squeeze() / divisor * loss_coeff

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> Tuple:
        """Scale the precomputed indexer gradients by the upstream gradient."""
        grad_index_query, grad_index_key, grad_merge_weight = ctx.saved_tensors
        return (
            grad_index_query * grad_loss,
            grad_index_key * grad_loss,
            grad_merge_weight * grad_loss,
            *((None,) * 11),
        )


def dsa_kl_loss(
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    merge_weight: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    actual_seq_qlen: torch.Tensor | tuple[int, ...],
    actual_seq_kvlen: torch.Tensor | tuple[int, ...],
    scale: float,
    loss_coeff: float,
) -> torch.Tensor:
    """Compute the DSA indexer KL loss.

    ``index_query``, ``index_key``, and ``merge_weight`` are the flattened
    tensors returned by :func:`dsa_indexer`. ``topk_indices``, ``softmax_max``,
    and ``softmax_sum`` come from :func:`dsa_sparse_attention`. The MLA query,
    key, and rotary states use TND layout; sequence lengths are cumulative
    int32 tensors, following the custom-operator call contract.
    """
    return _DSAKLLoss.apply(
        index_query,
        index_key,
        merge_weight,
        query,
        key,
        topk_indices,
        softmax_max,
        softmax_sum,
        query_rope,
        key_rope,
        actual_seq_qlen,
        actual_seq_kvlen,
        scale,
        loss_coeff,
    )
