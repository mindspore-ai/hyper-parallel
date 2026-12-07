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
"""CSA2 sparse Indexer KL objective, reference gradients and native dispatch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from hyper_parallel.components.functional.sparse_lightning_indexer_kl_loss_grad import (
    _MAX_FP32_BANK_BYTES, gather_selected_keys, sparse_lightning_indexer_kl_loss, validate_fused_kl_inputs,
)
from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor


def _prepare_packed_teacher_bank(cache: torch.Tensor, selected_count: int) -> torch.Tensor | None:
    """Decode a bounded Main teacher with zero sentinel rows for invalid selections."""
    if (not isinstance(cache, CSA2CacheTensor) or cache.cache_format != "main_kv"
            or cache.ndim != 3 or cache.shape[1] == 0 or cache.dtype not in (torch.bfloat16, torch.float16)):
        return None
    bank_bytes = cache.shape[0] * (cache.shape[1] + 2) * cache.shape[-1] * 4
    selected_bytes = selected_count * cache.shape[-1] * cache.element_size()
    if not 0 < bank_bytes <= _MAX_FP32_BANK_BYTES or bank_bytes >= selected_bytes:
        return None
    # Preserve the codec's original low-precision rescale rounding before FP32.
    # This received bank is local to one no-grad forward, including under CP.
    # Small sentinel rows avoid masking the much larger gathered teacher tensor.
    return torch.nn.functional.pad(CSA2CacheQuantizer.dequantize(cache).float(), (0, 0, 1, 1))


class _SharedCompressedIndexerKLLoss(torch.autograd.Function):
    """Sparse KL with forward-computed Indexer gradients applied during backward."""

    @staticmethod
    def forward(
            ctx: Any,
            index_query: torch.Tensor,
            index_key: torch.Tensor,
            merge_weight: torch.Tensor,
            attention_query: torch.Tensor,
            compressed_key: torch.Tensor,
            topk_indices: torch.Tensor,
            sinks: torch.Tensor,
            attention_scale: float,
            loss_coeff: float,
            query_chunk_size: int,
            reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None,
            teacher_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Compute sparse KL and save only the three Indexer gradients."""
        batch_size, sequence_length, _, _ = index_query.shape
        denominator = batch_size * sequence_length
        total_loss = index_query.new_zeros((), dtype=torch.float32)
        grad_index_query = torch.zeros_like(index_query, dtype=torch.float32)
        grad_index_key = torch.zeros_like(index_key, dtype=torch.float32)
        grad_merge_weight = torch.zeros_like(merge_weight, dtype=torch.float32)

        with torch.no_grad(), torch.autocast(device_type=index_query.device.type, enabled=False):
            selected_count = batch_size * min(sequence_length, query_chunk_size) * topk_indices.shape[-1]
            teacher_bank = _prepare_packed_teacher_bank(compressed_key, selected_count)
            for start in range(0, sequence_length, query_chunk_size):
                end = min(start + query_chunk_size, sequence_length)
                selected = topk_indices[:, start:end]
                valid = selected >= 0
                # Graph capture forbids data-dependent control flow, so empty
                # rows contribute through masks instead of a `torch.any` skip:
                # their targets are all-zero, their gradients are all-zero, and
                # eager evaluates exactly the same masked expressions.
                safe_indices = selected.clamp_min(0).long()

                query_chunk = index_query[:, start:end].float()
                weight_chunk = merge_weight[:, start:end].float()
                selected_index_key = gather_selected_keys(index_key, safe_indices).float()
                index_dots = torch.einsum(
                    "bcid,bckd->bcik", query_chunk, selected_index_key
                )
                index_relu = index_dots.relu()
                index_scores = (index_relu * weight_chunk.unsqueeze(-1)).sum(dim=2)
                if reduce_sum is not None:
                    index_scores = reduce_sum(index_scores)
                index_scores.masked_fill_(~valid, -1.0e9)

                if isinstance(compressed_key, CSA2CacheTensor):
                    if teacher_bank is None:
                        selected_attention_key = CSA2CacheQuantizer.dequantize_selected(
                            compressed_key, safe_indices
                        ).float()
                    else:
                        teacher_indices = selected.clamp(min=-1, max=compressed_key.shape[1]).long() + 1
                        selected_attention_key = gather_selected_keys(teacher_bank, teacher_indices)
                else:
                    selected_attention_key = gather_selected_keys(compressed_key, safe_indices).float()
                attention_scores = torch.einsum(
                    "bhcd,bckd->bhck",
                    attention_query[:, :, start:end].float(),
                    selected_attention_key,
                ) * attention_scale
                attention_scores.masked_fill_(~valid.unsqueeze(1), -1.0e9)
                sink_logits = sinks.float().view(1, -1, 1, 1).expand(
                    batch_size, -1, end - start, -1
                )
                target = torch.cat((attention_scores, sink_logits), dim=-1).softmax(dim=-1)
                target = target[..., :-1].masked_fill(~valid.unsqueeze(1), 0.0).sum(dim=1)
                if teacher_reduce_sum is not None:
                    target = teacher_reduce_sum(target)
                target = target / target.sum(dim=-1, keepdim=True).clamp_min(
                    torch.finfo(torch.float32).tiny
                )

                log_prediction = index_scores.log_softmax(dim=-1)
                target_log = target.clamp_min(torch.finfo(torch.float32).tiny).log()
                row_loss = (target * (target_log - log_prediction)).sum(dim=-1)
                # Masked reduction instead of boolean indexing: identical value
                # in eager and traceable across runtime-dependent row validity.
                row_mask = valid.any(dim=-1).to(row_loss.dtype)
                total_loss.add_((row_loss * row_mask).sum() * (loss_coeff / denominator))

                grad_scores = log_prediction.exp() * target.sum(-1, keepdim=True) - target
                grad_scores.mul_(loss_coeff / denominator)
                grad_scores.masked_fill_(~valid, 0.0)
                grad_dots = (
                    grad_scores.unsqueeze(2)
                    * weight_chunk.unsqueeze(-1)
                    * (index_dots > 0).to(index_dots.dtype)
                )
                grad_index_query[:, start:end] = torch.einsum(
                    "bcik,bckd->bcid", grad_dots, selected_index_key
                )
                grad_merge_weight[:, start:end] = (
                    grad_scores.unsqueeze(2) * index_relu
                ).sum(dim=-1)
                selected_key_grad = torch.einsum(
                    "bcik,bcid->bckd", grad_dots, query_chunk
                )
                # Preserve the einsum result if SAC cached its storage.
                selected_key_grad = selected_key_grad.masked_fill(~valid.unsqueeze(-1), 0.0)
                # Each selected key contributes a complete gradient row. Avoid
                # CANN ScatterAdd's expanded-index host preprocessing path.
                key_indices = safe_indices.reshape(batch_size, -1)
                key_grad_rows = selected_key_grad.reshape(batch_size, -1, index_key.shape[-1])
                for batch_idx in range(batch_size):
                    grad_index_key[batch_idx].index_put_(
                        (key_indices[batch_idx],), key_grad_rows[batch_idx], accumulate=True
                    )

        ctx.save_for_backward(grad_index_query, grad_index_key, grad_merge_weight)
        return total_loss

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple:
        """Return the precomputed Indexer gradients and detach the teacher."""
        grad_index_query, grad_index_key, grad_merge_weight = ctx.saved_tensors
        return (
            grad_index_query * grad_loss,
            grad_index_key * grad_loss,
            grad_merge_weight * grad_loss,
            *((None,) * 9),
        )


def shared_compressed_indexer_kl_loss(
        index_query: torch.Tensor,
        index_key: torch.Tensor,
        merge_weight: torch.Tensor,
        attention_query: torch.Tensor,
        compressed_key: torch.Tensor,
        topk_indices: torch.Tensor,
        sinks: torch.Tensor,
        *,
        attention_scale: float,
        loss_coeff: float,
        query_chunk_size: int = 256,
        reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
        compress_ratio: int = 1,
        query_segments: tuple[tuple[int, int, int, int, int], ...] | None = None,
        use_fused: bool = False,
        teacher_reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None = None,
        backward_only: bool = False, metric: Callable | None = None,
        selected_scores: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the sparse-stage DSA KL objective on V4.1 compressed keys.

    The target first softmaxes selected main-attention scores per attention
    head, then sums and L1-normalizes across heads. Only Indexer query, key,
    and merge-weight inputs receive gradients; teacher inputs are detached.

    ``use_fused`` consumes causal TopK token IDs, including candidate-selected
    IDs with the same causal active count and -1 padding. ``query_segments`` supplies each document-local
    K prefix; its ratio and residual encode the CP query offset for the kernel.
    ``use_fused=True`` raises for unsupported calls when ``loss_coeff != 0``;
    False explicitly selects the numerical reference. Native errors propagate.

    Args:
        index_query: Student queries with independent Indexer heads.
        index_key: Shared student key bank.
        merge_weight: Per-query student head weights.
        attention_query: Main attention queries used only for the detached teacher.
        compressed_key: Main compressed bank used only for the detached teacher.
        topk_indices: Selected causal compressed token IDs, with -1 padding.
        sinks: Main attention sink parameters, excluded from the student objective.
        attention_scale: Main query/key dot-product scale.
        loss_coeff: Auxiliary-loss coefficient; zero skips kernel execution.
        query_chunk_size: Query rows per external teacher chunk.
        reduce_sum: Optional reference-path TP head reduction.
        compress_ratio: Raw tokens per compressed key.
        query_segments: Local queries and corresponding document key prefixes.
        use_fused: Require the official native KL gradient adapter.
        teacher_reduce_sum: Main-head SUM before teacher normalization. Defaults
            to reduce_sum for the reference head-sharded student contract.
        backward_only: Compute the native student VJP in backward, keeping the original teacher.
        metric: Recorder for the detached real KL when backward_only is enabled.
        selected_scores: Optional FP32 student logits paired with topk_indices for stable KL logging.

    Returns:
        Scalar auxiliary loss connected only to student inputs. In backward-only
        mode the returned zero is an auxiliary edge; metric receives the true KL.
    """
    if backward_only and not use_fused:
        raise NotImplementedError("Deferred CSA2 KL currently requires use_fused_ops=True")
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")
    if not loss_coeff:
        return index_query.sum(dtype=torch.float32) * 0.0
    if index_key.shape[1] == 0:
        # Keep zero gradients connected even when no document contains a complete block.
        return (index_query[..., :0].sum(dtype=torch.float32) + index_key.sum(dtype=torch.float32)
                + merge_weight[..., :0].sum(dtype=torch.float32)) * 0.0
    if topk_indices.shape[:2] != index_query.shape[:2]:
        raise ValueError("topk_indices and index_query must share batch/query dimensions")
    if teacher_reduce_sum is None:
        teacher_reduce_sum = reduce_sum
    if use_fused:
        if reduce_sum is not None:
            raise NotImplementedError(
                "Fused KL requires complete Indexer heads; partial student scores are unsupported"
            )
        if query_segments is None:
            raise ValueError("Fused KL requires document-local causal query_segments")
        validate_fused_kl_inputs(index_query, index_key, merge_weight, topk_indices)
        # The fused kernel consumes the full bank using the codec's original dtype.
        teacher_key = (
            CSA2CacheQuantizer.dequantize(compressed_key)
            if isinstance(compressed_key, CSA2CacheTensor) else compressed_key
        )
        return sparse_lightning_indexer_kl_loss(
            index_query, index_key, merge_weight, attention_query.detach(), teacher_key.detach(),
            topk_indices, sinks.detach(), attention_scale, loss_coeff, query_chunk_size,
            compress_ratio, query_segments, teacher_reduce_sum, backward_only, metric, selected_scores,
        )
    return _SharedCompressedIndexerKLLoss.apply(
        index_query,
        index_key,
        merge_weight,
        attention_query.detach(),
        compressed_key.detach(),
        topk_indices,
        sinks.detach(),
        attention_scale,
        loss_coeff,
        query_chunk_size,
        reduce_sum,
        teacher_reduce_sum,
    )
