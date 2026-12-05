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
"""Selected-block KL with an externally supplied, detached main-attention teacher."""
from __future__ import annotations

from typing import Any, Callable, Protocol

import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan
from hyper_parallel.components.functional.sparse_lightning_indexer_kl_loss_grad import gather_selected_keys

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec
from .pooled_indexer import PooledIndexerInputs


class PooledIndexerKlFn(Protocol):
    """Scalar KL sum; only index Q/K/weights receive gradients.

    Q [B,S,H,D], pooled K [B,K,D], weights [B,S,H], selected block IDs and
    normalized teacher [B,S,C]. Invalid IDs are -1; teacher rows may be zero.
    Caller owns loss coefficient and valid-query normalization. The CANN path
    requires min(causal complete blocks, capacity) valid IDs per row, followed by
    -1 padding. Official master accepts capacities from 1 to 8192. Keep the
    actual capacity: padding can change the kernel's inferred sparse budget.
    """

    def __call__(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
                 indices: torch.Tensor, teacher: torch.Tensor, *, pool_size: int,
                 sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
        """Use score sum_h(weights * relu(QK / sqrt(D))) on selected blocks."""


POOLED_INDEXER_KL = OpSpec[PooledIndexerKlFn](config_key="pooled_indexer_kl")


def validate_inputs(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
    teacher: torch.Tensor, pool_size: int, sequence_layout: CSATNDPlan | None = None,
) -> None:
    """Validate the shared external-teacher contract."""
    if query.ndim != 4 or key.ndim != 3 or key.shape[0] != query.shape[0] or key.shape[-1] != query.shape[-1]:
        raise ValueError("pooled KL requires BSHD query and BKD pooled key")
    if min(query.shape) < 1 or key.shape[1] < 1 or weights.shape != query.shape[:3]:
        raise ValueError("pooled KL requires positive dimensions and BSH head weights")
    if sequence_layout is not None:
        expected = sum(k // pool_size for k in sequence_layout.k_lengths)
        if query.shape[:2] != (1, sum(sequence_layout.q_lengths)) or key.shape[:2] != (1, expected):
            raise ValueError("pooled KL tensors do not match compact document lengths")
    _validate_selection(query, key, weights, indices, teacher, pool_size)


def _validate_selection(query, key, weights, indices, teacher, pool_size):
    """Validate selected-block storage and teacher after compact QK shapes."""
    if indices.ndim != 3 or indices.shape[:2] != query.shape[:2] or teacher.shape != indices.shape:
        raise ValueError("selected blocks and teacher must have matching [B,S,C] shapes")
    if indices.dtype != torch.int32 or indices.shape[-1] < 1:
        raise ValueError("selected block IDs must have nonempty INT32 capacity")
    if any(t.device != query.device for t in (key, weights, indices, teacher)) or key.dtype != query.dtype:
        raise ValueError("pooled KL tensors must share a device and Q/K dtype")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (pool_size,)):
        raise ValueError("pool size must be positive integers")


def native_pooled_indexer_kl(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
    teacher: torch.Tensor, *, pool_size: int, sequence_layout: CSATNDPlan | None = None,
) -> torch.Tensor:
    """Differentiate selected scores; unselected blocks have no direct gradient."""
    rows = torch.arange(query.shape[0], device=query.device)[:, None, None]
    ids = indices
    if sequence_layout is not None:
        offsets = sequence_layout.query_key_starts(query.device, pool_size)[None, :, None]
        ids = torch.where(ids >= 0, ids + offsets, -1)
    valid = ids >= 0
    selected = key.float()[rows, ids.clamp_min(0).long()]
    dots = torch.einsum("bqhd,bqkd->bqhk", query.float(), selected) * query.shape[-1] ** -0.5
    scores = (dots.relu() * weights.float()[..., None]).sum(2)
    target = teacher.detach().float().masked_fill(~valid, 0)
    active = valid.any(-1) & (target.sum(-1) > 0)
    scores = scores.masked_fill(~valid, float("-inf"))
    scores = torch.where(active[..., None], scores, torch.zeros_like(scores))
    log_prob = scores.log_softmax(-1).masked_fill(~valid, 0)
    return (target * (target.clamp_min(1e-30).log() - log_prob)).sum()


class _CANNPooledKL(torch.autograd.Function):
    """Retain official KL gradients for the scalar sum's eventual upstream scale."""

    @staticmethod
    def forward(
        ctx: Any, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
        teacher: torch.Tensor, pool_size: int, kernels: tuple[Callable, ...],
        sequence_layout: CSATNDPlan | None = None,
    ) -> torch.Tensor:
        """Evaluate the selected-block KL sum and retain unscaled student gradients."""
        grad_op, metadata_op = kernels
        batch, length, heads, dim = query.shape
        opts = {"layout_q": "BSND", "layout_k": "BSND", "mask_mode": 3, "cmp_ratio": pool_size,
                "cmp_residual_k": torch.full((batch,), length % pool_size, device=query.device, dtype=torch.int32)}
        max_q, max_k = length, key.shape[1]
        ctx.original_shapes = query.shape, key.shape, weights.shape
        if sequence_layout is not None:
            cu_q, cu_k = sequence_layout.cumulative(query.device, torch.int32, pool_size)
            opts.update(layout_q="TND", layout_k="TND", cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                        cmp_residual_k=torch.tensor([k % pool_size for k in sequence_layout.k_lengths],
                                                    device=query.device, dtype=torch.int32))
            batch = len(sequence_layout.q_lengths)
            max_q, max_k = max(sequence_layout.q_lengths), max(sequence_layout.k_lengths) // pool_size
            query, key, weights = query.squeeze(0), key.squeeze(0), weights.squeeze(0)
            indices, teacher = indices.squeeze(0), teacher.squeeze(0)
        metadata = metadata_op(heads, 1, dim, batch_size=batch, max_seqlen_q=max_q,
                               max_seqlen_k=max_k, topk=indices.shape[-1], **opts)
        ids, target = indices.unsqueeze(-2), teacher.unsqueeze(-2)
        dq, dk, dw, prob = grad_op(query, key.unsqueeze(-2), weights, ids, target, metadata=metadata, **opts)
        ctx.save_for_backward(dq.reshape(ctx.original_shapes[0]), dk.reshape(ctx.original_shapes[1]),
                              dw.reshape(ctx.original_shapes[2]))
        # Invalid slots do not contribute. Mask before log/multiply so the scalar
        # does not depend on the probability buffer's padding contents.
        prob = prob.masked_fill(ids < 0, 1.0)
        return (target * (target.clamp_min(1e-30).log() - prob.clamp_min(1e-30).log())).sum()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Apply the caller's loss coefficient and reduction to student gradients."""
        dq, dk, dw = ctx.saved_tensors
        return dq * grad_loss, dk * grad_loss, dw * grad_loss, None, None, None, None, None


def _load_native():
    return native_pooled_indexer_kl


def _load_cann():
    """Load the official indexer KL gradient kernel and its sequence metadata."""
    package = require_package("cann_ops_transformer.ops")
    names = ("sparse_lightning_indexer_kl_loss_grad", "sparse_lightning_indexer_kl_loss_grad_metadata")
    for name in names:
        require_symbol(package, name)
    kernels = tuple(getattr(package, name) for name in names)

    def _operation(query, key, weights, indices, teacher, *, pool_size,
        sequence_layout: CSATNDPlan | None = None):
        if sequence_layout is not None and any(k < pool_size for k in sequence_layout.k_lengths):
            rows, q_lengths, k_lengths = [], [], []
            for start, q, k in zip(sequence_layout.query_starts, sequence_layout.q_lengths,
                                   sequence_layout.k_lengths):
                if k >= pool_size:
                    rows.append(torch.arange(start, start+q, device=query.device))
                    q_lengths.append(q)
                    k_lengths.append(k)
            if not rows:
                return query[..., :0].float().sum() + key[..., :0].float().sum() + weights[..., :0].float().sum()
            rows = torch.cat(rows)
            query, weights, indices, teacher = (t.index_select(1, rows) for t in (query, weights, indices, teacher))
            sequence_layout = causal_prefix_plan(tuple(q_lengths), tuple(k_lengths))
        target = teacher.detach().float().masked_fill(indices < 0, 0)
        active = target.sum(-1) > 0
        # The kernel infers valid count from causal visibility and slot capacity,
        # not from -1 values. Keep the route and disable zero-teacher rows through
        # zero Q/weights so they cannot contribute to the shared key gradient.
        ids = indices
        query = torch.where(active[..., None, None], query, 0)
        weights = torch.where(active[..., None], weights, 0)
        scaled = weights.float() * query.shape[-1] ** -0.5
        if query.shape[2] == 4:
            query = torch.cat((query, torch.zeros_like(query)), dim=2)
            scaled = torch.cat((scaled, torch.zeros_like(scaled)), dim=2)
        return _CANNPooledKL.apply(query, key, scaled, ids, target, pool_size, kernels, sequence_layout)

    return _operation


def register_pooled_indexer_kl(registry: OpRegistry) -> None:
    """Register a separate teacher contract instead of reusing compressed-main-KV KL."""
    registry.register_family("pooled_indexer_kl", specs=(POOLED_INDEXER_KL,))
    registry.register_impl(POOLED_INDEXER_KL, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
    registry.register_impl(POOLED_INDEXER_KL, name="cann", devices=("npu",), load=_load_cann)


def block_indexer_kl(logits: torch.Tensor, teacher_mass: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-query KL over selectable complete blocks; teacher is stop-gradient.

    teacher_mass is the sum of MAIN-attention probabilities over original tokens
    in each block and over attention heads. Conditional normalization excludes the
    forced tail. This explicit research objective is not an official GLM/Qwen
    training recipe. The caller owns coefficient, valid-token reduction and scale.
    """
    if logits.shape != teacher_mass.shape or valid.shape != logits.shape or valid.dtype != torch.bool:
        raise ValueError("logits, teacher block mass and bool validity must have matching shapes")
    if logits.shape[-1] == 0:
        return logits.sum(-1) * 0
    target = teacher_mass.detach().float().masked_fill(~valid, 0)
    denominator = target.sum(-1, keepdim=True)
    target = target / denominator.clamp_min(torch.finfo(torch.float32).tiny)
    values = logits.float().masked_fill(~valid, float("-inf"))
    active = valid.any(-1, keepdim=True) & (denominator > 0)
    values = torch.where(active, values, torch.zeros_like(values))
    log_probs = values.log_softmax(-1).masked_fill(~valid, 0)
    terms = target * (target.clamp_min(torch.finfo(torch.float32).tiny).log() - log_probs)
    return terms.sum(-1)


def _validate_teacher_inputs(query, key, lse, indices, sequence_layout):
    """Validate original-token teacher shapes before document-local tiling."""
    if query.ndim != 4 or key.ndim != 4 or (sequence_layout is None and query.shape[:2] != key.shape[:2]):
        raise ValueError("teacher Q/K must be BSHD with matching batch and sequence")
    batch, length, heads, dim = query.shape
    if heads % key.shape[2] or key.shape[-1] != dim or lse.shape != (batch, length, heads):
        raise ValueError("teacher head dimensions or LSE shape do not match main attention")
    if indices.ndim != 3 or indices.shape[:2] != (batch, length):
        raise ValueError("teacher complete block indices must have shape [B,S,K]")
    if sequence_layout is not None:
        sequence_layout.validate_shape(query, key)


@torch.no_grad()
def sparse_block_teacher(
    query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor, indices: torch.Tensor, *,
    pool_size: int, scale: float, sequence_layout: CSATNDPlan | None = None,
    head_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Aggregate original-token sparse attention probabilities into selected blocks.

    Args:
        query: Main query [B,S,Hq,D], including its actual model Norm/RoPE.
        key: Original main key [B,S,Hkv,D], not the indexer's pooled key.
        lse: Detached main attention logsumexp [B,S,Hq], including the forced tail.
        indices: Complete block IDs [B,S,K] in the student's order; -1 is padding.
        pool_size: Original token count per complete block.
        scale: The main attention scale, unchanged by latent absorption.
        head_reduce: Optional SUM of unnormalized head contributions in the same block order.

    Returns:
        Detached FP32 teacher [B,S,K], normalized over complete blocks after
        averaging heads. Rows without complete blocks are zero. The LSE must
        come from the identical routing, Q/K, scale, mask and implicit tail.
    """
    _validate_teacher_inputs(query, key, lse, indices, sequence_layout)
    batch, length, heads, dim = query.shape
    result = torch.zeros_like(indices, dtype=torch.float32)
    offsets = torch.arange(pool_size, device=query.device)
    positions = (torch.arange(length, device=query.device) if sequence_layout is None
                 else sequence_layout.query_positions(query.device))
    q_lengths = (length,) if sequence_layout is None else sequence_layout.q_lengths
    k_lengths = (key.shape[1],) if sequence_layout is None else sequence_layout.k_lengths
    bank = key.flatten(2)
    kv_heads, groups = key.shape[2], heads // key.shape[2]
    capacity = indices.shape[-1]
    # Short banks can reuse one GEMM even after TopK saturates. Limit the
    # extra arithmetic to twice the selected budget; long banks remain sparse.
    score_budget = 64 * 1024**2 // (batch * heads * 12)
    query_start = key_start = 0
    for q_length, k_length in zip(q_lengths, k_lengths):
        query_offset = k_length - q_length
        reuse_bank = k_length <= 2 * capacity * pool_size
        prefix_length = q_length if reuse_bank else min(q_length, max(0, capacity * pool_size - query_offset))
        score_keys = k_length if reuse_bank else capacity * pool_size
        prefix_tile = max(1, min(64, score_budget // score_keys))
        for first, last, use_prefix in _teacher_query_tiles(q_length, prefix_length, prefix_tile):
            start, end = query_start + first, query_start + last
            ids = indices[:, start:end]
            complete = (positions[start:end] + 1) // pool_size
            valid = (ids >= 0) & (ids < complete[None, :, None])
            q = query[:, start:end].float().reshape(batch, end-start, kv_heads, groups, dim)
            normalizer = lse[:, start:end].float().reshape(batch, end-start, kv_heads, groups, 1, 1)
            if use_prefix:
                blocks = (query_offset + last) // pool_size
                if blocks == 0:
                    continue
                # Gather block masses only after the shared-key GEMM. Unselected
                # blocks never enter the teacher or its normalization.
                prefix = key[:, key_start:key_start + blocks * pool_size].float()
                scores = torch.einsum("bqhgd,bthd->bqhgt", q, prefix) * scale
                scores = scores.reshape(batch, end-start, kv_heads, groups, blocks, pool_size)
                mass = (scores - normalizer).exp().sum(-1).mean((2, 3))
                mass = mass.gather(-1, ids.clamp(0, blocks-1).long())
                result[:, start:end] = torch.where(valid, mass, 0)
            else:
                token_ids = ids.clamp_min(0)[..., None] * pool_size + offsets + key_start
                token_ids = token_ids.clamp_max(key.shape[1]-1).reshape(batch, end-start, -1).long()
                selected = gather_selected_keys(bank, token_ids).reshape(
                    batch, end-start, capacity, pool_size, kv_heads, dim).float()
                scores = torch.einsum("bqhgd,bqkphd->bqhgkp", q, selected) * scale
                log_prob = (scores - normalizer).masked_fill(~valid[:, :, None, None, :, None], float("-inf"))
                result[:, start:end] = log_prob.exp().sum(-1).mean((2, 3))
        query_start += q_length
        key_start += k_length
    if head_reduce is not None:
        result = head_reduce(result)
    return result / result.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)


def _teacher_query_tiles(length: int, prefix_length: int, prefix_tile: int) -> list[tuple[int, int, bool]]:
    """Keep prefix reuse within a document and tile saturated rows independently."""
    tiles = [(start, min(start + prefix_tile, prefix_length), True)
             for start in range(0, prefix_length, prefix_tile)]
    tiles.extend((start, min(start + 16, length), False) for start in range(prefix_length, length, 16))
    return tiles


def pooled_indexer_kl(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
    teacher: torch.Tensor, *, pool_size: int,
    sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> torch.Tensor:
    """Return the selected-block student KL sum against a detached teacher.

    Args:
        query: Indexer query states [B, Sq, H, D].
        key: Pooled indexer key states [B, K, D].
        weights: Indexer head weights [B, Sq, H].
        indices: Selected complete block IDs [B, Sq, C], padded with -1.
        teacher: Detached target probabilities in the same block order [B, Sq, C].
        pool_size: Number of original tokens represented by a pooled key.
        sequence_lengths: Optional paired query/key document lengths for packed or CP inputs.

    Returns:
        Scalar KL sum. Only query, key and weights receive gradients.

    Notes:
        The caller applies its loss coefficient and query normalization. Zero-teacher
        rows contribute zero; this function does not perform CP loss collectives."""
    sequence_layout = None if sequence_lengths is None else causal_prefix_plan(*sequence_lengths)
    validate_inputs(query, key, weights, indices, teacher, pool_size, sequence_layout)
    operation = _select_for_call(POOLED_INDEXER_KL, device=query.device)
    return operation(query, key, weights, indices, teacher, pool_size=pool_size,
                     sequence_layout=sequence_layout)


def pooled_attention_kl(query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                        index: PooledIndexerInputs, *, pool_size: int, scale: float,
                        head_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
                        teacher_fn: Callable[..., torch.Tensor] | None = None) -> torch.Tensor:
    """Return mean selected-block KL from the actual main-attention Q/K and LSE.

    The teacher uses original-token K (grouped or absorbed), not the pooled indexer K.
    It is detached; only indexer operands receive KL gradients. The caller
    applies the coefficient through the common auxiliary-loss scaler.
    """
    if index.key.shape[1] == 0:
        return sum(tensor.float().sum() * 0 for tensor in (index.query, index.key, index.weights))
    layout = None if index.sequence_lengths is None else causal_prefix_plan(*index.sequence_lengths)
    compute_teacher = sparse_block_teacher if teacher_fn is None else teacher_fn
    teacher = compute_teacher(query, key, lse, index.indices, pool_size=pool_size,
                                   scale=scale, sequence_layout=layout, head_reduce=head_reduce)
    loss = pooled_indexer_kl(index.query, index.key, index.weights, index.indices, teacher,
                            pool_size=pool_size,
                            sequence_lengths=index.sequence_lengths)
    # Match CSA2: a local query mean, with no per-layer CP scalar collective.
    return loss / (query.shape[0] * query.shape[1])
