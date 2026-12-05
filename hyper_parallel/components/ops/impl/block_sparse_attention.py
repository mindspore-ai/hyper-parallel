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
"""Causal attention over selected original-token blocks, with an implicit tail."""
from __future__ import annotations

import math
from typing import Any, Callable, Protocol


import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class BlockSparseAttentionFn(Protocol):
    """BSHD Q/K/V; complete block IDs [B,S,K], unique, with -1 padding.

    All heads share routing. The visible incomplete block is always included.
    Return BSHD output and detached FP32 LSE [B,S,Hq]. No dropout or cache.
    """

    def __call__(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 indices: torch.Tensor, *, block_size: int, scale: float,
                 sequence_layout: CSATNDPlan | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend to complete blocks and the visible tail without expanding pooled main KV."""


BLOCK_SPARSE_ATTENTION = OpSpec[BlockSparseAttentionFn](config_key="block_sparse_attention")


def validate_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor,
    block_size: int, scale: float, sequence_layout: CSATNDPlan | None = None,
) -> None:
    """Validate structural constraints without synchronizing device routing values."""
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("block sparse attention expects BSHD Q/K/V with matching K/V shapes")
    batch, length, heads, dim = query.shape
    if sequence_layout is not None:
        sequence_layout.validate_shape(query, key)
    if min(query.shape) < 1 or (sequence_layout is None and key.shape[:2] != (batch, length)) or key.shape[-1] != dim:
        raise ValueError("block sparse attention requires positive, equal Q/K sequence and head dimensions")
    if key.shape[2] < 1 or heads % key.shape[2]:
        raise ValueError("query heads must be divisible by KV heads")
    _validate_routes(query, key, value, indices, block_size, scale)


def _validate_routes(query, key, value, indices, block_size, scale):
    """Validate sparse route storage and execution options after QKV shapes."""
    if indices.ndim != 3 or indices.shape[:2] != query.shape[:2] or indices.shape[-1] < 1:
        raise ValueError("complete block indices must have shape [B,S,K] with nonempty capacity")
    if indices.dtype != torch.int32 or indices.device != query.device:
        raise ValueError("block indices must be INT32 on the query device")
    if any(t.dtype != query.dtype or t.device != query.device for t in (key, value)):
        raise ValueError("Q/K/V must have matching dtype and device")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in (block_size,)):
        raise ValueError("block size must be positive integers")
    if not math.isfinite(scale):
        raise ValueError("attention scale must be finite")


def sort_routing_indices(indices: torch.Tensor, max_index: int) -> torch.Tensor:
    """Sort sanitized nonnegative IDs without changing their integer values.

    Args:
        indices: Integer routing IDs, including invalid-slot sentinels.
        max_index: Inclusive upper bound for every value in indices.
    """
    # NPU integer sort may fall back to AICPU. FP32 preserves every integer in
    # this range; longer sequences retain integer sorting to avoid ID collisions.
    if max_index <= 2**24:
        return indices.float().sort(dim=-1).values.to(indices.dtype)
    return indices.sort(dim=-1).values


def complete_block_pattern(indices: torch.Tensor, block_size: int,
    sequence_layout: CSATNDPlan | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Put valid complete blocks first, sorted in source order for the CANN ABI."""
    length = indices.shape[1]
    positions = (torch.arange(length, device=indices.device) if sequence_layout is None
                 else sequence_layout.query_positions(indices.device))
    complete = (positions + 1) // block_size
    valid = (indices >= 0) & (indices < complete[None, :, None])
    sentinel = (length if sequence_layout is None else max(sequence_layout.k_lengths)) // block_size + 1
    ordered = sort_routing_indices(torch.where(valid, indices, sentinel), sentinel)
    return torch.where(ordered < sentinel, ordered, 0).to(torch.int32), valid.sum(-1).to(torch.int32)


def block_token_mask(indices: torch.Tensor, block_size: int, start: int, end: int,
    sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
    """Build the eager reference mask for the requested query interval."""
    length = indices.shape[1] if sequence_layout is None else sum(sequence_layout.k_lengths)
    positions = (torch.arange(start, end, device=indices.device) if sequence_layout is None
                 else sequence_layout.query_positions(indices.device)[start:end])
    tokens = torch.arange(length, device=indices.device).expand(end-start, -1)
    if sequence_layout is not None:
        tokens = tokens - sequence_layout.query_key_starts(indices.device)[start:end, None]
    complete = (positions + 1) // block_size
    ids = indices[:, start:end]
    valid = (ids >= 0) & (ids < complete[None, :, None])
    selected = torch.zeros(ids.shape[0], end-start, length // block_size + 1,
                           device=ids.device, dtype=torch.int32)
    selected.scatter_add_(-1, ids.clamp(0, length // block_size).long(), valid.to(torch.int32))
    selected = selected.gather(-1, (tokens.clamp_min(0) // block_size)[None].expand(ids.shape[0], -1, -1)) > 0
    tail = (tokens >= complete[:, None] * block_size) & (tokens <= positions[:, None])
    return (selected | tail[None]) & (tokens[None] >= 0) & (tokens[None] <= positions[None, :, None])


def native_block_sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, *,
    block_size: int, scale: float, sequence_layout: CSATNDPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct eager reference; grouped heads avoid physically replicating KV."""
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    keys = key.to(dtype)
    # Sum the shared bank's K/V gradients before casting back to its storage dtype.
    values = keys if key is value else value.to(dtype)
    q = query.to(dtype).reshape(batch, length, kv_heads, heads // kv_heads, dim)
    scores = torch.einsum("bqhgd,bkhd->bhgqk", q, keys) * scale
    valid = block_token_mask(indices, block_size, 0, length, sequence_layout)
    scores = scores.masked_fill(~valid[:, None, None], float("-inf"))
    active = valid.any(-1)
    scores = torch.where(active[:, None, None, :, None], scores, torch.zeros_like(scores))
    probs = scores.softmax(-1) * active[:, None, None, :, None]
    output = torch.einsum("bhgqk,bkhd->bqhgd", probs, values).reshape(batch, length, heads, dim).to(query.dtype)
    lse = scores.logsumexp(-1).permute(0, 3, 1, 2).reshape(batch, length, heads)
    return output, lse.masked_fill(~active[..., None], float("-inf")).float().detach()


def _padded_query_indices(plan: CSATNDPlan, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Map compact TND queries to the QSAG backward ABI [document,max_query_length]."""
    rows = torch.arange(max(plan.q_lengths), device=device)
    lengths = torch.tensor(plan.q_lengths, device=device)
    starts = torch.tensor(plan.query_starts[:-1], device=device)
    return (starts[:, None] + rows).clamp_max(sum(plan.q_lengths)-1), rows < lengths[:, None]


class _CANNBlockAttention(torch.autograd.Function):
    """Pair official forward/backward kernels; LSE is a detached teacher statistic."""

    @staticmethod
    def forward(
        ctx: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor,
        block_size: int, scale: float, kernels: tuple[Callable, ...],
        sequence_layout: CSATNDPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run QSAG forward and retain the state its native gradient kernel needs."""
        forward, metadata_op, backward = kernels
        batch, length, heads, dim = query.shape
        kv_heads = key.shape[2]
        ids, counts = complete_block_pattern(indices, block_size, sequence_layout)
        fwd_ids = ids.reshape(1, batch * length, -1).expand(kv_heads, -1, -1).contiguous()
        fwd_counts = counts.reshape(1, batch * length).expand(kv_heads, -1).contiguous()
        cu = torch.arange(batch + 1, dtype=torch.int64, device=query.device) * length
        cu_k = cu
        max_q = max_k = length
        if sequence_layout is not None:
            cu, cu_k = sequence_layout.cumulative(query.device)
            max_q, max_k = max(sequence_layout.q_lengths), max(sequence_layout.k_lengths)
        options = {"cu_seqlens_q": cu, "cu_seqlens_kv": cu_k, "layout_q": "TND", "layout_kv": "TND",
                   "layout_sparse_pattern": 4, "residual_block_mode": 1, "is_consistent_topk": False,
                   "mask_mode": 1, "quant_mode": 0, "softmax_precision": 0}
        metadata = metadata_op(fwd_ids, fwd_counts, heads, kv_heads, dim, [1, block_size],
                               max_seqlen_q=max_q, max_seqlen_kv=max_k, **options)
        q, k, v = (x.reshape(-1, x.shape[2], dim).contiguous() for x in (query, key, value))
        out, lse = forward(q, k, v, fwd_ids, fwd_counts, [1, block_size], metadata=metadata,
                           softmax_scale=scale, return_softmax_lse=True, **options)
        ctx.save_for_backward(q, k, v, out, lse, ids, counts, cu, cu_k)
        ctx.backward_op, ctx.block_size, ctx.scale = backward, block_size, scale
        ctx.batch, ctx.length, ctx.key_length = batch, length, key.shape[1]
        ctx.sequence_layout = sequence_layout
        result_lse = lse.reshape(batch, length, heads).detach()
        ctx.mark_non_differentiable(result_lse)
        return out.reshape_as(query), result_lse

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_output: torch.Tensor, grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        """Propagate output gradients; LSE is a detached teacher statistic."""
        del grad_lse
        q, k, v, out, lse, ids, counts, cu, cu_k = ctx.saved_tensors
        batch, length, kv_heads = ctx.batch, ctx.length, k.shape[1]
        if ctx.sequence_layout is not None:
            rows, valid = _padded_query_indices(ctx.sequence_layout, q.device)
            ids = ids[0][rows].masked_fill(~valid[..., None], 0)
            counts = counts[0][rows].masked_fill(~valid, 0)
        ids = ids[:, None].expand(-1, kv_heads, -1, -1).contiguous()
        counts = counts[:, None].expand(-1, kv_heads, -1).contiguous()
        dq, dk, dv = ctx.backward_op(
            q, k, v, grad_output.reshape_as(q).contiguous(), out, lse, ids, counts, [1, ctx.block_size],
            cu_seqlens_q=cu, cu_seqlens_kv=cu_k, layout_q="TND", layout_kv="TND", layout_sparse_pattern=0,
            residual_block_mode=1, softmax_scale=ctx.scale, mask_mode=1, softmax_precision=0,
            is_consistent_topk=False,
        )
        return (dq.reshape(batch, length, *dq.shape[1:]), dk.reshape(batch, ctx.key_length, *dk.shape[1:]),
                dv.reshape(batch, ctx.key_length, *dv.shape[1:]), None, None, None, None, None)


def _load_native():
    return native_block_sparse_attention


def _load_cann():
    """Load the official block attention forward, backward and metadata kernels."""
    package = require_package("cann_ops_transformer.ops")
    names = ("generic_block_sparse_attention", "generic_block_sparse_attention_metadata",
             "generic_block_sparse_attention_grad")
    for name in names:
        require_symbol(package, name)
    kernels = tuple(getattr(package, name) for name in names)

    def _operation(query, key, value, indices, *, block_size, scale,
        sequence_layout: CSATNDPlan | None = None):
        return _CANNBlockAttention.apply(query, key, value, indices, block_size, scale, kernels, sequence_layout)

    return _operation


def register_block_sparse_attention(registry: OpRegistry) -> None:
    """Register native and explicit official CANN block attention implementations."""
    registry.register_family("block_sparse_attention", specs=(BLOCK_SPARSE_ATTENTION,))
    registry.register_impl(BLOCK_SPARSE_ATTENTION, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
    registry.register_impl(BLOCK_SPARSE_ATTENTION, name="cann", devices=("npu",), load=_load_cann)


def block_sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, *,
    block_size: int, scale: float,
    sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute causal attention over selected complete blocks and visible tail tokens.

    Args:
        query: Query states [B, Sq, Hq, D].
        key: Key states [B, Sk, Hkv, D].
        value: Value states matching key's shape.
        indices: Document-local complete block IDs [B, Sq, K], padded with -1.
        block_size: Number of original tokens represented by one block ID.
        scale: Scale applied to the query-key product.
        sequence_lengths: Optional paired query/key document lengths for packed or CP inputs.

    Returns:
        Attention output shaped like query and detached per-head logsumexp [B, Sq, Hq].

    Notes:
        Routing IDs are nondifferentiable. Gradients propagate through Q, K and V;
        the incomplete causal tail is included independently of the selected blocks."""
    sequence_layout = None if sequence_lengths is None else causal_prefix_plan(*sequence_lengths)
    validate_inputs(query, key, value, indices, block_size, scale, sequence_layout)
    operation = _select_for_call(BLOCK_SPARSE_ATTENTION, device=query.device)
    return operation(query, key, value, indices, block_size=block_size, scale=scale,
                     sequence_layout=sequence_layout)
