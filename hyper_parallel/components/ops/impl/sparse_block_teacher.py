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
"""Detached teacher from original-token main-attention probabilities."""
from __future__ import annotations

from typing import Callable, Protocol

import torch

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan
from hyper_parallel.components.functional.sparse_lightning_indexer_kl_loss_grad import gather_selected_keys

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class SparseBlockTeacherFn(Protocol):
    """Compute detached FP32 mass per complete block, in the original route order."""

    def __call__(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor, indices: torch.Tensor,
                 *, pool_size: int, scale: float, sequence_layout: CSATNDPlan | None) -> torch.Tensor:
        """Return unnormalized masses for the local heads before TP reduction."""


SPARSE_BLOCK_TEACHER = OpSpec[SparseBlockTeacherFn](config_key="sparse_block_teacher")


def _sparse_routes(indices, pool_size, sequence_layout):
    """Compact visible complete blocks and retain the inverse mapping for the student."""
    positions = (torch.arange(indices.shape[1], device=indices.device) if sequence_layout is None
                 else sequence_layout.query_positions(indices.device))
    valid = (indices >= 0) & (indices < ((positions + 1) // pool_size)[None, :, None])
    sentinel = torch.iinfo(torch.int32).max
    ordered, order = indices.masked_fill(~valid, sentinel).sort(-1)
    ordered.masked_fill_(ordered == sentinel, 0)
    offsets = torch.arange(pool_size, dtype=torch.int32, device=indices.device)
    tokens = (ordered[..., None] * pool_size + offsets).flatten(-2).unsqueeze(-2)
    # A row without complete blocks uses a single dummy key and is masked out below.
    lengths = (valid.sum(-1, keepdim=True, dtype=torch.int32) * pool_size).clamp_min(1)
    return tokens, lengths, order, valid


def _load_cann():
    """Bind both optional operators only when the CANN backend is requested."""
    package = require_package("cann_ops_transformer")
    require_symbol(package, "sparse_flash_mla_softmax_l1_norm")
    require_symbol(package, "sparse_flash_mla_softmax_l1_norm_metadata")
    norm = package.sparse_flash_mla_softmax_l1_norm
    metadata = package.sparse_flash_mla_softmax_l1_norm_metadata

    def _operation(query, key, lse, indices, *, pool_size, scale, sequence_layout):
        batch, max_q, heads, dim = query.shape
        max_k = key.shape[1]
        if dim != 512 or key.shape[2] != 1 or not 1 <= heads <= 128:
            raise ValueError("CANN sparse block teacher requires D=512, one KV head and 1 to 128 query heads")
        if (query.dtype not in (torch.float16, torch.bfloat16) or query.dtype != key.dtype
                or lse.dtype != torch.float32 or indices.dtype != torch.int32):
            raise ValueError("CANN sparse block teacher requires matching FP16/BF16 Q/K, FP32 LSE and INT32 IDs")

        tokens, lengths, order, valid = _sparse_routes(indices, pool_size, sequence_layout)
        lse = lse.unsqueeze(1)
        options = {"layout_q": "BSND", "layout_k": "BSND", "mask_mode": 0, "cmp_ratio": 1}
        if sequence_layout is not None:
            cu_q, cu_k = sequence_layout.cumulative(query.device, torch.int32)
            options.update(layout_q="TND", layout_k="TND", cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
            batch = len(sequence_layout.q_lengths)
            max_q, max_k = max(sequence_layout.q_lengths), max(sequence_layout.k_lengths)
            query, key, lse = query.squeeze(0), key.squeeze(0), lse.squeeze(0)
            tokens, lengths = tokens.squeeze(0), lengths.squeeze(0)
        options.update(topk_length=lengths, max_seqlen_k=max_k)
        meta = metadata(heads, 1, dim, batch_size=batch, max_seqlen_q=max_q, topk=tokens.shape[-1], **options)
        probs = norm(query.contiguous(), key.contiguous(), lse.contiguous(), sparse_indices=tokens,
                     metadata=meta, softmax_scale=scale, **options)
        # Release the token-wide buffers before allocating the block-shaped result.
        del tokens
        mass = probs.reshape(*indices.shape, pool_size).sum(-1)
        del probs
        return torch.empty_like(mass).scatter_(-1, order, mass).masked_fill_(~valid, 0)

    return _operation


def register_sparse_block_teacher(registry: OpRegistry) -> None:
    """Keep teacher selection independent of the student KL backend.

    Args:
        registry: Registry to populate before sealing the operator catalog.
    """
    registry.register_family("sparse_block_teacher", specs=(SPARSE_BLOCK_TEACHER,))
    registry.register_impl(SPARSE_BLOCK_TEACHER, name="native", devices=("cpu", "cuda", "npu"),
                           load=lambda: _native_mass)
    registry.register_impl(SPARSE_BLOCK_TEACHER, name="cann", devices=("npu",), load=_load_cann)


def _validate_teacher_inputs(query, key, lse, indices, sequence_layout):
    """Validate original-token teacher shapes for local and packed inputs."""
    if query.ndim != 4 or key.ndim != 4 or (sequence_layout is None and query.shape[:2] != key.shape[:2]):
        raise ValueError("teacher Q/K must be BSHD with matching batch and sequence")
    batch, length, heads, dim = query.shape
    if key.shape[2] < 1 or heads % key.shape[2] or key.shape[-1] != dim or lse.shape != (batch, length, heads):
        raise ValueError("teacher head dimensions or LSE shape do not match main attention")
    if indices.ndim != 3 or indices.shape[:2] != (batch, length):
        raise ValueError("teacher complete block indices must have shape [B,S,K]")
    if any(t.device != query.device for t in (key, lse, indices)):
        raise ValueError("teacher inputs must share a device")
    if sequence_layout is not None:
        sequence_layout.validate_shape(query, key)


def _native_mass(query, key, lse, indices, *, pool_size, scale, sequence_layout):
    """Evaluate original-token scores with a bounded temporary score buffer."""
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
    return result


def _teacher_query_tiles(length: int, prefix_length: int, prefix_tile: int) -> list[tuple[int, int, bool]]:
    """Keep prefix reuse within a document and tile saturated rows independently."""
    tiles = [(start, min(start + prefix_tile, prefix_length), True)
             for start in range(0, prefix_length, prefix_tile)]
    tiles.extend((start, min(start + 16, length), False) for start in range(prefix_length, length, 16))
    return tiles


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
        sequence_layout: Optional document lengths and right-aligned query offsets.
        head_reduce: Optional SUM of unnormalized head contributions in the same block order.

    Returns:
        Detached FP32 teacher [B,S,K], normalized over complete blocks after
        averaging heads. Rows without complete blocks are zero.

    Notes:
        Use the same routing, Q/K, scale, mask and implicit tail as the main attention.
        CANN accepts shared D512 keys and operates on all local query rows in one call.
    """
    _validate_teacher_inputs(query, key, lse, indices, sequence_layout)
    if not isinstance(pool_size, int) or isinstance(pool_size, bool) or pool_size < 1:
        raise ValueError("teacher pool_size must be a positive integer")
    if indices.shape[-1] == 0 or query.numel() == 0:
        return torch.zeros_like(indices, dtype=torch.float32)
    operation = _select_for_call(SPARSE_BLOCK_TEACHER, device=query.device)
    result = operation(query, key, lse, indices, pool_size=pool_size, scale=scale, sequence_layout=sequence_layout)
    if head_reduce is not None:
        result = head_reduce(result)
    return result / result.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
