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
"""Whole-block causal selection; pooling and differentiable KL remain separate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class PooledIndexerFn(Protocol):
    """Q [T,H,D], document-pooled K [sum floor(K/P),D], optional weights [T,H].

    Return INT32 token IDs [S,topk+P-1], -1 padding. Complete selected
    blocks occupy the first topk slots; the visible incomplete tail is
    appended at that fixed offset. Block order is unspecified across backends.
    Routes are discrete, without autograd; projected indexer inputs train via KL.
    """

    def __call__(self, query: torch.Tensor, pooled_key: torch.Tensor, weights: torch.Tensor | None,
                 pool_size: int, topk: int,
                 sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
        """Select complete blocks by sum_h(weights * relu(QK/sqrt(D)))."""


POOLED_INDEXER = OpSpec[PooledIndexerFn](config_key="pooled_indexer")


def validate_inputs(
    query: torch.Tensor, key: torch.Tensor, pool_size: int,
    topk: int, sequence_layout: CSATNDPlan | None = None,
) -> None:
    """Check the shared document and pooling contract before selecting an implementation."""
    if query.ndim != 3 or key.ndim != 2 or min(query.shape) < 1 or key.shape[-1] != query.shape[-1]:
        raise ValueError("pooled indexer requires nonempty SHD query and KD pooled key")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
           for n in (pool_size, topk)):
        raise ValueError("pool size and token budget must be positive integers")
    if topk % pool_size or key.shape[0] != (query.shape[0] // pool_size if sequence_layout is None
                                                    else sum(k // pool_size for k in sequence_layout.k_lengths)):
        raise ValueError("token budget must contain whole blocks and key must contain all complete pools")
    if sequence_layout is not None and query.shape[0] != sum(sequence_layout.q_lengths):
        raise ValueError("index query length does not match sparse document layout")


def _native_block_topk(scores: torch.Tensor, pool_size: int, count: int,
                       visible_prefix: bool) -> torch.Tensor:
    """Retain the source model's candidate width when equal scores are present."""
    if not visible_prefix:
        return scores.topk(count, dim=-1).indices
    # Qwen selects from the currently visible prefix, whereas GLM masks the
    # whole document bank. TopK's tie result can depend on this candidate width.
    selected = torch.full((scores.shape[0], count), -1, device=scores.device, dtype=torch.long)
    for complete in range(1, scores.shape[-1]+1):
        start, end = complete*pool_size-1, min(scores.shape[0], (complete+1)*pool_size-1)
        width = min(count, complete)
        selected[start:end, :width] = scores[start:end, :complete].topk(width, dim=-1).indices
    return selected


def native_pooled_indexer(
    query: torch.Tensor, pooled_key: torch.Tensor, weights: torch.Tensor | None,
    pool_size: int, topk: int, sequence_layout: CSATNDPlan | None = None,
) -> torch.Tensor:
    """Select whole blocks and visible tail; ties follow device TopK.

    Args:
        query: Indexer queries [tokens,heads,dim].
        pooled_key: Complete pooled keys [blocks,dim].
        weights: Optional per-query head weights [tokens,heads].
        pool_size: Number of original tokens per complete block.
        topk: Selected original-token budget, excluding the forced tail.
        sequence_layout: Document Q/K lengths and CP query offsets."""
    if sequence_layout is not None:
        outputs, key_start = [], 0
        for q_start, q_length, k_length in zip(sequence_layout.query_starts,
                                              sequence_layout.q_lengths, sequence_layout.k_lengths):
            count, offset = k_length // pool_size, k_length-q_length
            q = torch.cat((query.new_zeros((offset, *query.shape[1:])), query[q_start:q_start+q_length]))
            w = None if weights is None else torch.cat((weights.new_zeros((offset, weights.shape[1])),
                                                        weights[q_start:q_start+q_length]))
            routes = native_pooled_indexer(q, pooled_key[key_start:key_start+count], w, pool_size, topk)
            outputs.append(routes[offset:])
            key_start += count
        return torch.cat(outputs)
    length = query.shape[0]
    result = torch.full((length, topk + pool_size - 1), -1, device=query.device, dtype=torch.int32)
    offsets = torch.arange(pool_size, device=query.device)
    blocks = torch.arange(pooled_key.shape[0], device=query.device)
    selected_count = min(topk // pool_size, pooled_key.shape[0])
    with torch.no_grad():
        positions = torch.arange(length, device=query.device)
        complete = (positions + 1) // pool_size
        if selected_count:
            scores = torch.einsum("qhd,nd->qhn", query.float(), pooled_key.float())
            if weights is None:
                scores = scores.relu().sum(dim=1) * query.shape[-1] ** -0.5
            else:
                scores = (scores * query.shape[-1] ** -0.5).relu()
                scores = (scores * weights.float().unsqueeze(-1)).sum(dim=1)
            scores = scores.masked_fill(blocks[None, :] >= complete[:, None], float("-inf"))
            selected = _native_block_topk(scores, pool_size, selected_count, weights is None)
            tokens = selected.unsqueeze(-1) * pool_size + offsets
            invalid = (selected < 0) | (selected >= complete[:, None])
            tokens = tokens.masked_fill(invalid.unsqueeze(-1), -1)
            result[:, :selected_count * pool_size] = tokens.flatten(-2).to(torch.int32)
        if pool_size > 1:
            tail = complete[:, None] * pool_size + offsets[:-1]
            result[:, topk:] = tail.masked_fill(tail > positions[:, None], -1).to(torch.int32)
    return result


@torch.no_grad()
def _cann_packed_indexer(kernel, query, key, weights, pool_size, budget, layout):
    """One TND TopK launch for all saturated suffixes, retaining document-local IDs."""
    positions = layout.query_positions(query.device)
    complete = (positions + 1) // pool_size
    tokens = torch.arange(budget, device=query.device, dtype=torch.int32)
    result = torch.full((query.shape[0], budget+pool_size-1), -1, device=query.device, dtype=torch.int32)
    result[:, :budget] = torch.where(tokens[None] < complete[:, None]*pool_size, tokens[None], -1)
    query_rows, key_rows, q_lengths, k_lengths = [], [], [], []
    key_start = 0
    for start, length, key_length, offset in zip(layout.query_starts, layout.q_lengths,
                                                layout.k_lengths, layout.query_offsets):
        prefix = min(length, max(0, budget+pool_size-1-offset))
        count = key_length // pool_size
        if prefix < length:
            query_rows.append(torch.arange(start+prefix, start+length, device=query.device))
            key_rows.append(torch.arange(key_start, key_start+count, device=query.device))
            q_lengths.append(length-prefix)
            k_lengths.append(key_length)
        key_start += count
    if query_rows:
        rows, keys = torch.cat(query_rows), torch.cat(key_rows)
        suffix = causal_prefix_plan(tuple(q_lengths), tuple(k_lengths))
        cu_q, cu_k = suffix.cumulative(query.device, pool_size=pool_size)
        tail = torch.tensor([k % pool_size for k in k_lengths], device=query.device, dtype=torch.int64)
        head_weights = query.new_ones(query.shape[:2]) if weights is None else weights.to(query.dtype)
        # The legacy index layout is implicit in CANN 9.2 and is the default in newer releases.
        selected, _ = kernel(query[rows].contiguous(), key[keys, None].contiguous(),
                             head_weights[rows].contiguous(), tail, actual_seq_q=cu_q[1:], actual_seq_k=cu_k[1:],
                             topk=budget, pool_size=pool_size, layout_q="TND", layout_k="TND", mask_mode=3)
        result[rows, :budget] = selected[:, :budget]
    if pool_size > 1:
        tail = complete[:, None]*pool_size + torch.arange(pool_size-1, device=query.device)
        result[:, budget:] = tail.masked_fill(tail > positions[:, None], -1).to(torch.int32)
    return result


def _load_native():
    return native_pooled_indexer


def _load_cann():
    """Load PoolKeyIndexer and preserve token-order routing in the unsaturated prefix."""
    package = require_package("cann_ops_transformer.ops")
    require_symbol(package, "pool_key_indexer")

    @torch.no_grad()
    def _operation(query, pooled_key, weights, pool_size, topk,
        sequence_layout: CSATNDPlan | None = None):
        if sequence_layout is not None:
            return _cann_packed_indexer(package.pool_key_indexer, query, pooled_key, weights,
                                        pool_size, topk, sequence_layout)
        length, heads, _ = query.shape
        positions = torch.arange(length, device=query.device)
        complete = (positions + 1) // pool_size
        # No TopK is necessary while every visible complete block fits the budget.
        prefix = min(length, topk + pool_size - 1)
        result = torch.full((length, topk + pool_size - 1), -1,
                            device=query.device, dtype=torch.int32)
        tokens = torch.arange(topk, device=query.device, dtype=torch.int32)
        result[:prefix, :topk] = torch.where(tokens[None] < complete[:prefix, None] * pool_size,
                                                    tokens[None], -1)
        if prefix < length:
            tail_count = torch.full((1,), length % pool_size, dtype=torch.int64, device=query.device)
            head_weights = (query.new_ones((length-prefix, heads)) if weights is None
                            else weights[prefix:].to(query.dtype))
            # PoolKeyIndexer includes 1/sqrt(D) and expands selected blocks to
            # original token IDs. Right-aligned causality preserves this suffix's positions.
            selected, _ = package.pool_key_indexer(
                query[prefix:][None].contiguous(), pooled_key[None, :, None].contiguous(),
                head_weights[None].contiguous(), tail_count, topk=topk, pool_size=pool_size,
                layout_q="BSND", layout_k="BSND", mask_mode=3)
            result[prefix:, :topk] = selected[0, :, :topk]
        if pool_size > 1:
            # The kernel appends the DOCUMENT's final residual block. Training
            # also needs the visible incomplete block at EACH query position.
            offsets = torch.arange(pool_size-1, device=query.device)
            tail = complete[:, None] * pool_size + offsets
            result[:, topk:] = tail.masked_fill(tail > positions[:, None], -1).to(torch.int32)
        return result

    return _operation


def register_pooled_indexer(registry: OpRegistry) -> None:
    """Keep explicit CANN selection and an independent eager routing reference."""
    registry.register_family("pooled_indexer", specs=(POOLED_INDEXER,))
    registry.register_impl(POOLED_INDEXER, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
    registry.register_impl(POOLED_INDEXER, name="cann", devices=("npu",), load=_load_cann)


@dataclass
class PooledIndexerInputs:
    """Differentiable index operands and detached complete-block IDs."""

    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    indices: torch.Tensor
    sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None


def block_scores(
    query: torch.Tensor, pooled_key: torch.Tensor, weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score [Q,H,D] against [N,D], keeping the indexer graph differentiable."""
    scores = torch.einsum("qhd,nd->qhn", query.float(), pooled_key.float())
    scores = (scores * query.shape[-1] ** -0.5).relu()
    if weights is not None:
        scores = scores * weights.float().unsqueeze(-1)
    return scores.sum(dim=1)


def pooled_indexer(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor | None = None, *,
    pool_size: int, topk: int,
    sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> torch.Tensor:
    """Select complete causal blocks and append visible incomplete-tail token IDs.

    Args:
        query: Indexer query states [Sq, H, D].
        key: Pooled indexer key states [K, D].
        weights: Optional head weights [Sq, H] applied after rectifying head scores.
        pool_size: Number of original tokens in one pooled key.
        topk: Token budget reserved for selected complete blocks.
        sequence_lengths: Optional paired query/key document lengths for packed or CP inputs.

    Returns:
        Document-local token IDs [Sq, topk + pool_size - 1], with invalid slots set to -1.

    Notes:
        The discrete routing result has no gradient. Block order can differ across
        backends; the indexer KL path supplies the differentiable training objective."""
    sequence_layout = None if sequence_lengths is None else causal_prefix_plan(*sequence_lengths)
    validate_inputs(query, key, pool_size, topk, sequence_layout)
    operation = _select_for_call(POOLED_INDEXER, device=query.device)
    return operation(query, key, weights, pool_size, topk, sequence_layout)


@torch.no_grad()
def select_block_routes(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor | None,
                        pool_size: int, topk: int,
                        sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
                        ) -> torch.Tensor:
    """Return only discrete block IDs, so checkpoint caching retains no KL operands."""
    if sequence_lengths is not None:
        routes = pooled_indexer(query[0], key[0], None if weights is None else weights[0],
                                pool_size=pool_size, topk=topk, sequence_lengths=sequence_lengths)
        routes = routes[None, :, :topk:pool_size]
    else:
        routes = torch.stack([
            pooled_indexer(query[b], key[b], None if weights is None else weights[b],
                           pool_size=pool_size, topk=topk)[:, :topk:pool_size]
            for b in range(query.shape[0])
        ])
    return torch.where(routes >= 0, routes // pool_size, -1).contiguous()


def prepare_block_routes(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor | None,
                         pool_size: int, topk: int,
                         sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
                         *, selection: Callable[..., torch.Tensor] | None = None,
                         ) -> PooledIndexerInputs:
    """Select routes while keeping replayed operands connected to the current KL graph."""
    select = select_block_routes if selection is None else selection
    indices = select(query, key, weights, pool_size, topk, sequence_lengths)
    if weights is None:
        weights = torch.ones(query.shape[:-1], device=query.device, dtype=torch.float32)
    return PooledIndexerInputs(query, key, weights, indices, sequence_lengths)
