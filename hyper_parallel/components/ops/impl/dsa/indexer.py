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
"""Causal TopK selection for the DeepSeek V4.1 DSA Indexer."""

from __future__ import annotations

from functools import partial
from typing import Protocol

import torch

from hyper_parallel.components.ops.impl.dsa._dsa_indexer import dsa_indexer as fused_packed_indexer
from hyper_parallel.components.ops.impl.dsa._lightning_indexer import (
    lightning_indexer,
    sort_key_indices,
    validate_indexer_tensors,
)

from ..._dependency import load_cann, require_package, require_symbol
from ...factory import _select_for_call
from ...registry import OpRegistry
from ...spec import OpSpec
from ._utils import ReduceSum, batched_matmul, needs_symbolic_matmul_workaround, packed_segments, query_chunks
from .layout import DsaQueryLayout


class DsaIndexerFn(Protocol):
    """Select causal compressed keys using the DeepSeek indexer score.

    Compute weighted head sums of ReLU query-key dot products, apply logical
    document and causal visibility, then retain TopK keys sorted by key ID.
    Unused result slots contain -1. Optional reduce_sum combines partial head
    scores before selection. Discrete key selection has no gradient.
    """

    def __call__(
        self, x: torch.Tensor, key: torch.Tensor, merge_weight: torch.Tensor, *,
        layout: DsaQueryLayout, sparse_count: int, query_chunk_size: int = 256,
        reduce_sum: ReduceSum | None = None,
    ) -> torch.Tensor:
        """Return int32 key IDs for each query.

        Args:
            x: Indexer queries [batch, query_length, heads, head_dim].
            key: Compressed indexer keys [batch, key_length, head_dim].
            merge_weight: Per-query indexer head weights [batch, query_length, heads].
            layout: Logical document geometry and compressed-key visibility bounds.
            sparse_count: Requested number of selected keys per query.
            query_chunk_size: Query rows processed together by the native reference.
            reduce_sum: Optional callback combining partial scores before selection.

        Returns:
            Sorted int32 compressed-key IDs [batch, query_length, min(sparse_count, key_length)],
            padded with -1 for unavailable visible keys.
        """


def dsa_indexer(
    x: torch.Tensor,
    key: torch.Tensor,
    merge_weight: torch.Tensor,
    *,
    layout: DsaQueryLayout,
    sparse_count: int,
    query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Select causal compressed keys and return sorted int32 IDs.

    Args:
        x: Indexer queries [batch, query_length, heads, head_dim].
        key: Compressed indexer keys [batch, key_length, head_dim].
        merge_weight: Per-query indexer head weights [batch, query_length, heads].
        layout: Logical document geometry and compressed-key visibility bounds.
        sparse_count: Requested number of selected keys per query.
        query_chunk_size: Query rows processed together by the native reference.
        reduce_sum: Optional callback combining partial scores before selection.

    Returns:
        Sorted int32 compressed-key IDs [batch, query_length, min(sparse_count, key_length)],
            padded with -1 for unavailable visible keys.

    Notes:
        Select causal compressed keys using the DeepSeek indexer score.

        Compute weighted head sums of ReLU query-key dot products, apply logical
        document and causal visibility, then retain TopK keys sorted by key ID.
        Unused result slots contain -1. Optional reduce_sum combines partial head
        scores before selection. Discrete key selection has no gradient.
    """
    implementation = _select_for_call(DSA_INDEXER, device=x.device)
    return implementation(
        x,
        key,
        merge_weight,
        layout=layout,
        sparse_count=sparse_count,
        query_chunk_size=query_chunk_size,
        reduce_sum=reduce_sum,
    )


DSA_INDEXER = OpSpec[DsaIndexerFn](config_key='dsa_indexer', variant='compressed_causal_topk')


class PackedDsaIndexerFn(Protocol):
    """Select document-local keys from packed, right-aligned causal indexer scores.

    For each packed document, form weighted sums of ReLU head-wise dot
    products and select TopK visible keys. Indices use document-local key
    coordinates with -1 padding; the score-ranked order need not be key-sorted.
    Return the flattened input states alongside the discrete selection.
    """

    def __call__(
        self, x: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        query_ends: torch.Tensor | tuple | None, key_ends: torch.Tensor | tuple | None, sparse_count: int,
        *, segments: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return right-aligned causal TopK with -1 padding, followed by TND states and TN weights.

        Args:
            x: Indexer queries in BSND layout before flattening batch and sequence.
            key: Indexer keys in BSND layout, with a singleton key-head axis.
            weights: Indexer head weights before flattening batch and sequence.
            query_ends: Cumulative query document ends after flattening.
            key_ends: Cumulative key document ends for the same documents.
            sparse_count: Requested number of keys per query.
            segments: Optional routed CP key prefixes.

        Returns:
            A tuple of int32 IDs [total_queries, 1, sparse_count], flattened TND queries, TND keys and TN
            head weights.
        """


DSA_PACKED_INDEXER = OpSpec[PackedDsaIndexerFn](config_key='dsa_indexer', variant='packed_causal_topk')


def dsa_indexer_packed(
    x: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...] | None,
    key_ends: torch.Tensor | tuple[int, ...] | None,
    sparse_count: int,
    *,
    segments: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return right-aligned causal TopK with -1 padding, followed by TND states and TN weights.

    Args:
        x: Indexer queries in BSND layout before flattening batch and sequence.
        key: Indexer keys in BSND layout, with a singleton key-head axis.
        weights: Indexer head weights before flattening batch and sequence.
        query_ends: Cumulative query document ends after flattening.
        key_ends: Cumulative key document ends for the same documents.
        sparse_count: Requested number of keys per query.
        segments: CP query ranges and physical key prefixes in worker order, replacing both cumulative ends.

    Returns:
        A tuple of int32 IDs [total_queries, 1, sparse_count], flattened TND queries, TND keys and TN
        head weights.

    Notes:
        Select document-local keys from packed, right-aligned causal indexer scores.

        For each packed document, form weighted sums of ReLU head-wise dot
        products and select TopK visible keys. Indices use document-local key
        coordinates with -1 padding; the score-ranked order need not be key-sorted.
        Return the flattened input states alongside the discrete selection.
    """
    operation = _select_for_call(DSA_PACKED_INDEXER, device=x.device)
    if segments is not None:
        if query_ends is not None or key_ends is not None:
            raise ValueError("Routed DSA segments replace cumulative query and key ends")
        return operation(x, key, weights, None, None, sparse_count, segments=segments)
    if query_ends is None or key_ends is None:
        raise ValueError("Packed DSA requires both query and key ends")
    return operation(x, key, weights, query_ends, key_ends, sparse_count)


def _native_packed_indexer(
    x: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
    query_ends: torch.Tensor | tuple | None, key_ends: torch.Tensor | tuple | None, sparse_count: int,
    *, segments: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select causal document-local keys and return flattened indexer inputs."""
    query, key, weights = (tensor.flatten(0, 1) for tensor in (x, key, weights))
    indices = []
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        ranges = packed_segments(query_ends, key_ends) if segments is None else (row[:4] for row in segments)
        for qs, qe, ks, ke in ranges:
            keys = key[ks:ke, 0].float()
            count = min(sparse_count, keys.shape[0])
            key_pos = torch.arange(keys.shape[0], device=x.device)
            for start in range(qs, qe, 128):
                end = min(start + 128, qe)
                q_pos = torch.arange(start, end, device=x.device) - qe + ke - ks
                scores = (query[start:end].float() @ keys.T).relu()
                scores = (scores * weights[start:end].float().unsqueeze(-1)).sum(dim=1)
                scores = scores.masked_fill(key_pos[None, :] > q_pos[:, None], -torch.inf)
                values, ids = scores.topk(count, dim=-1)
                ids = ids.masked_fill(~values.isfinite(), -1).to(torch.int32)
                indices.append(torch.nn.functional.pad(ids, (0, sparse_count - count), value=-1))
    return torch.cat(indices).unsqueeze(1), query, key, weights


def _load_packed_indexer() -> PackedDsaIndexerFn:
    kernels = require_package("cann_ops_transformer.ops")
    require_symbol(kernels, "lightning_indexer")
    require_symbol(kernels, "lightning_indexer_metadata")
    return fused_packed_indexer


def _validate_indexer_inputs(
    query: torch.Tensor, key: torch.Tensor, merge_weight: torch.Tensor, layout: DsaQueryLayout, chunk_size: int,
) -> None:
    """Validate compressed indexer tensor layouts and query chunk size."""
    compress_ratio = layout.compress_ratio
    if compress_ratio <= 0:
        raise ValueError(f"compress_ratio must be positive, got {compress_ratio}")
    if chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {chunk_size}")
    if query.ndim != 4:
        raise ValueError(f"Indexer query must have shape [B, Q, H, D], got {tuple(query.shape)}")
    batch_size, _, _, head_dim = query.shape
    if key.ndim != 3 or key.shape[::2] != (batch_size, head_dim):
        raise ValueError(
            "compressed index key must have shape [batch, compressed_sequence, head_dim]"
        )
    if merge_weight.shape != query.shape[:3]:
        raise ValueError(
            f"merge_weight must have shape {tuple(query.shape[:3])}, got {tuple(merge_weight.shape)}"
        )
    if layout.minimum_key_indices is not None and layout.minimum_key_indices.shape != query.shape[:2]:
        raise ValueError("minimum_key_indices must have shape [batch, query]")


@torch.library.custom_op("hyper_parallel::chunked_indexer", mutates_args=())
def _chunked_indexer(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, upper: torch.Tensor,
    lower: torch.Tensor | None, sparse_count: int, chunk_size: int,
) -> torch.Tensor:
    """Evaluate the native loop with this invocation's row count and document bounds."""
    return native_dsa_indexer(
        query, key, weights, layout=DsaQueryLayout(causal_upper=upper, minimum_key_indices=lower),
        sparse_count=sparse_count, query_chunk_size=chunk_size,
    )


@_chunked_indexer.register_fake
def _chunked_indexer_fake(query, key, weights, upper, lower, sparse_count, chunk_size):
    del weights, upper, lower, chunk_size
    width = torch.sym_min(sparse_count, key.shape[1])
    return query.new_empty((*query.shape[:2], width), dtype=torch.int32)


@torch.no_grad()
def native_dsa_indexer(
    x: torch.Tensor, key: torch.Tensor, merge_weight: torch.Tensor, *,
    layout: DsaQueryLayout, sparse_count: int, query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Reference ratio-aware causal TopK over a compressed key bank."""
    query = x
    _validate_indexer_inputs(query, key, merge_weight, layout, query_chunk_size)
    batch_size, sequence_length = query.shape[:2]
    compressed_length = key.shape[1]
    width = layout.output_layout[1] if layout.output_layout else compressed_length
    # A Python min would specialize the graph to one side of the first batch's TopK threshold.
    top_k = torch.sym_min(sparse_count, width) if isinstance(width, torch.SymInt) else min(sparse_count, width)
    if width < compressed_length:
        raise ValueError("Global key length cannot be shorter than the physical Index K bank")
    if top_k <= 0 or sequence_length == 0 or compressed_length == 0:
        return query.new_full((batch_size, sequence_length, max(top_k, 0)), -1, dtype=torch.int32)
    global_positions = layout.key_global_positions(query.device) if layout.key_global_positions else None
    if layout.output_layout is not None and global_positions is None:
        raise ValueError("Compact native TopK requires global key positions")

    visible_keys, minimum_key_indices = layout.compressed_bounds(query)
    # Unrolling a symbolic number of chunks would guard on the first pack's
    # chunk count. Keep the bounds themselves as inputs to the native loop.
    if isinstance(sequence_length, torch.SymInt) and reduce_sum is None and global_positions is None:
        return _chunked_indexer(
            query, key, merge_weight, visible_keys, minimum_key_indices, sparse_count, query_chunk_size,
        )
    key_fp32 = key.float().transpose(1, 2).unsqueeze(1)
    key_positions = torch.arange(compressed_length, device=query.device).view(1, 1, -1)
    matmul = batched_matmul if needs_symbolic_matmul_workaround(compressed_length) else torch.matmul
    selected_chunks = []
    for start, end in query_chunks(sequence_length, query_chunk_size):
        # SAC may retain the matmul result; do not mutate its cached tensor.
        scores = matmul(query[:, start:end].float(), key_fp32).relu()
        scores = (scores * merge_weight[:, start:end].float().unsqueeze(-1)).sum(dim=2)
        if reduce_sum is not None:
            scores = reduce_sum(scores)
        # Bounds are [1, S]; slice the query axis so the mask covers this chunk.
        visible = visible_keys[:, start:end].unsqueeze(-1)
        scores.masked_fill_(key_positions >= visible, float("-inf"))
        if minimum_key_indices is not None:
            minimum = minimum_key_indices[:, start:end].unsqueeze(-1)
            scores.masked_fill_(key_positions < minimum, float("-inf"))
        if global_positions is not None:
            # Restore the original score slots before TopK to preserve tie breaking on compact CP banks.
            full_scores = scores.new_full((*scores.shape[:-1], width), float("-inf"))
            full_scores.index_copy_(-1, global_positions, scores)
            scores = full_scores
        top = scores.topk(top_k, dim=-1, sorted=False)
        indices = top.indices.masked_fill(~torch.isfinite(top.values), width)
        indices = sort_key_indices(indices, width)
        indices = indices.masked_fill(indices == width, -1)
        selected_chunks.append(indices.to(torch.int32))
    return torch.cat(selected_chunks, dim=1)


def _indexer_input_error(x: torch.Tensor, layout: DsaQueryLayout, reduce_sum: ReduceSum | None) -> str | None:
    """Explain why the LI V2 candidate cannot represent this call."""
    if (layout.head_sharded or layout.candidate_pool or x.dtype != torch.bfloat16 or x.shape[-1] != 128
            or layout.segments is None or reduce_sum is not None):
        return "LI V2 requires BF16 D=128, document segments and no TP score reduction"
    return None


@torch.no_grad()
def _cann_indexer(
    x: torch.Tensor, key: torch.Tensor, merge_weight: torch.Tensor, *,
    layout: DsaQueryLayout, sparse_count: int, query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Select compressed causal TopK keys with the CANN LI V2 kernel."""
    reason = _indexer_input_error(x, layout, reduce_sum)
    if reason is not None:
        raise ValueError(reason)
    del reduce_sum
    _validate_indexer_inputs(x, key, merge_weight, layout, query_chunk_size)
    validate_indexer_tensors(x, key, merge_weight)
    width = layout.output_layout[1] if layout.output_layout else key.shape[1]
    return lightning_indexer(x, key, merge_weight, layout.compress_ratio, min(sparse_count, width),
                             layout.segments, output_layout=layout.output_layout)


def register_dsa_indexer(registry: OpRegistry) -> None:
    """Register the compressed causal TopK contract and its implementations."""
    registry.register_family("dsa_indexer", specs=(DSA_INDEXER, DSA_PACKED_INDEXER))
    registry.register_impl(
        DSA_INDEXER, name="native", devices=("cpu", "cuda", "npu"), load=lambda: native_dsa_indexer,
    )
    registry.register_impl(
        DSA_INDEXER, name="cann", devices=("npu",), load=partial(load_cann, _cann_indexer, "lightning_indexer"),
    )
    registry.register_impl(
        DSA_PACKED_INDEXER, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_packed_indexer,
    )
    registry.register_impl(
        DSA_PACKED_INDEXER, name="cann", devices=("npu",),
        load=_load_packed_indexer,
    )
