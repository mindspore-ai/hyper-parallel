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
from collections.abc import Callable
from typing import Any, Protocol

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
from ..gemm import decode_operand, kernel_symbol, require_quantized_inference
from ..quantization import QuantTensor


class SelectTopKFn(Protocol):
    """Discrete row-wise Top-K with explicit bounds, offsets and padding values."""

    def __call__(self, x: torch.Tensor, topk: int, **options: Any) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return optional values and indices without an autograd graph."""


DSA_TOPK = OpSpec[SelectTopKFn](config_key="dsa_indexer", variant="topk")


@torch.no_grad()
def _native_topk(x, topk, *, begin=None, end=None, indices_type=torch.int32,
                 sorted_index=False, hint=None, output_indices=None, output_indices_offset=None,
                 index_out_of_bounds_fill_value=2147483647, value_out_of_bounds_fill_value=-float("inf"),
                 return_value=True, abort_when_nan_found=True, **options):
    """Select row-wise top-k values and indices with bounds, offsets and padding."""
    sort_values = options.pop("sorted", False)
    if options:
        raise TypeError(f"Unexpected Top-K options: {tuple(options)}")
    if begin is not None or hint is not None:
        raise NotImplementedError("DeepSelect reserves begin/hint; neither is currently supported")
    if sort_values and sorted_index:
        raise ValueError("value sorting and index sorting are mutually exclusive")
    values = x.new_full((x.shape[0], topk), value_out_of_bounds_fill_value)
    indices = torch.full((x.shape[0], topk), index_out_of_bounds_fill_value, dtype=indices_type, device=x.device)
    for row in range(x.shape[0]):
        length = x.shape[1] if end is None else int(end[row])
        source = x[row, :length]
        if source.isnan().any():
            if abort_when_nan_found:
                raise ValueError("NaN in Top-K input")
            raise NotImplementedError("NaN fallback is backend-specific and has no portable value result")
        count = min(topk, length)
        selected_values, selected = source.topk(count, sorted=sort_values)
        if sorted_index:
            order = selected.argsort()
            selected, selected_values = selected[order], selected_values[order]
        values[row, :count] = selected_values
        offset = 0 if output_indices_offset is None else output_indices_offset[row]
        indices[row, :count] = selected.to(indices_type) + offset
    if output_indices is not None:
        output_indices.copy_(indices)
        indices = output_indices
    return values if return_value else None, indices


def _load_select() -> SelectTopKFn:
    """Load DeepSelect and adapt its stride and output buffer conventions."""
    kernels = require_package("deep_select")
    require_symbol(kernels, "topk")
    require_symbol(kernels, "get_stride_requirement")

    @torch.no_grad()
    def run(x: Any, topk: Any, **options: Any) -> Any:
        """Align row storage without changing the logical vocabulary width."""
        alignment, _ = kernels.get_stride_requirement()
        columns = (x.shape[-1] * x.element_size() + alignment - 1) // alignment * alignment // x.element_size()
        if x.stride(-1) != 1 or x.stride(0) * x.element_size() % alignment:
            padded = torch.nn.functional.pad(x.contiguous(), (0, columns - x.shape[-1]), value=-float("inf"))
            x = padded[:, :x.shape[-1]]
        translations = {"output_indices": "output_idx", "output_indices_offset": "output_idx_offset",
                        "index_out_of_bounds_fill_value": "idx_oob_fill_value",
                        "value_out_of_bounds_fill_value": "value_oob_fill_value"}
        settings = {translations.get(name, name): value for name, value in options.items()}
        settings.setdefault("indices_type", torch.int32)
        return kernels.topk(x, topk, **settings)

    return run


def deep_select_stride_requirement() -> tuple[int, int]:
    """Return the optional backend's input/output row-stride requirements in bytes."""
    kernels = require_package("deep_select")
    require_symbol(kernels, "get_stride_requirement")
    return kernels.get_stride_requirement()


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
    *, segments: tuple | None = None, _selection=None,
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
                values, ids = (scores.topk(count, dim=-1) if _selection is None
                               else _selection(scores, count))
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


@torch.no_grad()
def native_dsa_indexer(
    x: torch.Tensor, key: torch.Tensor, merge_weight: torch.Tensor, *,
    layout: DsaQueryLayout, sparse_count: int, query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None, _selection: Callable | None = None,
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
        if _selection is None:
            values, indices = scores.topk(top_k, dim=-1, sorted=False)
        else:
            values, indices = _selection(scores.reshape(-1, width), top_k)
            values, indices = (value.reshape(*scores.shape[:-1], top_k) for value in (values, indices))
        indices = indices.masked_fill(~torch.isfinite(values), width)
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


def _load_select_indexer(packed=False):
    select = _load_select()
    implementation = _native_packed_indexer if packed else native_dsa_indexer

    def run(*args: Any, **kwargs: Any) -> Any:
        """Apply the operator contract using the selected implementation."""
        return implementation(*args, **kwargs, _selection=lambda scores, count: select(scores, count, sorted=True))

    return run


class MqaLogitsFn(Protocol):
    """Score selected KV row intervals; each output row starts at its interval's first key."""

    def __call__(
        self,
        q: QuantTensor,
        kv: QuantTensor,
        weights: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        max_length: int,
    ) -> torch.Tensor:
        """Return BF16 [tokens,max_length], with -inf outside each valid prefix."""


DSA_MQA = OpSpec[MqaLogitsFn](config_key="dsa_indexer", variant="quantized_mqa")


def _query(q):
    data, scale = q
    tokens, heads = data.shape[0], data.shape[-2]
    values = decode_operand((data.reshape(-1, data.shape[-1]), scale.reshape(tokens * heads, -1)))
    return values.reshape(tokens, heads, -1)


def _mask_prefix(output, lengths):
    return output.masked_fill(
        torch.arange(output.shape[-1], device=output.device) >= lengths.reshape(-1, 1), -float("inf")
    )


def native_mqa(
    q: QuantTensor, kv: QuantTensor, weights: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, max_length: int
) -> torch.Tensor:
    """Compute ReLU head scores and accumulate them in BF16 head order.

    Args:
        q: Quantized query data and scales.
        kv: Quantized key data and scales.
        weights: Per-query head weights.
        starts: First valid key index per query.
        ends: Exclusive end of each query interval.
        max_length: Width of the compressed output.

    Returns:
        BF16 scores padded with negative infinity.
    """
    require_quantized_inference(q, kv, weights)
    query, keys = _query(q), decode_operand(kv)
    result = torch.full((query.shape[0], max_length), -float("inf"), dtype=torch.bfloat16, device=query.device)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist())):
        scores = (query[row] @ keys[start:end].T).relu().to(result.dtype)
        total = torch.zeros_like(result[row, : end - start])
        # DeepGEMM rounds both the rectified scores and each head's fused accumulation to BF16.
        for score, weight in zip(scores, weights[row]):
            total = (total.float() + score.float() * weight.float()).to(result.dtype)
        result[row, : end - start] = total
    return result


def load_mqa() -> MqaLogitsFn:
    """Load unpaged quantized MQA scoring and define its unwritten tail values."""
    kernel = kernel_symbol(require_package("deep_gemm"), "fp8_fp4_mqa_logits")

    def run(q: Any, kv: Any, weights: Any, starts: Any, ends: Any, max_length: Any) -> Any:
        """Apply the operator contract using the selected implementation."""
        require_quantized_inference(q, kv, weights)
        return _mask_prefix(kernel(q, kv, weights, starts, ends, max_length), ends - starts)

    return run


def register_dsa_indexer(registry: OpRegistry) -> None:
    """Register the compressed causal TopK contract and its implementations."""
    registry.register_family("dsa_indexer", specs=(DSA_INDEXER, DSA_PACKED_INDEXER, DSA_TOPK, DSA_MQA))
    registry.register_impl(DSA_MQA, name="native", devices=("cpu", "cuda", "npu"), load=lambda: native_mqa)
    registry.register_impl(DSA_MQA, name="deep_gemm", devices=("npu",), load=load_mqa)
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
    registry.register_impl(DSA_TOPK, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_topk)
    registry.register_impl(DSA_TOPK, name="deep_select", devices=("npu",), load=_load_select)
    registry.register_impl(DSA_INDEXER, name="deep_select", devices=("npu",), load=_load_select_indexer)
    registry.register_impl(DSA_PACKED_INDEXER, name="deep_select", devices=("npu",),
                           load=lambda: _load_select_indexer(packed=True))


def mqa_logits(q: QuantTensor, kv: QuantTensor, weights: torch.Tensor, starts: torch.Tensor,
               ends: torch.Tensor, max_length: int) -> torch.Tensor:
    """Compute quantized head-reduced MQA scores in compressed per-query intervals.

    Args:
        q: Quantized query data and scales.
        kv: Quantized key data and scales.
        weights: Head or routing weights as required by the operator.
        starts: First valid key position per query.
        ends: Exclusive end of each query interval.
        max_length: Maximum key span in the result.

    Returns:
        BF16 head-reduced logits with negative infinity outside each query interval.

    Notes:
        Quantized inputs follow the data and scale layout accepted by the backend.
        Rectified scores and the running weighted sum are rounded to BF16 in head order.
    """
    return _select_for_call(DSA_MQA, device=q[0].device)(q, kv, weights, starts, ends, max_length)


def deep_select_topk(x: torch.Tensor, topk: int, **options: Any) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return optional values and indices without an autograd graph.

    Args:
        x: Input tensor or encoded data and scale pair, according to the contract.
        topk: Number of selected keys.
        options: Operator-specific keyword options.

    Returns:
        Selected values and source indices.

    Notes:
        The selection operates on the last axis.
    """
    return _select_for_call(DSA_TOPK, device=x.device)(x, topk, **options)
