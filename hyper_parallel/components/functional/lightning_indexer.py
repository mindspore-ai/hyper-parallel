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
"""LightningIndexer V2 adapter for document-local causal TopK selection."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable

import torch

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, csa_tnd_plan

if TYPE_CHECKING:
    from hyper_parallel.distributed.context_parallel.sequence_dispatch import RowIndexCache, RowIndexPlan


# Float32 represents every integer up to this inclusive bound exactly.
_FP32_EXACT_INT_LIMIT = 1 << 24


def validate_indexer_tensors(query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor) -> None:
    """Check logical tensor relationships before packing Indexer or KL inputs.

    Native operators validate their hardware-specific dtype and shape limits.

    Args:
        query: Indexer query [batch, queries, heads, dimension].
        key: Indexer key bank [batch, keys, dimension].
        weights: Per-query head weights [batch, queries, heads].

    Raises:
        ValueError: Tensor layouts, devices or query/key dtypes disagree.
    """
    if query.ndim != 4:
        raise ValueError(f"Indexer query must have shape [B, Q, H, D], got {tuple(query.shape)}")
    if key.ndim != 3 or key.shape[::2] != (query.shape[0], query.shape[-1]):
        raise ValueError(f"Indexer key must have shape [B, K, D] matching Q, got Q={tuple(query.shape)}, "
                         f"K={tuple(key.shape)}")
    if weights.shape != query.shape[:3]:
        raise ValueError(f"Indexer weights must have shape {tuple(query.shape[:3])}, got {tuple(weights.shape)}")
    if key.device != query.device or weights.device != query.device:
        raise ValueError(f"Indexer Q/K/weights must share a device, got {query.device}, {key.device}, {weights.device}")
    if key.dtype != query.dtype:
        raise ValueError(f"Indexer Q/K must share a dtype, got {query.dtype} and {key.dtype}")


def sort_key_indices(indices: torch.Tensor, maximum: int) -> torch.Tensor:
    """Sort key IDs without losing integer precision or changing their dtype.

    Args:
        indices: Integer key IDs in [-1, maximum], including any sentinel.
        maximum: A shape-derived upper bound; does not synchronize the device.
    """
    if maximum <= _FP32_EXACT_INT_LIMIT:
        return indices.float().sort(dim=-1).values.to(indices.dtype)
    return indices.sort(dim=-1).values


@lru_cache(maxsize=1)
def _load_indexer_op() -> Callable[..., Any]:
    """Import the LI V2 entry only when fused selection is requested."""
    # Keep the optional NPU extension out of CPU and eager-only imports.
    try:
        from cann_ops_transformer import (  # pylint: disable=import-outside-toplevel
            lightning_indexer as lightning_indexer_op,
        )
    except ImportError as err:
        raise RuntimeError(
            "use_fused_ops=True requires cann_ops_transformer.lightning_indexer (LI V2). "
            "See hyper_parallel/components/functional/README.md for ops-transformer installation, "
            "environment setup and tested versions."
        ) from err
    if callable(lightning_indexer_op):
        dispatcher_op = getattr(torch.ops.cann_ops_transformer, "lightning_indexer", None)
        if dispatcher_op is not None:
            return dispatcher_op
    return lightning_indexer_op


@lru_cache(maxsize=1)
def _load_indexer_metadata_op() -> Callable[..., Any]:
    """Import the optional LI scheduling entry only when it will be used."""
    # The verified 910B kernel computes its own split and does not read metadata.
    try:
        from cann_ops_transformer import lightning_indexer_metadata  # pylint: disable=import-outside-toplevel
    except ImportError as err:
        raise RuntimeError(
            "use_fused_ops=True requires cann_ops_transformer.lightning_indexer_metadata on this device. "
            "See hyper_parallel/components/functional/README.md for ops-transformer installation, "
            "environment setup and tested versions."
        ) from err
    if callable(lightning_indexer_metadata):
        dispatcher_op = getattr(torch.ops.cann_ops_transformer, "lightning_indexer_metadata", None)
        if dispatcher_op is not None:
            return dispatcher_op
    return lightning_indexer_metadata


@lru_cache(maxsize=16)
def _uses_indexer_metadata(device: torch.device) -> bool:
    """Omit unused LI scheduling metadata on the verified 910B path.

    LI V2's arch22 kernel computes its split internally; arch35 requires
    metadata. Keep the standard metadata call on other devices rather than
    assuming they share the verified 910B behavior. TND still needs cu_seqlens.
    """
    return device.type != "npu" or "910B" not in torch.npu.get_device_name(device)


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _bsnd_indexer_metadata(device, batch, length, heads, dim, key_length, topk, ratio, residual):
    """Reuse shape-only BSND metadata without caching inference-mode tensors."""
    residue = torch.full((batch,), residual, device=device, dtype=torch.int32) if ratio > 1 else None
    metadata = None
    if _uses_indexer_metadata(device):
        metadata = _load_indexer_metadata_op()(
            heads, 1, dim, topk, cmp_residual_k=residue,
            batch_size=batch, max_seqlen_q=length, max_seqlen_k=key_length,
            layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=ratio,
        )
    return residue, metadata


@torch.no_grad()
def _bsnd_lightning_indexer(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, ratio: int, topk: int,
        segment: tuple[int, int, int, int, int], output_start: int, output_length: int,
) -> torch.Tensor:
    """Select one document segment per batch item in one BSND call.

    Query tiling is owned by the operator, independently of the external
    teacher chunk size. Multiple packed documents use the TND entry.

    Args:
        query: Local Indexer queries [batch, queries, heads, 128].
        key: Global Indexer key bank [batch, compressed keys, 128].
        weights: Local per-head merge weights, including model scaling.
        ratio: Model compression ratio.
        topk: Output selection width, including invalid tail slots.
        segment: Local Q start/end, physical compressed K start/end, and raw
            prefix length modulo ratio, shared by all physical batch items.
        output_start: Document origin in the output bank.
        output_length: Number of keys in the output bank.
    """
    batch, length, heads, dim = query.shape
    start, end, key_start, key_end, residual = segment
    if key_end <= key_start or start == end:
        return torch.full((batch, length, topk), -1, device=query.device, dtype=torch.int32)
    indexer = _load_indexer_op()
    residue, metadata = _bsnd_indexer_metadata(
        query.device, batch, end-start, heads, dim, key_end-key_start, topk, ratio, residual,
    )
    with torch.autocast(device_type=query.device.type, enabled=False):
        # Singleton batch strides may survive contiguous(); view canonicalizes the native BSND layout.
        native_key = key[:, key_start:key_end].contiguous().view(batch, key_end-key_start, 1, dim)
        indices, _ = indexer(
            query[:, start:end].contiguous(), native_key,
            weights[:, start:end].float().contiguous(), topk,
            cmp_residual_k=residue, metadata=metadata,
            layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=ratio,
        )
    indices = indices[:, :, 0]
    indices = torch.where(indices >= 0, indices + output_start, output_length)
    indices = sort_key_indices(indices, output_length)
    indices = indices.masked_fill(indices == output_length, -1)
    if start == 0 and end == length:
        return indices
    result = torch.full((batch, length, topk), -1, device=query.device, dtype=torch.int32)
    result[:, start:end] = indices
    return result


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _tnd_indexer_metadata(plan, device, heads, dim, topk, ratio, stream):
    """Cache native selection metadata for the complete packed document partition."""
    del stream
    options = plan.indexer_options(device, ratio)
    metadata = None
    if _uses_indexer_metadata(device):
        metadata = _load_indexer_metadata_op()(
            heads, 1, dim, topk, batch_size=len(plan.segments),
            max_seqlen_q=max(plan.q_lengths), max_seqlen_k=max(plan.k_lengths), **options,
        )
    return options, metadata


# Importing distributed registers the DSA ops, which import this adapter in turn.
@lru_cache(maxsize=1)
def _tnd_key_rows() -> RowIndexCache:
    """Bound selection addresses separately from CP send buffers."""
    from hyper_parallel.distributed.context_parallel.sequence_dispatch import RowIndexCache  # pylint: disable=C0415

    return RowIndexCache(64 * 1024 * 1024)


@lru_cache(maxsize=128)
def _tnd_key_plan(ranges: tuple[tuple[int, int], ...]) -> RowIndexPlan:
    """Merge only physical reads. Each logical prefix keeps its own TND boundary."""
    from hyper_parallel.distributed.context_parallel.sequence_dispatch import (  # pylint: disable=C0415
        RowIndexPlan, merge_row_ranges,
    )

    return RowIndexPlan(merge_row_ranges((start, end - start) for start, end in ranges))


def _pack_tnd_key(plan: CSATNDPlan, key: torch.Tensor) -> torch.Tensor:
    """Read the current bank once, keeping a view for consecutive TND prefixes."""
    packing = _tnd_key_plan(plan.k_ranges)
    bank = key.squeeze(0)
    if len(packing.ranges) == 1:
        start, count = packing.ranges[0]
        if start == 0 and count == bank.shape[0]:
            return bank.contiguous()
        return bank[start:start + count].contiguous()
    return bank.index_select(0, _tnd_key_rows().get(packing, key.device))


def _run_packed_indexer(query, key, weights, ratio, topk, plan, *, key_plan=None):
    """Use native TND inputs while callers retain their own ID conventions."""
    stream = (None if query.device.type == "cpu" else
              torch.get_device_module(query.device).current_stream(query.device))
    options, metadata = _tnd_indexer_metadata(
        plan, query.device, query.shape[2], query.shape[3], topk, ratio, stream,
    )
    native_key = _pack_tnd_key(plan if key_plan is None else key_plan, key).unsqueeze(1)
    with torch.autocast(device_type=query.device.type, enabled=False):
        indices, _ = _load_indexer_op()(
            plan.query(query), native_key, plan.query(weights).float(), topk,
            metadata=metadata, **options,
        )
    return indices


@torch.no_grad()
def packed_lightning_indexer(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, segments: tuple,
        topk: int, *, ratio: int = 1,
) -> torch.Tensor:
    """Return native document-local IDs without sorting or adding bank offsets.

    Args:
        query: Packed queries [1,Q,H,D], in task order.
        key: Logical key bank [1,K,D], before prefix packing.
        weights: Matching head weights [1,Q,H].
        segments: Query ranges, document key prefix ranges and compression residuals.
        topk: Number of returned slots, including -1 padding.
        ratio: Key compression ratio; ordinary DSA uses one.
    """
    validate_indexer_tensors(query, key, weights)
    plan = csa_tnd_plan(segments, ratio)
    if query.shape[0] != 1 or plan is None or not plan.covers_queries(query.shape[1]):
        raise ValueError("Packed Indexer requires batch one and a positive key prefix for every query")
    return _run_packed_indexer(query, key, weights, ratio, topk, plan)


@torch.no_grad()
def lightning_indexer(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, ratio: int, topk: int, segments: tuple,
        *, output_layout: tuple[tuple, int] | None = None,
) -> torch.Tensor:
    """Select document prefixes using BSND or packed TND inputs.

    Args:
        query: Local Indexer queries [batch, queries, heads, 128].
        key: Global Indexer key bank [batch, compressed keys, 128].
        weights: Per-query head weights including model scaling.
        ratio: Model compression ratio.
        topk: Selection width, including invalid tail slots.
        segments: Local Q start/end, physical document K start/prefix end and
            raw-prefix residual. Packed documents require batch size one.
        output_layout: Original segments and total key count before CP compaction.
            Only the key origins change. Native IDs are already document-local.

    Returns:
        Sorted output bank IDs [batch, queries, topk], with invalid slots -1.
    """
    output_segments, upper = (segments, key.shape[1]) if output_layout is None else output_layout
    if len(segments) == 1:
        return _bsnd_lightning_indexer(query, key, weights, ratio, topk, segments[0], output_segments[0][2], upper)
    if query.shape[0] != 1:
        raise ValueError("Packed Lightning Indexer requires batch size one")
    plan = csa_tnd_plan(segments, ratio)
    if plan is None:
        return torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    # Compaction changes only the physical reads. Share one logical plan for
    # the native lengths and the output offsets, including empty-prefix rows.
    output_plan = plan if output_layout is None else csa_tnd_plan(output_segments, ratio)
    if output_plan is None or output_plan.q_ranges != plan.q_ranges or output_plan.k_lengths != plan.k_lengths:
        raise ValueError("Indexer output layout must preserve query ranges and key prefix lengths")
    indices = _run_packed_indexer(query, key, weights, ratio, topk, output_plan, key_plan=plan)
    offsets = output_plan.lengths(query.device)[3]
    indices = torch.where(indices[:, 0] >= 0, indices[:, 0] + offsets, upper)
    indices = sort_key_indices(indices, upper)
    indices = indices.masked_fill(indices == upper, -1)
    if plan.covers_queries(query.shape[1]):
        return indices.unsqueeze(0)
    result = torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    plan.restore(indices, result)
    return result
