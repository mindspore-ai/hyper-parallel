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

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from threading import RLock
from typing import Any, Callable

import torch

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, csa_tnd_plan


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
        segment: tuple[int, int, int, int, int],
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
        segment: Local Q start/end, global compressed K start/end, and raw
            prefix length modulo ratio, shared by all physical batch items.
    """
    batch, length, heads, dim = query.shape
    result = torch.full((batch, length, topk), -1, device=query.device, dtype=torch.int32)
    start, end, key_start, key_end, residual = segment
    if key_end <= key_start or start == end:
        return result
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
    indices = torch.where(indices >= 0, indices + key_start, key.shape[1])
    indices = sort_key_indices(indices, key.shape[1])
    result[:, start:end] = indices.masked_fill(indices == key.shape[1], -1)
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


def _cached_tensor_bytes(value: Any) -> int:
    """Conservatively count retained tensor storage, including storage behind views."""
    if isinstance(value, torch.Tensor):
        return value.untyped_storage().nbytes()
    if isinstance(value, dict):
        return sum(_cached_tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_cached_tensor_bytes(item) for item in value)
    return 0


@dataclass(frozen=True)
class _IndexerCacheKey:
    """Hash a batch plan once, even when LRU lookup and promotion both need its key."""

    fields: tuple
    cached_hash: int = field(init=False, compare=False)

    def __post_init__(self) -> None:
        """Avoid repeatedly walking thousands of document ranges on a cache hit."""
        object.__setattr__(self, "cached_hash", hash(self.fields))

    def __hash__(self) -> int:
        """Return the precomputed hash; equality still compares the complete fields."""
        return self.cached_hash


class _IndexerTensorCache:
    """Bound retained packing addresses and scheduling tensors by bytes, not batch count."""

    def __init__(self, maximum_bytes: int) -> None:
        """Set a process-local budget for immutable Indexer preparation tensors."""
        self.maximum_bytes = maximum_bytes
        self.retained_bytes = 0
        self.entries = OrderedDict()
        self.lock = RLock()

    def get(self, key: Any, create: Callable[[], Any]) -> Any:
        """Reuse immutable tensors; an oversized result remains valid but is not cached.

        Args:
            key: Immutable plan, device and stream identity for this cache entry.
            create: Builder invoked on a metadata cache miss.
        """
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return entry[0]
            value = create()
            size = _cached_tensor_bytes(value)
            if size <= self.maximum_bytes:
                while self.entries and self.retained_bytes + size > self.maximum_bytes:
                    _, (_, removed) = self.entries.popitem(last=False)
                    self.retained_bytes -= removed
                self.entries[key] = (value, size)
                self.retained_bytes += size
            return value

    def clear(self) -> None:
        """Release only cached addresses and metadata; never model activations."""
        with self.lock:
            self.entries.clear()
            self.retained_bytes = 0


# Bound retained row addresses; no bank values or native workspace are cached.
_INDEXER_CACHE = _IndexerTensorCache(64 * 1024 * 1024)


def _indexer_cache_key(name: str, device: torch.device, *fields: Any) -> _IndexerCacheKey:
    """Scope device tensors to their producer stream to avoid cross-stream read hazards."""
    stream = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
    return _IndexerCacheKey((name, device, stream, *fields))


@torch.inference_mode(False)
def _tnd_key_rows(ranges: tuple, device: torch.device) -> torch.Tensor:
    """Reuse ordinary TND row addresses without retaining projected key values."""
    def create() -> torch.Tensor:
        """Expand range offsets on CPU, then transfer the complete address vector."""
        lengths, offsets, cursor = [], [], 0
        for start, end in ranges:
            lengths.append(end - start)
            offsets.append(start - cursor)
            cursor += end - start
        # This cold path avoids one device launch per logical prefix.
        repeats = torch.tensor(lengths, dtype=torch.long, device="cpu")
        offsets = torch.tensor(offsets, dtype=torch.long, device="cpu")
        rows = torch.repeat_interleave(offsets, repeats, output_size=cursor)
        rows.add_(torch.arange(cursor, dtype=torch.long, device="cpu"))
        return rows.to(device=device)
    return _INDEXER_CACHE.get(_indexer_cache_key("tnd_rows", device, ranges), create)


def _pack_tnd_key(plan: CSATNDPlan, key: torch.Tensor) -> torch.Tensor:
    """Pack no-grad selection prefixes once; retain views for consecutive ranges.

    Repeated prefixes remain repeated in the TND result. SMLA and KL keep
    their own differentiable packing, independently of this selection-only helper.
    """
    ranges = plan.k_ranges
    if all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])):
        return plan.key(key)
    return key.squeeze(0).index_select(0, _tnd_key_rows(ranges, key.device))


def _run_packed_indexer(query, key, weights, ratio, topk, plan):
    """Use native TND inputs while callers retain their own ID conventions."""
    stream = (None if query.device.type == "cpu" else
              torch.get_device_module(query.device).current_stream(query.device))
    options, metadata = _tnd_indexer_metadata(
        plan, query.device, query.shape[2], query.shape[3], topk, ratio, stream,
    )
    native_key = _pack_tnd_key(plan, key).unsqueeze(1)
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
) -> torch.Tensor:
    """Select document prefixes using BSND or packed TND inputs.

    Args:
        query: Local Indexer queries [batch, queries, heads, 128].
        key: Global Indexer key bank [batch, compressed keys, 128].
        weights: Per-query head weights including model scaling.
        ratio: Model compression ratio.
        topk: Selection width, including invalid tail slots.
        segments: Local Q start/end, global document K start/prefix end and
            raw-prefix residual. Packed documents require batch size one.

    Returns:
        Sorted IDs in the supplied key bank [batch, queries, topk], with invalid slots -1.
    """
    if len(segments) == 1:
        return _bsnd_lightning_indexer(query, key, weights, ratio, topk, segments[0])
    if query.shape[0] != 1:
        raise ValueError("Packed Lightning Indexer requires batch size one")
    plan = csa_tnd_plan(segments, ratio)
    if plan is None:
        return torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    indices = _run_packed_indexer(query, key, weights, ratio, topk, plan)
    offsets = plan.lengths(query.device)[3]
    indices = torch.where(indices[:, 0] >= 0, indices[:, 0] + offsets, key.shape[1])
    indices = sort_key_indices(indices, key.shape[1])
    indices = indices.masked_fill(indices == key.shape[1], -1)
    if plan.covers_queries(query.shape[1]):
        return indices.unsqueeze(0)
    result = torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    plan.restore(indices, result)
    return result
