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
from typing import Any, Callable

import torch

from hyper_parallel.components.functional.sparse_flash_mla import csa_tnd_plan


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


def _sort_selected_scores(indices: torch.Tensor, scores: torch.Tensor, maximum: int) -> tuple:
    """Apply the identical key ordering to selected logits, including invalid slots."""
    sortable = indices.float() if maximum <= _FP32_EXACT_INT_LIMIT else indices
    order = sortable.sort(dim=-1).indices
    indices = indices.gather(-1, order)
    scores = scores.gather(-1, order).masked_fill(indices == maximum, -torch.inf)
    return indices.masked_fill(indices == maximum, -1), scores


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
    return "910B" not in torch.npu.get_device_name(device)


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
        segment: tuple[int, int, int, int, int], return_scores: bool = False,
) -> torch.Tensor | tuple:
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
        return (result, query.new_full(result.shape, -torch.inf, dtype=torch.float32)) if return_scores else result
    indexer = _load_indexer_op()
    residue, metadata = _bsnd_indexer_metadata(
        query.device, batch, end-start, heads, dim, key_end-key_start, topk, ratio, residual,
    )
    # Rebuild singleton strides; contiguous() alone may retain the full-bank batch stride.
    native_key = key[:, key_start:key_end].contiguous().view(batch, key_end-key_start, 1, dim)
    with torch.autocast(device_type=query.device.type, enabled=False):
        indices, scores = indexer(
            query[:, start:end].contiguous(), native_key,
            weights[:, start:end].float().contiguous(), topk,
            cmp_residual_k=residue, metadata=metadata, return_value=int(return_scores),
            layout_q="BSND", layout_k="BSND", mask_mode=3, cmp_ratio=ratio,
        )
    indices = indices[:, :, 0]
    indices = torch.where(indices >= 0, indices + key_start, key.shape[1])
    if return_scores:
        indices, scores = _sort_selected_scores(indices, scores[:, :, 0], key.shape[1])
        result[:, start:end] = indices
        logits = query.new_full(result.shape, -torch.inf, dtype=torch.float32)
        logits[:, start:end] = scores
        return result, logits
    indices = sort_key_indices(indices, key.shape[1])
    result[:, start:end] = indices.masked_fill(indices == key.shape[1], -1)
    return result


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _tnd_indexer_metadata(plan, device, heads, dim, topk, ratio):
    """Cache native selection metadata for the complete packed document partition."""
    options = plan.indexer_options(device, ratio)
    metadata = None
    if _uses_indexer_metadata(device):
        metadata = _load_indexer_metadata_op()(
            heads, 1, dim, topk, batch_size=len(plan.segments),
            max_seqlen_q=max(plan.q_lengths), max_seqlen_k=max(plan.k_lengths), **options,
        )
    return options, metadata


@torch.no_grad()
def lightning_indexer(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, ratio: int, topk: int, segments: tuple,
        return_scores: bool = False,
) -> torch.Tensor | tuple:
    """Select packed document prefixes in one TND call; single documents use BSND.

    Args:
        query: Local Indexer queries [batch, queries, heads, 128].
        key: Global Indexer key bank [batch, compressed keys, 128].
        weights: Per-query head weights including model scaling.
        ratio: Model compression ratio.
        topk: Selection width, including invalid tail slots.
        segments: Local Q start/end, global document K start/prefix end and
            raw-prefix residual. Packed documents require batch size one.
        return_scores: Also return detached FP32 logits paired with the sorted IDs.

    Returns:
        Sorted global key IDs [batch, queries, topk], with invalid slots -1.
        With return_scores, return (IDs, logits); invalid logits are negative infinity.
    """
    if len(segments) == 1:
        return _bsnd_lightning_indexer(query, key, weights, ratio, topk, segments[0], return_scores)
    if query.shape[0] != 1:
        raise ValueError("Packed Lightning Indexer requires batch size one")
    plan = csa_tnd_plan(segments, ratio)
    if plan is None:
        empty = torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
        return (empty, query.new_full(empty.shape, -torch.inf, dtype=torch.float32)) if return_scores else empty
    options, metadata = _tnd_indexer_metadata(plan, query.device, query.shape[2], query.shape[3], topk, ratio)
    with torch.autocast(device_type=query.device.type, enabled=False):
        indices, scores = _load_indexer_op()(
            plan.query(query), plan.key(key).unsqueeze(1), plan.query(weights).float(), topk,
            metadata=metadata, return_value=int(return_scores), **options,
        )
    offsets = plan.lengths(query.device)[3]
    indices = torch.where(indices[:, 0] >= 0, indices[:, 0] + offsets, key.shape[1])
    if return_scores:
        indices, scores = _sort_selected_scores(indices, scores[:, 0], key.shape[1])
    else:
        indices = sort_key_indices(indices, key.shape[1])
        indices = indices.masked_fill(indices == key.shape[1], -1)
    if plan.covers_queries(query.shape[1]):
        return (indices.unsqueeze(0), scores.unsqueeze(0)) if return_scores else indices.unsqueeze(0)
    result = torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    plan.restore(indices, result)
    if return_scores:
        logits = query.new_full(result.shape, -torch.inf, dtype=torch.float32)
        plan.restore(scores, logits)
        return result, logits
    return result


@lru_cache(maxsize=1)
def _load_candidate_indexer_ops() -> tuple[Callable, Callable]:
    """Resolve the official candidate producer overload and sparse consumer."""
    # Candidate kernels are optional and must not be imported by CPU/eager users.
    try:
        from cann_ops_transformer import (  # pylint: disable=import-outside-toplevel
            lightning_indexer as source, sparse_lightning_indexer as consumer,
        )
    except ImportError as err:
        raise RuntimeError(
            "Fused candidate selection requires cann_ops_transformer.lightning_indexer with candidate support "
            "and sparse_lightning_indexer. See hyper_parallel/components/functional/README.md "
            "for the tested ops-transformer revision and installation instructions."
        ) from err
    return source, consumer


def _candidate_call(query, key, weights, options, topk, block_size, pool_size, candidates, return_scores=False):
    """Keep candidate source and consumer on the official public extension entries."""
    source, consumer = _load_candidate_indexer_ops()
    with torch.autocast(device_type=query.device.type, enabled=False):
        if candidates is None:
            indices, scores, pool, _ = source(
                query, key, weights.float().contiguous(), topk, candidate_topk_blocks=pool_size,
                candidate_block_size=block_size, return_value=int(return_scores), **options,
            )
        else:
            indices, scores = consumer(
                query, key, weights.float().contiguous(), topk, candidates.contiguous(),
                candidate_block_size=block_size, return_value=int(return_scores), **options,
            )
            pool = None
    outputs = indices.squeeze(-2), None if pool is None else pool.squeeze(-2)
    return (*outputs, scores.squeeze(-2)) if return_scores else outputs


def _candidate_global_ids(indices, pool, offsets, block_size, key_length, scores=None):
    """Restore document-local native outputs to the existing global bank coordinates."""
    indices = torch.where(indices >= 0, indices + offsets, key_length)
    if scores is None:
        indices = sort_key_indices(indices, key_length)
        indices = indices.masked_fill(indices == key_length, -1)
    else:
        indices, scores = _sort_selected_scores(indices, scores, key_length)
    if pool is not None:
        pool = torch.where(pool >= 0, pool + offsets // block_size, -1)
        pool = pool[..., :min(pool.shape[-1], (key_length + block_size - 1) // block_size)]
    return (indices, pool, scores) if scores is not None else (indices, pool)


def _candidate_bsnd(query, key, weights, ratio, topk, segment, block_size, pool_size, candidates,
                    return_scores=False):
    """Run one document prefix per batch item, preserving canonical singleton strides."""
    start, end, left, right, residual = segment
    batch, _, heads, dim = query.shape
    residue, metadata = _bsnd_indexer_metadata(
        query.device, batch, end-start, heads, dim, right-left, topk, ratio, residual,
    )
    options = {"cmp_residual_k": residue, "metadata": metadata, "layout_q": "BSND", "layout_k": "BSND",
               "mask_mode": 3, "cmp_ratio": ratio}
    local_pool = None
    if candidates is not None:
        local_pool = candidates[:, start:end]
        local_pool = torch.where(local_pool >= 0, local_pool-left//block_size, -1).unsqueeze(2)
        # Native candidate width is fixed by the configured pool, even for short documents.
        local_pool = torch.nn.functional.pad(local_pool, (0, pool_size-local_pool.shape[-1]), value=-1)
    return _candidate_call(
        query[:, start:end].contiguous(), key[:, left:right].contiguous().view(batch, right-left, 1, dim),
        weights[:, start:end], options, topk, block_size, pool_size, local_pool, return_scores,
    )


def _validate_candidate_inputs(query, key, weights, segments, block_size, pool_size):
    """Keep candidate layout validation separate from BSND/TND dispatch."""
    validate_indexer_tensors(query, key, weights)
    if query.device.type != "npu":
        raise RuntimeError("Fused candidate selection requires NPU inputs")
    if not 64 <= pool_size <= 2048 or pool_size % 64:
        raise ValueError("Fused candidate count must be a multiple of 64 in [64, 2048]")
    if not 2 <= block_size <= 64 or block_size & (block_size - 1):
        raise ValueError("Fused candidate block_size must be a power of two in [2, 64]")
    if any(left % block_size for _, _, left, _, _ in segments):
        raise ValueError("Fused candidate selection requires document key starts aligned to candidate_block_size")


def _candidate_tnd(query, key, weights, ratio, topk, plan, block_size, pool_size, candidates, return_scores):
    """Run one packed candidate call and restore global IDs with paired scores."""
    if query.shape[0] != 1:
        raise ValueError("Packed candidate selection requires batch size one")
    options, metadata = _tnd_indexer_metadata(plan, query.device, query.shape[2], query.shape[3], topk, ratio)
    offsets = plan.lengths(query.device)[3]
    local_pool = None
    if candidates is not None:
        packed = plan.query(candidates)
        local_pool = torch.where(packed >= 0, packed-offsets//block_size, -1).unsqueeze(1)
        local_pool = torch.nn.functional.pad(local_pool, (0, pool_size-local_pool.shape[-1]), value=-1)
    native = _candidate_call(
        plan.query(query), plan.key(key).unsqueeze(1), plan.query(weights), {**options, "metadata": metadata},
        topk, block_size, pool_size, local_pool, return_scores,
    )
    return _candidate_global_ids(*native[:2], offsets, block_size, key.shape[1],
                                     native[2] if return_scores else None)


@torch.no_grad()
def lightning_indexer_candidates(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, *, ratio: int, topk: int,
        segments: tuple, block_size: int, pool_size: int, candidates: torch.Tensor | None = None,
        return_scores: bool = False,
) -> tuple:
    """Produce or consume hierarchical candidate blocks using the official CANN entries.

    Args:
        query: Local Index Q [batch, queries, heads, dimension].
        key: Shared compressed key bank [batch, keys, dimension].
        weights: Per-query head weights including model scaling.
        ratio: Raw tokens per compressed key.
        topk: Number of token slots returned, including invalid slots.
        segments: Local query ranges and corresponding global document key prefixes.
        block_size: Compressed keys per candidate block, a power of two in [2, 64].
        pool_size: Configured candidate count, a multiple of 64 in [64, 2048].
        candidates: Global block IDs from the source; None selects producer mode.
        return_scores: Also return detached FP32 logits in the same sorted token-slot order.

    Returns:
        Sorted global token IDs and, for producer mode, global candidate block IDs.
        With return_scores, append FP32 logits; invalid token slots contain negative infinity.
    """
    _validate_candidate_inputs(query, key, weights, segments, block_size, pool_size)
    selected = torch.full((*query.shape[:2], topk), -1, device=query.device, dtype=torch.int32)
    pool = None if candidates is not None else torch.full(
        (*query.shape[:2], min(pool_size, (key.shape[1]+block_size-1)//block_size)),
        -1, device=query.device, dtype=torch.int32,
    )
    logits = query.new_full(selected.shape, -torch.inf, dtype=torch.float32) if return_scores else None
    plan = csa_tnd_plan(segments, ratio)
    if plan is None or topk == 0:
        return (selected, pool, logits) if return_scores else (selected, pool)
    if len(segments) == 1:
        start, end, left, _, _ = segments[0]
        native = _candidate_bsnd(query, key, weights, ratio, topk, segments[0],
                                 block_size, pool_size, candidates, return_scores)
        restored = _candidate_global_ids(*native[:2], left, block_size, key.shape[1],
                                         native[2] if return_scores else None)
        part, blocks = restored[:2]
        if logits is not None:
            logits[:, start:end] = restored[2]
        selected[:, start:end] = part
        if pool is not None:
            pool[:, start:end] = blocks
        return (selected, pool, logits) if return_scores else (selected, pool)
    restored = _candidate_tnd(
        query, key, weights, ratio, topk, plan, block_size, pool_size, candidates, return_scores,
    )
    part, blocks = restored[:2]
    if return_scores:
        plan.restore(restored[2], logits)
    plan.restore(part, selected)
    if pool is not None:
        plan.restore(blocks, pool)
    return (selected, pool, logits) if return_scores else (selected, pool)
