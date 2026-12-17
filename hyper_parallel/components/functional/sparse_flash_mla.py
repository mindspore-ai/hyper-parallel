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
"""SparseFlashMla adapters for compressed banks and explicit original-token routes."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate
from typing import Any, Callable

import torch
from torch.autograd.function import once_differentiable


_A5_DEVICE_MARKERS = ("Ascend950", "Ascend910_95")


def pack_ranges(tensor: torch.Tensor, ranges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    """Pack token ranges without copying an already contiguous partition.

    Args:
        tensor: Source tensor with tokens on the first dimension.
        ranges: Nonempty, ordered half-open token intervals.

    Returns:
        Contiguous packed tokens; autograd restores gradients to the source.
    """
    if all(left[1] == right[0] for left, right in zip(ranges, ranges[1:])):
        start, end = ranges[0][0], ranges[-1][1]
        if start == 0 and end == tensor.shape[0]:
            return tensor.contiguous()
        return tensor[start:end].contiguous()
    return torch.cat([tensor[start:end] for start, end in ranges], dim=0).contiguous()


@dataclass(frozen=True)
class CSATNDPlan:
    """Document-local lengths and canonical K offsets; no training activations."""

    segments: tuple[tuple[int, int, int, int, int], ...]
    q_ranges: tuple[tuple[int, int], ...]
    k_ranges: tuple[tuple[int, int], ...]
    q_lengths: tuple[int, ...]
    k_lengths: tuple[int, ...]
    residuals: tuple[int, ...]
    _cached_hash: int = field(init=False, repr=False, compare=False)
    _full_query_length: int | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Scan long packed partitions once for all queries, weights and cache lookups."""
        contiguous = self.q_ranges[0][0] == 0 and all(
            left[1] == right[0] for left, right in zip(self.q_ranges, self.q_ranges[1:]))
        object.__setattr__(self, "_full_query_length", self.q_ranges[-1][1] if contiguous else None)
        object.__setattr__(self, "_cached_hash", hash(self.segments))

    def __hash__(self) -> int:
        """The original segments determine all derived ranges and lengths."""
        return self._cached_hash

    @property
    def query_offsets(self) -> tuple[int, ...]:
        """Right-aligned query origin for original-token causal prefix plans."""
        return tuple(k-q for q, k in zip(self.q_lengths, self.k_lengths))

    @property
    def query_starts(self) -> tuple[int, ...]:
        """Host cumulative query boundaries, including both endpoints."""
        return (0, *accumulate(self.q_lengths))

    def validate_shape(self, query: torch.Tensor, key: torch.Tensor) -> None:
        """Reject a mismatched compact bank before entering a fused kernel."""
        if query.shape[:2] != (1, sum(self.q_lengths)) or key.shape[:2] != (1, sum(self.k_lengths)):
            raise ValueError("compact sparse Q/K tensors do not match document lengths")

    def query_positions(self, device: torch.device | str) -> torch.Tensor:
        """Original-token prefix positions; no device-to-host length reads."""
        return torch.cat([torch.arange(offset, offset+length, device=device)
                          for length, offset in zip(self.q_lengths, self.query_offsets)])

    def query_key_starts(self, device: torch.device | str, pool_size: int = 1) -> torch.Tensor:
        """Start of each query's document in the concatenated original/pooled bank."""
        starts = (0, *accumulate(k // pool_size for k in self.k_lengths))
        return torch.cat([torch.full((q,), start, dtype=torch.long, device=device)
                          for q, start in zip(self.q_lengths, starts)])

    def valid_query_count(self, pool_size: int) -> int:
        """Number of local queries with at least one visible complete pool."""
        return sum(max(0, q-max(0, pool_size-1-offset))
                   for q, offset in zip(self.q_lengths, self.query_offsets))

    def cumulative(self, device: torch.device | str, dtype: torch.dtype = torch.int64,
                   pool_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Kernel boundaries for the same Q partition and an optionally pooled K bank."""
        keys = self.k_lengths if pool_size == 1 else tuple(k // pool_size for k in self.k_lengths)
        return _cumulative_lengths(self.q_lengths, keys, device, dtype)

    def query(self, tensor: torch.Tensor) -> torch.Tensor:
        """Pack a [1,Q,...] tensor in the plan's document order."""
        if self.covers_queries(tensor.shape[1]):
            return tensor.squeeze(0).contiguous()
        return pack_ranges(tensor.squeeze(0), self.q_ranges)

    def key(self, tensor: torch.Tensor, key_offset: int = 0) -> torch.Tensor:
        """Pack global document prefixes using the physical origin of a [1,K,...] bank."""
        ranges = self.k_ranges if not key_offset else tuple((start-key_offset, end-key_offset)
                                                           for start, end in self.k_ranges)
        return pack_ranges(tensor.squeeze(0), ranges)

    def lengths(self, device: torch.device) -> tuple:
        """Reuse device length tensors, including across inference and recomputation."""
        return _device_lengths(self, device)

    def indexer_options(self, device: torch.device, ratio: int) -> dict:
        """Share the document partition and causal mask between Indexer and KL."""
        cu_q, cu_k, residuals, _ = self.lengths(device)
        return {"cu_seqlens_q": cu_q, "cu_seqlens_k": cu_k,
                "cmp_residual_k": residuals if ratio > 1 else None,
                "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": ratio}

    def local_indices(self, indices: torch.Tensor, padded_width: int = 0) -> torch.Tensor:
        """Translate bank IDs; pad only when the consumer explicitly requires a width."""
        selected = self.query(indices)
        offsets = self.lengths(indices.device)[3]
        selected = torch.where(selected >= 0, selected - offsets, -1).int()
        if selected.shape[-1] < padded_width:
            selected = torch.nn.functional.pad(selected, (0, padded_width-selected.shape[-1]), value=-1)
        return selected.unsqueeze(1).contiguous()

    def covers_queries(self, length: int) -> bool:
        """Return whether packed rows already follow the complete original Q order."""
        return self._full_query_length == length

    def restore(self, part: torch.Tensor, output: torch.Tensor) -> None:
        """Write packed query rows into their original positions, preserving autograd."""
        cursor = 0
        for start, end in self.q_ranges:
            output[0, start:end] = part[cursor:cursor+end-start]
            cursor += end-start


def _compact_ranges(lengths: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Map document lengths to ranges in an already compacted bank."""
    boundaries = (0, *accumulate(lengths))
    return tuple(zip(boundaries[:-1], boundaries[1:]))


@lru_cache(maxsize=128)
def causal_prefix_plan(query_lengths: tuple[int, ...], key_lengths: tuple[int, ...]) -> CSATNDPlan:
    """Reuse the CSA2 TND plan for compact local Q and original-token KV prefixes.

    The query interval ends at its prefix's last token. Unlike compressed CSA2
    keys, this bank contains original tokens, so Q cannot be longer than K.
    Padding and empty query documents must be removed before this boundary.
    """
    if not query_lengths or len(query_lengths) != len(key_lengths):
        raise ValueError("sparse layout requires matching nonempty query/key document lengths")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in query_lengths + key_lengths):
        raise ValueError("compact sparse document lengths must be positive integers")
    if any(q > k for q, k in zip(query_lengths, key_lengths)):
        raise ValueError("each causal KV prefix must cover its query interval")
    segments = tuple((qs, qe, ks, ke, 0) for (qs, qe), (ks, ke) in zip(
        _compact_ranges(query_lengths), _compact_ranges(key_lengths)))
    return csa_tnd_plan(segments, 1)


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _cumulative_lengths(query_lengths: tuple[int, ...], key_lengths: tuple[int, ...],
                        device: torch.device | str, dtype: torch.dtype) -> tuple:
    """Cache only boundary tensors; callers needing no row offsets allocate none."""
    return (torch.tensor((0, *accumulate(query_lengths)), device=device, dtype=dtype),
            torch.tensor((0, *accumulate(key_lengths)), device=device, dtype=dtype))


@lru_cache(maxsize=128)
def csa_tnd_plan(segments: tuple, ratio: int, has_keys: bool = True) -> CSATNDPlan | None:
    """Separate true SWA-only/empty-prefix queries without inventing valid keys."""
    active = tuple(item for item in segments
                   if item[1] > item[0] and (bool(ratio and item[3] > item[2]) == has_keys))
    if not active:
        return None
    return CSATNDPlan(
        active, tuple((s, e) for s, e, _, _, _ in active), tuple((s, e) for _, _, s, e, _ in active),
        tuple(e-s for s, e, _, _, _ in active), tuple(e-s for _, _, s, e, _ in active),
        tuple(r for _, _, _, _, r in active),
    )


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _device_lengths(plan: CSATNDPlan, device: torch.device) -> tuple:
    """Cache by the complete document partition, not merely by total Q/K sizes."""
    cu_q, cu_k = _cumulative_lengths(plan.q_lengths, plan.k_lengths, device, torch.int32)
    residuals = torch.tensor(plan.residuals, device=device, dtype=torch.int32)
    offsets = torch.tensor([s for s, _ in plan.k_ranges], device=device, dtype=torch.int32)
    lengths = torch.tensor(plan.q_lengths, device=device, dtype=torch.int64)
    offsets = torch.repeat_interleave(offsets, lengths, output_size=sum(plan.q_lengths)).unsqueeze(1)
    return cu_q, cu_k, residuals, offsets


@lru_cache(maxsize=1)
def _load_attention_ops() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    """Resolve attention forward, backward and metadata through the official binding."""
    # Lazy import leaves the eager baseline usable without the NPU extension.
    try:
        from cann_ops_transformer import (  # pylint: disable=import-outside-toplevel
            sparse_flash_mla as sparse_flash_mla_op,
            sparse_flash_mla_grad, sparse_flash_mla_metadata,
        )
    except ImportError as err:
        raise RuntimeError(
            "use_fused_ops=True requires cann_ops_transformer.sparse_flash_mla, sparse_flash_mla_grad "
            "and sparse_flash_mla_metadata. "
            "See hyper_parallel/components/functional/README.md for ops-transformer installation, "
            "environment setup and tested versions."
        ) from err
    if (
        callable(sparse_flash_mla_op)
        and callable(sparse_flash_mla_grad)
        and callable(sparse_flash_mla_metadata)
    ):
        namespace = torch.ops.cann_ops_transformer
        ops = tuple(
            getattr(namespace, name, None)
            for name in ("sparse_flash_mla", "sparse_flash_mla_grad", "sparse_flash_mla_metadata")
        )
        if all(op is not None for op in ops):
            return ops  # type: ignore[return-value]
    return sparse_flash_mla_op, sparse_flash_mla_grad, sparse_flash_mla_metadata


@lru_cache(maxsize=1)
def _load_attention_grad_metadata_op() -> Callable[..., Any]:
    """Import the A5-only backward scheduling entry when it will be used."""
    try:
        from cann_ops_transformer import sparse_flash_mla_grad_metadata  # pylint: disable=import-outside-toplevel
    except ImportError as err:
        raise RuntimeError(
            "Ascend 950/A5 requires cann_ops_transformer.sparse_flash_mla_grad_metadata. "
            "See hyper_parallel/components/functional/README.md for ops-transformer installation, "
            "environment setup and tested versions."
        ) from err

    if callable(sparse_flash_mla_grad_metadata):
        dispatcher_op = getattr(torch.ops.cann_ops_transformer, "sparse_flash_mla_grad_metadata", None)
        if dispatcher_op is not None:
            return dispatcher_op

    return sparse_flash_mla_grad_metadata


@lru_cache(maxsize=16)
def _uses_attention_grad_metadata(device: torch.device) -> bool:
    """Use backward scheduling metadata only on Ascend 950/A5.

    The A5 backward kernel requires the dedicated metadata plan, while the
    A2/A3 kernel contract accepts only None for the same argument.
    """
    device_name = torch.npu.get_device_name(device)
    return any(marker in device_name for marker in _A5_DEVICE_MARKERS)


def supports_fused_attention_inputs(query: torch.Tensor, ratio: int, window: int, topk: int = 512) -> bool:
    """Check the validated attention input contract without importing operators.

    Args:
        query: Main Q [batch, heads, queries, dimension].
        ratio: Model ratio, zero for a pure SWA layer.
        window: Raw attention window, including the current token.
        topk: Logical compressed selection width, before padding; zero means no complete compressed key.
    """
    if query.device.type != "npu" or query.dtype != torch.bfloat16:
        return False
    if query.shape[-1] != 512 or window != 128 or ratio not in (0, 1, 2, 4):
        return False
    if query.shape[1] not in (1, 2, 4, 8, 16, 32, 64, 128) or query.shape[2] == 0:
        return False
    if ratio and not 0 <= topk <= 512:
        return False
    return True


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _attention_metadata(
        device: torch.device, batch: int, length: int, heads: int, dim: int,
        raw_length: int, main_length: int, topk: int, ratio: int, residual: int, window: int,
) -> tuple:
    """Reuse shape metadata across evaluation and gradient-tracked training.

    Evaluation may populate the cache under inference_mode. The backward
    saves the cached residual, so it must be an ordinary tensor regardless
    of which mode first populated the cache.
    """
    # The training backward requires a zero residual tensor even at ratio one;
    # the forward interface instead omits that optional input at ratio one.
    residue = torch.full((batch,), residual, dtype=torch.int32, device=device) if main_length else None
    _, _, metadata_op = _load_attention_ops()
    metadata_args = (heads, 1, dim)
    metadata_kwargs = {
        "cmp_residual_kv": residue if ratio > 1 else None, "batch_size": batch, "max_seqlen_q": length,
        "max_seqlen_ori_kv": raw_length, "max_seqlen_cmp_kv": main_length, "ori_topk": 0, "cmp_topk": topk,
        "cmp_ratio": ratio, "ori_mask_mode": 4,
        "cmp_mask_mode": 3 if main_length else 0,
        "ori_win_left": window-1, "ori_win_right": 0,
        "layout_q": "BSND", "layout_kv": "BSND", "has_ori_kv": True, "has_cmp_kv": bool(main_length),
    }
    metadata = metadata_op(*metadata_args, **metadata_kwargs)
    grad_metadata = None
    if _uses_attention_grad_metadata(device):
        grad_metadata = _load_attention_grad_metadata_op()(*metadata_args, **metadata_kwargs)
    return residue, metadata, grad_metadata


class _SparseFlashMla(torch.autograd.Function):
    """Wrap SparseFlashMla and SparseFlashMlaGrad without substituting the KL teacher."""

    @staticmethod
    def forward(
            ctx: Any, query: torch.Tensor, raw: torch.Tensor, main: torch.Tensor | None,
            indices: torch.Tensor | None, sinks: torch.Tensor, scale: float,
            ratio: int, residual: int, window: int,
    ) -> torch.Tensor:
        """Save the native output and LSE required by the training backward."""
        batch, length, heads, dim = query.shape
        residue, metadata, grad_metadata = _attention_metadata(
            query.device, batch, length, heads, dim, raw.shape[1], 0 if main is None else main.shape[1],
            0 if indices is None else indices.shape[-1], ratio, residual, window,
        )
        options = {"softmax_scale": scale, "cmp_ratio": ratio, "ori_mask_mode": 4,
                   "cmp_mask_mode": 3 if main is not None else 0,
                   "ori_win_left": window-1, "ori_win_right": 0, "layout_q": "BSND", "layout_kv": "BSND"}
        attention, _, _ = _load_attention_ops()
        output, lse = attention(
            query, ori_kv=raw, cmp_kv=main, cmp_sparse_indices=indices, sinks=sinks,
            cmp_residual_kv=residue if ratio > 1 else None, metadata=metadata, return_softmax_lse=True, **options,
        )
        ctx.save_for_backward(query, raw, main, indices, sinks, residue, output, lse, grad_metadata)
        ctx.options = options
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Return main-branch gradients without substituting the KL teacher."""
        query, raw, main, indices, sinks, residue, output, lse, grad_metadata = ctx.saved_tensors
        _, attention_grad, _ = _load_attention_ops()
        grad_query, grad_raw, grad_main, grad_sinks, _, _ = attention_grad(
            query, grad_output.contiguous(), output, lse, ori_kv=raw, cmp_kv=main,
            cmp_sparse_indices=indices, sinks=sinks, cmp_residual_kv=residue,
            metadata=grad_metadata, **ctx.options,
        )
        return grad_query, grad_raw, grad_main if main is not None else None, None, grad_sinks, None, None, None, None


def _bsnd_sparse_flash_mla(
        query: torch.Tensor, raw_key: torch.Tensor, main_key: torch.Tensor | None,
        indices: torch.Tensor | None, sinks: torch.Tensor, scale: float, ratio: int,
        window: int, query_offset: int,
        segment: tuple[int, int, int, int, int], raw_key_offset: int = 0, main_key_offset: int = 0,
        raw_document_starts: tuple = (),
) -> torch.Tensor:
    """Run one document segment per batch item with independently routed KV banks.

    The operator owns Q tiling within this BSND call. Multiple packed
    documents use the TND entry with cumulative document lengths.

    Args:
        query: Local attention Q in [B, H, Q, D].
        raw_key: Full or halo raw KV in [B, 1, K, D].
        main_key: Full or prefix compressed KV in [B, Kc, D], or None for SWA only.
        indices: Global compressed selection [B, Q, topk], invalid slots -1.
        sinks: One scalar logit per head.
        scale: Attention dot-product scale.
        ratio: Compression ratio, zero denotes the SWA-only layer.
        window: Number of raw tokens visible to each query including itself.
        query_offset: Global position of the first local query.
        segment: Local Q start/end, compressed document start/prefix end and residual,
            shared by all physical batch items.

    Returns:
        Attention output in [B, Q, H, D].
    """
    if query.dtype != torch.bfloat16 or query.shape[-1] != 512 or window != 128:
        raise ValueError("V4 attention requires BF16, head_dim=512, and window=128")
    start, end, key_start, key_end, residual = segment
    document_start = dict(raw_document_starts).get(start, key_start * max(ratio, 1))
    raw_left = max(document_start, query_offset + start - window + 1)
    raw_right = query_offset + end
    # contiguous() may keep stale singleton strides after slicing a BSND KV bank.
    batch, _, _, dim = query.shape
    raw = raw_key[:, :, raw_left-raw_key_offset:raw_right-raw_key_offset]
    raw = raw.squeeze(1).contiguous().view(batch, raw_right-raw_left, 1, dim)
    main = None
    selected = None
    if ratio and key_end > key_start:
        main = main_key[:, key_start-main_key_offset:key_end-main_key_offset]
        main = main.contiguous().view(batch, key_end-key_start, 1, dim)
        original = indices[:, start:end]
        selected = torch.where(original >= 0, original-key_start, -1).int()
        # Backward infers the active count from this width and causality; only KL requires 512 slots.
        selected = selected.unsqueeze(2).contiguous()
    return _SparseFlashMla.apply(
        query[:, :, start:end].transpose(1, 2).contiguous(), raw, main, selected, sinks.float(),
        scale, max(ratio, 1) if main is not None else 1, residual if main is not None else 0, window,
    )


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _tnd_attention_metadata(plan, device, heads, dim, raw_ranges, ratio, window, has_keys, topk):
    """Describe independent raw and compressed coordinate systems to SMLA."""
    cu_q, cu_k, residuals, _ = plan.lengths(device)
    raw_lengths = tuple(end-start for start, end in raw_ranges)
    cu_raw = torch.tensor((0, *accumulate(raw_lengths)), device=device, dtype=torch.int32)
    _, _, metadata_op = _load_attention_ops()
    options = {"layout_q": "TND", "layout_kv": "TND", "cmp_ratio": ratio, "ori_mask_mode": 4,
               "cmp_mask_mode": 3 if has_keys else 0, "ori_win_left": window-1, "ori_win_right": 0}
    metadata_args = (heads, 1, dim)
    metadata_kwargs = {
        "cu_seqlens_q": cu_q, "cu_seqlens_ori_kv": cu_raw,
        "cu_seqlens_cmp_kv": cu_k if has_keys else None,
        "cmp_residual_kv": residuals if has_keys and ratio > 1 else None,
        "batch_size": len(plan.segments), "max_seqlen_q": max(plan.q_lengths),
        "max_seqlen_ori_kv": max(raw_lengths), "max_seqlen_cmp_kv": max(plan.k_lengths) if has_keys else 0,
        "ori_topk": 0, "cmp_topk": topk, "has_ori_kv": True, "has_cmp_kv": has_keys, **options,
    }
    metadata = metadata_op(*metadata_args, **metadata_kwargs)
    grad_metadata = None
    if _uses_attention_grad_metadata(device):
        grad_metadata = _load_attention_grad_metadata_op()(*metadata_args, **metadata_kwargs)
    return cu_q, cu_raw, cu_k if has_keys else None, residuals if has_keys else None, metadata, grad_metadata


class _SparseFlashMlaTND(torch.autograd.Function):
    """Native multi-document forward/backward; save all sequence tensors through autograd."""

    @staticmethod
    def forward(
            ctx: Any, query: torch.Tensor, raw: torch.Tensor, main: torch.Tensor | None,
            indices: torch.Tensor | None, sinks: torch.Tensor, scale: float, ratio: int, window: int,
            plan: CSATNDPlan, raw_ranges: tuple,
    ) -> torch.Tensor:
        """Save native output/LSE and independent raw/compressed cumulative lengths."""
        cu_q, cu_raw, cu_k, residuals, metadata, grad_metadata = _tnd_attention_metadata(
            plan, query.device, query.shape[1], query.shape[2], raw_ranges, ratio, window, main is not None,
            0 if indices is None else indices.shape[-1],
        )
        options = {"layout_q": "TND", "layout_kv": "TND", "softmax_scale": scale, "cmp_ratio": ratio,
                   "ori_mask_mode": 4, "cmp_mask_mode": 3 if main is not None else 0,
                   "ori_win_left": window-1, "ori_win_right": 0}
        forward, _, _ = _load_attention_ops()
        output, lse = forward(
            query, ori_kv=raw, cmp_kv=main, cmp_sparse_indices=indices, sinks=sinks,
            cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_raw, cu_seqlens_cmp_kv=cu_k,
            cmp_residual_kv=residuals if ratio > 1 else None, metadata=metadata,
            return_softmax_lse=True, **options,
        )
        ctx.save_for_backward(query, raw, main, indices, sinks, output, lse, cu_q, cu_raw, cu_k, residuals,
                              grad_metadata)
        ctx.options = options
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Return each physical bank's gradient to its autograd communication owner."""
        query, raw, main, indices, sinks, output, lse, cu_q, cu_raw, cu_k, residuals, grad_metadata = ctx.saved_tensors
        _, backward, _ = _load_attention_ops()
        dq, dr, dm, ds, _, _ = backward(
            query, grad_output.contiguous(), output, lse, ori_kv=raw, cmp_kv=main,
            cmp_sparse_indices=indices, sinks=sinks, cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_raw,
            cu_seqlens_cmp_kv=cu_k, cmp_residual_kv=residuals, metadata=grad_metadata, **ctx.options,
        )
        return dq, dr, dm if main is not None else None, None, ds, None, None, None, None, None


def sparse_flash_mla(
        query: torch.Tensor, raw_key: torch.Tensor, main_key: torch.Tensor | None,
        indices: torch.Tensor | None, sinks: torch.Tensor, scale: float, ratio: int,
        window: int, query_offset: int, segments: tuple, raw_key_offset: int = 0, main_key_offset: int = 0,
        raw_document_starts: tuple = (),
) -> torch.Tensor:
    """Batch packed documents in native TND with independently routed KV banks.

    Args:
        query: Local attention Q [batch, heads, queries, 512].
        raw_key: Full or halo raw KV [batch, 1, keys, 512].
        main_key: Full or document-prefix compressed KV [batch, compressed keys, 512], or None.
        indices: Sorted global compressed key IDs, invalid slots -1.
        sinks: Per-head scalar sink logits.
        scale: Attention dot-product scale.
        ratio: Compression ratio; zero selects pure SWA.
        window: Raw sliding-window size, including the current token.
        query_offset: Global position of the first local query.
        segments: Local Q start/end, compressed document start/prefix end and residual.
        raw_document_starts: Explicit (local Q start, raw document start) pairs for natural lengths.
        raw_key_offset: Global position of the first row in the compact raw KV bank.
        main_key_offset: Global compressed ID represented by row zero of main_key.

    Returns:
        Attention output [batch, queries, heads, 512]. A single document or
        ordinary physical batch uses BSND. Empty compressed prefixes form a
        separate SWA-only TND group without inventing compressed keys.
    """
    if len(segments) == 1:
        return _bsnd_sparse_flash_mla(
            query, raw_key, main_key, indices, sinks, scale, ratio, window, query_offset, segments[0],
            raw_key_offset, main_key_offset, raw_document_starts,
        )
    if query.shape[0] != 1:
        raise ValueError("Packed Sparse Flash MLA requires batch size one")
    if query.dtype != torch.bfloat16 or query.shape[-1] != 512 or window != 128:
        raise ValueError("V4 attention requires BF16, head_dim=512, and window=128")
    document_starts = dict(raw_document_starts)
    output = None
    for has_keys in (True, False):
        plan = csa_tnd_plan(segments, ratio, has_keys)
        if plan is None:
            continue
        raw_ranges = tuple(
            (max(document_starts.get(s, ks * max(ratio, 1)), query_offset+s-window+1)-raw_key_offset,
             query_offset+e-raw_key_offset)
            for s, e, ks, _, _ in plan.segments
        )
        raw = pack_ranges(raw_key.squeeze(0).squeeze(0), raw_ranges).unsqueeze(1)
        main = plan.key(main_key, main_key_offset).unsqueeze(1) if has_keys else None
        selected = plan.local_indices(indices) if has_keys else None
        part = _SparseFlashMlaTND.apply(
            plan.query(query.transpose(1, 2)), raw, main, selected, sinks.float(),
            scale, max(ratio, 1) if has_keys else 1, window, plan, raw_ranges,
        )
        # A complete Q partition is already ordered; a canvas would retain another full output.
        if plan.covers_queries(query.shape[2]):
            return part.unsqueeze(0)
        if output is None:
            output = torch.zeros_like(query.transpose(1, 2))
        plan.restore(part, output)
    return torch.zeros_like(query.transpose(1, 2)) if output is None else output


class _IndexedSparseFlashMla(torch.autograd.Function):
    """Original-token SparseFlashMla mode; its backward sums shared-bank dK and dV."""

    @staticmethod
    def forward(
        ctx: Any, query: torch.Tensor, key_value: torch.Tensor, tokens: torch.Tensor,
        lengths: torch.Tensor, scale: float,
        sequence_layout: CSATNDPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run absorbed forward with explicit per-query original-token routing."""
        forward, _, metadata_op = _load_attention_ops()
        query, key_value = query.contiguous(), key_value.contiguous()
        batch, length, heads, dim = query.shape
        active = lengths > 0
        # Use a harmless visible key for empty rows without modifying caller-owned routes.
        tokens = torch.cat((torch.where(active, tokens[..., 0], 0).unsqueeze(-1), tokens[..., 1:]), dim=-1)
        lengths = lengths.clamp_min(1)
        options = {"ori_topk_length": lengths, "batch_size": batch, "max_seqlen_q": length,
                   "max_seqlen_ori_kv": key_value.shape[1], "ori_topk": tokens.shape[-1], "cmp_topk": 0,
                   "cmp_ratio": 1, "ori_mask_mode": 0, "cmp_mask_mode": 0,
                   "layout_q": "BSND", "layout_kv": "BSND", "has_ori_kv": True, "has_cmp_kv": False}
        ctx.original_shapes = (query.shape, key_value.shape)
        if sequence_layout is not None:
            cu_q, cu_k = sequence_layout.cumulative(query.device, torch.int32)
            query, key_value = query.squeeze(0), key_value.squeeze(0)
            tokens, lengths, active = tokens.squeeze(0), lengths.squeeze(0), active.squeeze(0)
            options.update(ori_topk_length=lengths, batch_size=len(sequence_layout.q_lengths),
                           max_seqlen_q=max(sequence_layout.q_lengths),
                           max_seqlen_ori_kv=max(sequence_layout.k_lengths),
                           layout_q="TND", layout_kv="TND", cu_seqlens_q=cu_q, cu_seqlens_ori_kv=cu_k)
        ctx.layout = options["layout_q"]
        sequence_args = {name: value for name, value in options.items()
                         if name.startswith("cu_seqlens") or name.startswith("layout_")}
        metadata = metadata_op(heads, 1, dim, **options)
        grad_metadata = None
        if _uses_attention_grad_metadata(query.device):
            grad_metadata = _load_attention_grad_metadata_op()(heads, 1, dim, **options)
        # The official training kernel requires sinks. exp(-inf)=0 preserves no-sink MLA.
        sink = torch.full((heads,), float("-inf"), device=query.device, dtype=torch.float32)
        output, lse = forward(query, sinks=sink, ori_kv=key_value, ori_sparse_indices=tokens,
                              ori_topk_length=lengths, metadata=metadata, softmax_scale=scale,
                              ori_mask_mode=0, return_softmax_lse=True, **sequence_args)
        ctx.save_for_backward(query, key_value, tokens, lengths, output, lse, sink, active, grad_metadata)
        options.pop("ori_topk_length")
        ctx.options, ctx.scale = options, scale
        result_lse = lse.reshape(batch, length, heads).masked_fill(~active.reshape(batch, length, 1), float("-inf"))
        ctx.mark_non_differentiable(result_lse)
        return output.masked_fill(~active[..., None], 0).reshape(ctx.original_shapes[0]), result_lse

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_output: torch.Tensor, grad_lse: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        """Propagate output gradients; LSE is a detached teacher statistic."""
        del grad_lse
        query, key_value, tokens, lengths, output, lse, sink, active, grad_metadata = ctx.saved_tensors
        _, backward, _ = _load_attention_ops()
        gradients = backward(
            query, grad_output.reshape_as(query).masked_fill(~active[..., None], 0).contiguous(), output, lse,
            sinks=sink, ori_kv=key_value, ori_sparse_indices=tokens, ori_topk_length=lengths,
            metadata=grad_metadata, softmax_scale=ctx.scale, cmp_ratio=1, ori_mask_mode=0,
            cmp_mask_mode=0, layout_q=ctx.layout, layout_kv=ctx.layout,
            **{name: value for name, value in ctx.options.items() if name.startswith("cu_seqlens")},
        )
        return (gradients[0].reshape(ctx.original_shapes[0]), gradients[1].reshape(ctx.original_shapes[1]),
                None, None, None, None)


def indexed_sparse_flash_mla(
    query: torch.Tensor, key_value: torch.Tensor, indices: torch.Tensor, lengths: torch.Tensor,
    scale: float, sequence_layout: CSATNDPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run original-token MLA using the same official binding as CSA2.

    Args:
        query: Absorbed queries [B,Q,H,D].
        key_value: Shared original-token bank [B,K,1,D].
        indices: Document-local original-token IDs [B,Q,1,topk].
        lengths: Valid selected-token counts [B,Q,1].
        scale: Original model attention scale, before absorption.
        sequence_layout: Independent cumulative Q/K lengths for packed or CP queries.

    Returns:
        Attention output and detached per-head LSE for the KL teacher.
    """
    return _IndexedSparseFlashMla.apply(query, key_value, indices, lengths, scale, sequence_layout)
