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
"""Shared packed layouts for compressed banks and explicit original-token routes."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate

import torch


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
