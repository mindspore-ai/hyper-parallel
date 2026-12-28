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
"""Packed attention metadata shared by modules and local attention operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import torch


_QUERY_LENGTH_ALIASES = (
    ("actual_seq_len", False), ("actual_q_len", False), ("actual_seq_qlen", False),
    ("cu_seq_lens", True), ("cu_seq_lens_q", True), ("cu_seqlens_q", True),
)
_KEY_LENGTH_ALIASES = (
    ("actual_seq_len", False), ("actual_kv_len", False), ("actual_seq_kvlen", False),
    ("cu_seq_lens", True), ("cu_seq_lens_k", True), ("cu_seq_lens_kv", True),
    ("cu_seqlens_k", True), ("cu_seqlens_kv", True),
)
PACKED_SEQUENCE_ARGUMENTS = frozenset(
    name for name, _ in _QUERY_LENGTH_ALIASES + _KEY_LENGTH_ALIASES
) | {"packed_seq_params"}


def valid_token_ranges(mask: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """Convert global Boolean [B,S] padding to host ranges once, before a stack of SWA layers.

    Args:
        mask: Boolean batch mask whose true positions identify the valid span in each row.
    """
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("Window padding must be a global Boolean [batch, sequence] mask")
    changes = torch.nn.functional.pad(mask, (1, 1), value=False)
    edges = (changes[:, 1:] != changes[:, :-1]).nonzero().tolist()
    offsets = [[] for _ in range(mask.shape[0])]
    for row, column in edges:
        offsets[row].append(column)
    if any(len(values) > 2 for values in offsets):
        raise ValueError("Removing interior padding holes changes sliding window distances")
    return tuple(tuple(values) if values else (0, 0) for values in offsets)


def validate_window_ranges(ranges: Any, batch: int, width: int) -> tuple[tuple[int, int], ...]:
    """Check one host interval per global row before dispatching to the layers.

    Args:
        ranges: Start and end offsets for each row.
        batch: Number of physical rows.
        width: Global tokens per row, including padding.
    """
    if not isinstance(ranges, (list, tuple)) or len(ranges) != batch:
        raise ValueError("window_valid_ranges must provide a host interval for every row")
    for row in ranges:
        if (not isinstance(row, (list, tuple)) or len(row) != 2
                or any(not isinstance(value, int) or isinstance(value, bool) for value in row)
                or not 0 <= row[0] <= row[1] <= width):
            raise ValueError("Window padding must use ordered host integers within each global row")
    return tuple(tuple(row) for row in ranges)


def _length_list(
    value: torch.Tensor | Sequence[int],
    *,
    includes_zero: bool,
) -> list[int]:
    """Normalize one cumulative-length representation."""
    if isinstance(value, torch.Tensor):
        if value.ndim != 1:
            raise ValueError("packed cumulative sequence lengths must be one-dimensional")
        value = value.tolist()
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
        raise ValueError("packed cumulative sequence lengths must be integers")
    lengths = [int(item) for item in value]
    if includes_zero:
        if not lengths or lengths[0] != 0:
            raise ValueError("cu_seq_lens must start with zero")
        lengths = lengths[1:]
    if not lengths or any(left >= right for left, right in zip([0] + lengths[:-1], lengths)):
        raise ValueError("packed cumulative sequence lengths must be strictly increasing")
    return lengths


def _coalesce_lengths(
    kwargs: dict[str, Any],
    aliases: tuple[tuple[str, bool], ...],
    *,
    name: str,
) -> list[int] | None:
    """Read equivalent length arguments and reject conflicting values."""
    candidates = []
    sources = (("", kwargs), ("packed_seq_params.", kwargs.get("packed_seq_params")))
    for prefix, source in sources:
        if source is None:
            continue
        for alias, includes_zero in aliases:
            value = source.get(alias) if isinstance(source, Mapping) else getattr(source, alias, None)
            if value is not None:
                candidates.append((prefix + alias, _length_list(value, includes_zero=includes_zero)))
    if not candidates:
        return None
    first_alias, first = candidates[0]
    for alias, candidate in candidates[1:]:
        if candidate != first:
            raise ValueError(
                f"conflicting {name} values were provided through "
                f"{first_alias!r} and {alias!r}"
            )
    return first


def resolve_packed_sequence_lengths(
    kwargs: dict[str, Any],
    query_tokens: int,
    key_tokens: int,
) -> tuple[list[int] | None, list[int] | None]:
    """Resolve supported packed-sequence argument aliases.

    Args:
        kwargs: Attention keyword arguments or a ``packed_seq_params`` carrier.
        query_tokens: Number of flattened query tokens.
        key_tokens: Number of flattened key/value tokens.

    Returns:
        Cumulative query and key/value sequence ends without leading zeros.
    """
    query_lengths = _coalesce_lengths(
        kwargs, _QUERY_LENGTH_ALIASES, name="query sequence lengths",
    )
    key_lengths = _coalesce_lengths(
        kwargs, _KEY_LENGTH_ALIASES, name="key/value sequence lengths",
    )
    if kwargs.get("packed_seq_params") is not None and query_lengths is None and key_lengths is None:
        raise ValueError("packed_seq_params must provide cumulative query and key/value sequence lengths")
    if (query_lengths is None) != (key_lengths is None):
        raise ValueError("packed attention requires both query and key/value lengths")
    if query_lengths is not None:
        if query_lengths[-1] != query_tokens:
            raise ValueError("the final query sequence length must equal the query token count")
        if key_lengths[-1] != key_tokens:
            raise ValueError(
                "the final key/value sequence length must equal the key/value token count"
            )
    return query_lengths, key_lengths
