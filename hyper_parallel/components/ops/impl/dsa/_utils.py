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
"""Internal packed-document tensor operations shared by attention backends."""

from __future__ import annotations

from collections.abc import Callable

import torch
from packaging.version import Version
from torch.fx.experimental.proxy_tensor import get_proxy_mode


ReduceSum = Callable[[torch.Tensor], torch.Tensor]
_MAX_FP32_BANK_BYTES = 128 * 1024 * 1024


_SPECIALIZES_SYMBOLIC_MATMUL = Version(torch.__version__).release[:2] in ((2, 10), (2, 11), (2, 12))


def needs_symbolic_matmul_workaround(length: int | torch.SymInt) -> bool:
    """Only work around size specialization during symbolic make_fx capture."""
    return _SPECIALIZES_SYMBOLIC_MATMUL and isinstance(length, torch.SymInt) and get_proxy_mode() is not None


def batched_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Multiply [B, H, M, K] by [B, 1, K, N] without specializing symbolic sizes.

    Broadcast matmul on PyTorch 2.10-2.12 can read concrete sizes during tracing.
    Expand the shared bank explicitly before combining the batch dimensions.
    """
    right = right.expand(-1, left.shape[1], -1, -1)
    result = torch.bmm(left.flatten(0, 1), right.flatten(0, 1))
    return result.unflatten(0, left.shape[:2])


def packed_segments(
    query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Return query/key ranges for packed documents from cumulative ends."""
    q_ends = query_ends.tolist() if isinstance(query_ends, torch.Tensor) else query_ends
    k_ends = key_ends.tolist() if isinstance(key_ends, torch.Tensor) else key_ends
    if len(q_ends) != len(k_ends):
        raise ValueError("Packed DSA query and key lengths must describe the same documents")
    return tuple(zip([0, *q_ends[:-1]], q_ends, [0, *k_ends[:-1]], k_ends))


def selected_packed_keys(
    key: torch.Tensor, indices: torch.Tensor, *, causal_end: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather document-local key IDs in T,N,K,D layout and return validity."""
    valid = (indices >= 0) & (indices < key.shape[0]) & (indices <= causal_end[:, None, None])
    positions = indices.clamp(0, max(0, key.shape[0] - 1)).long()
    heads = torch.arange(key.shape[1], device=key.device)[None, :, None]
    return key[positions, heads], valid


def selected_packed_scores(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Dot grouped query heads and selected keys in T,N,G,K layout."""
    grouped = query.unflatten(1, (keys.shape[1], -1))
    return torch.einsum("tngd,tnkd->tngk", grouped.float(), keys.float())


def gather_selected_keys(bank: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather batch-local nonnegative indices without multidimensional indexing.

    Args:
        bank: Key bank with shape [batch, keys, dimension].
        indices: Safe, nonnegative indices with shape [batch, queries, selected].
    """
    offsets = torch.arange(bank.shape[0], device=bank.device).view(-1, 1, 1) * bank.shape[1]
    flat_indices = (indices + offsets).reshape(-1)
    selected = bank.reshape(-1, bank.shape[-1]).index_select(0, flat_indices)
    return selected.reshape(*indices.shape, bank.shape[-1])


def teacher_bank(bank: torch.Tensor, selected_count: int) -> torch.Tensor:
    """Cast a bank only if it saves a larger gathered low-precision temporary."""
    cast_bytes = bank.numel() * 4
    gathered_bytes = selected_count * bank.shape[-1] * bank.element_size()
    if (bank.dtype != torch.float32 and cast_bytes <= _MAX_FP32_BANK_BYTES
            and cast_bytes < gathered_bytes):
        return bank.float()
    return bank


def gather_selected_keys_fp32(bank: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Choose the smaller temporary without converting an unbounded global bank.

    Args:
        bank: Key bank with shape [batch, keys, dimension].
        indices: Nonnegative key IDs with shape [batch, queries, selected].
    """
    return gather_selected_keys(teacher_bank(bank, indices.numel()), indices).float()


def selected_mass(query: torch.Tensor, key: torch.Tensor, indices: torch.Tensor, sinks: torch.Tensor,
                  scale: float) -> torch.Tensor:
    """Compute selected probabilities summed over this rank's main heads."""
    with torch.no_grad(), torch.autocast(device_type=query.device.type, enabled=False):
        width = indices.shape[-1]
        if width == 0:
            return query.new_zeros(indices.shape, dtype=torch.float32)
        valid = indices >= 0
        selected = gather_selected_keys_fp32(key, indices.clamp_min(0).long())
        queries = query.float()
        scores = torch.einsum("bhqd,bqkd->bhqk", queries, selected) * scale
        del selected, queries
        scores.masked_fill_(~valid.unsqueeze(1), -1.0e9)
        sink_logits = sinks.float().view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
        probabilities = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)
        target = probabilities[..., :-1].masked_fill(~valid.unsqueeze(1), 0).sum(dim=1)
        return target
