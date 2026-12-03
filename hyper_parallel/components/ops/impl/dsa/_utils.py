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

from collections.abc import Callable

import torch


ReduceSum = Callable[[torch.Tensor], torch.Tensor]


def packed_segments(
    query_ends: torch.Tensor, key_ends: torch.Tensor,
) -> tuple[tuple[int, int, int, int], ...]:
    """Return query/key ranges for packed documents from cumulative ends."""
    q_ends, k_ends = query_ends.tolist(), key_ends.tolist()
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
