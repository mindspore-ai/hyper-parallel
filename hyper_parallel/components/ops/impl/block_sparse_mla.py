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
"""Block-routed MLA: one shared KV bank, with eager and official CANN implementations."""
from __future__ import annotations

from typing import Protocol

import torch

from hyper_parallel.components.csa_layout import CSATNDPlan, causal_prefix_plan
from .dsa._sparse_flash_mla import indexed_sparse_flash_mla

from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec
from .block_sparse_attention import (
    complete_block_pattern, native_block_sparse_attention, sort_routing_indices, validate_inputs,
)


class BlockSparseMLAFn(Protocol):
    """Absorbed Q [B,S,H,D] and one shared KV bank [B,S,1,D]."""

    def __call__(self, query: torch.Tensor, key_value: torch.Tensor, indices: torch.Tensor, *,
                 block_size: int, scale: float,
                 sequence_layout: CSATNDPlan | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return absorbed output and detached LSE, retaining the model's original scale."""


BLOCK_SPARSE_MLA = OpSpec[BlockSparseMLAFn](config_key="block_sparse_mla")


def native_block_sparse_mla(
    query: torch.Tensor, key_value: torch.Tensor, indices: torch.Tensor, *, block_size: int, scale: float,
    sequence_layout: CSATNDPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the shared-bank eager reference without physically expanding KV heads."""
    return native_block_sparse_attention(query, key_value, key_value, indices, block_size=block_size,
                                         scale=scale,
                                         sequence_layout=sequence_layout)


def _mla_token_pattern(indices, block_size, sequence_layout: CSATNDPlan | None = None):
    """Expand routing IDs, not KV, and compact each query's visible incomplete tail."""
    ids, counts = complete_block_pattern(indices, block_size, sequence_layout)
    slots = torch.arange(ids.shape[-1], device=ids.device)
    tokens = ids[..., None] * block_size + torch.arange(block_size, device=ids.device)
    valid = slots < counts[..., None]
    length = indices.shape[1] if sequence_layout is None else max(sequence_layout.k_lengths)
    tokens = torch.where(valid[..., None], tokens, length).flatten(-2)
    positions = (torch.arange(indices.shape[1], device=ids.device) if sequence_layout is None
                 else sequence_layout.query_positions(ids.device)) + 1
    tail = positions[:, None] // block_size * block_size + torch.arange(block_size - 1, device=ids.device)
    tail = torch.where(tail < positions[:, None], tail, length).expand(ids.shape[0], -1, -1)
    tokens = sort_routing_indices(torch.cat((tokens, tail), dim=-1), length)
    lengths = (counts * block_size + (positions % block_size)[None]).unsqueeze(-1)
    return torch.where(tokens < length, tokens, -1).to(torch.int32).unsqueeze(2), lengths.to(torch.int32)


def _cann_block_sparse_mla(query, key_value, indices, *, block_size, scale,
                           sequence_layout: CSATNDPlan | None = None):
    tokens, lengths = _mla_token_pattern(indices, block_size, sequence_layout)
    return indexed_sparse_flash_mla(query, key_value, tokens, lengths, scale, sequence_layout)


def _load_native():
    return native_block_sparse_mla


def _load_cann():
    return _cann_block_sparse_mla


def register_block_sparse_mla(registry: OpRegistry) -> None:
    """Register absorbed MLA separately from QSA's independent Q/K/V attention."""
    registry.register_family("block_sparse_mla", specs=(BLOCK_SPARSE_MLA,))
    registry.register_impl(BLOCK_SPARSE_MLA, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
    registry.register_impl(BLOCK_SPARSE_MLA, name="cann", devices=("npu",), load=_load_cann)


def block_sparse_mla(
    query: torch.Tensor, key_value: torch.Tensor, indices: torch.Tensor, *,
    block_size: int, scale: float,
    sequence_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend absorbed queries to selected blocks of a shared latent KV bank.

    Args:
        query: Absorbed query states [B, Sq, H, D].
        key_value: Shared latent key/value bank [B, Sk, 1, D].
        indices: Document-local complete block IDs [B, Sq, K], padded with -1.
        block_size: Number of original tokens represented by one block ID.
        scale: Original model attention scale, unchanged by projection absorption.
        sequence_lengths: Optional paired query/key document lengths for packed or CP inputs.

    Returns:
        Absorbed attention output shaped like query and detached logsumexp [B, Sq, H].

    Notes:
        All heads share the selected block IDs. The visible incomplete tail is always
        included, and KV gradients include both key and value contributions.
    """
    sequence_layout = None if sequence_lengths is None else causal_prefix_plan(*sequence_lengths)
    validate_inputs(query, key_value, key_value, indices, block_size, scale, sequence_layout)
    if key_value.shape[2] != 1:
        raise ValueError("block sparse MLA requires a single shared KV head")
    operation = _select_for_call(BLOCK_SPARSE_MLA, device=query.device)
    return operation(query, key_value, indices, block_size=block_size, scale=scale,
                     sequence_layout=sequence_layout)
