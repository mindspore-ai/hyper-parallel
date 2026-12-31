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
"""Allocate Host Engram owner storage; pretrained reads use the common HF loader."""

import hashlib
from collections.abc import Mapping

import torch
from torch import nn

from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.models.external_state import ExternalLoadContext


def _seed_owner_rows(fqn: str, table: HostEngramTable) -> torch.Tensor:
    """Initialize each owner row independently of vocabulary data-parallel replica placement."""
    rows = torch.empty((table.rows_per_owner, table.width), dtype=torch.float32)
    generator = torch.Generator(device="cpu")
    layer_seed = int.from_bytes(hashlib.sha256(fqn.encode()).digest()[:8], "little")
    for local_row in range(table.rows_per_owner):
        generator.manual_seed((1729 + layer_seed + table.global_row_start + local_row) % (2**63 - 1))
        rows[local_row] = torch.randn(table.width, generator=generator)
    return rows


def allocate_owner_rows(model: nn.Module, tables: Mapping[str, HostEngramTable],
                        context: ExternalLoadContext) -> None:
    """Allocate CPU FP32 owner rows without performing checkpoint reads.

    Args:
        model: Model whose tables are materialized.
        tables: Named owner-local tables retaining their Parameter identities.
        context: Whether the shared HF loader will fill the allocated storage.
    """
    del model
    for fqn, table in tables.items():
        rows = (torch.zeros((table.rows_per_owner, table.width), dtype=torch.float32)
                if context.load_base_model else _seed_owner_rows(fqn, table))
        # swap_tensors also swaps autograd metadata. Keep the trainability
        # selected before sharding when materializing the owner storage.
        owner = nn.Parameter(rows.contiguous(), requires_grad=table.weight.requires_grad)
        torch.utils.swap_tensors(table.weight, owner)
        table.weight._is_hf_initialized = not context.load_base_model  # pylint: disable=protected-access
