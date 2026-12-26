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
"""Qwen3.5 MoE replacements: preserved-parameter gated GQA and offset RMSNorm.

The replacements keep every source parameter identity, name and initialization
so the optimizer layout and initial parameter hash are unchanged.  The gated
GQA keeps the original Q/K/V projections and dynamically packs their weights
into HP's grouped Q/K/V/gate order for one GEMM per layer.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from hyper_parallel.components.modules.attention.gated_grouped_query_attention.gated_grouped_query_attention import (
    GatedGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.ops import grouped_query_attention
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.models.replacement import module_replacement


def _pack_gated_qkv(q_weight: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor,
                    num_key_value_heads: int, num_key_value_groups: int,
                    head_dim: int, v_head_dim: int) -> torch.Tensor:
    """Differentiably pack separate Q/gate, K and V weights into grouped rows."""
    q_gate = q_weight.reshape(
        num_key_value_heads, num_key_value_groups, 2, head_dim, q_weight.shape[-1],
    )
    query, gate = q_gate.unbind(2)
    query = query.reshape(num_key_value_heads, num_key_value_groups * head_dim, q_weight.shape[-1])
    gate = gate.reshape(num_key_value_heads, num_key_value_groups * head_dim, q_weight.shape[-1])
    key = k_weight.reshape(num_key_value_heads, head_dim, k_weight.shape[-1])
    value = v_weight.reshape(num_key_value_heads, v_head_dim, v_weight.shape[-1])
    return torch.cat((query, key, value, gate), dim=1).flatten(0, 1)


class PreservedGatedGroupedQueryAttention(GatedGroupedQueryAttentionModule):
    """CP1 HP gated GQA that keeps the original HF Q/K/V parameter children."""

    def __init__(self, *, module: nn.Module, offset_norm: bool = False) -> None:
        """Retain the source attention children and copy its algorithm options."""
        nn.Module.__init__(self)
        config = module.config
        self.config = config
        self.layer_idx = getattr(module, "layer_idx", None)
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        if self.num_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.qk_head_dim = int(getattr(module, "head_dim", getattr(config, "head_dim", 0)))
        self.v_head_dim = self.qk_head_dim
        if (self.num_key_value_heads, self.num_key_value_groups, self.qk_head_dim) != (2, 8, 256):
            raise ValueError("Unexpected Qwen3.5 gated GQA geometry")
        self.qkv_split_sizes = (
            self.num_key_value_groups * self.qk_head_dim,
            self.qk_head_dim,
            self.v_head_dim,
        )
        self.qkv_group_width = sum(self.qkv_split_sizes)
        self.gated_qkv_group_width = self.qkv_group_width + self.num_key_value_groups * self.qk_head_dim
        self.fuse_qkv = True
        self._config_initialization = False
        self._source_is_fused = False
        self._source_projection_names = ("q_proj", "k_proj", "v_proj")
        self.attention_interface = grouped_query_attention
        self.scaling = getattr(module, "scaling", self.qk_head_dim ** -0.5)
        dropout = getattr(module, "attention_dropout", 0.0)
        self.attention_dropout = dropout.p if isinstance(dropout, nn.Dropout) else float(dropout)
        self.is_causal = getattr(module, "is_causal", True)
        self.sliding_window = getattr(config, "sliding_window", None)
        self.rotary_interleaved = getattr(
            module, "rotary_interleaved",
            getattr(config, "rope_interleave", getattr(config, "rope_interleaved", False)),
        )
        if any(getattr(module, name).bias is not None for name in ("q_proj", "k_proj", "v_proj", "o_proj")):
            raise ValueError("Expected bias-free gated GQA projections")
        for name, child in module.named_children():
            if offset_norm and name in ("q_norm", "k_norm"):
                child = OffsetRMSNormModule(module=child)
                child._hp_reset_after_materialization = True  # pylint: disable=protected-access
            setattr(self, name, child)
        self.train(module.training)

    def split_projection(self, hidden_states: torch.Tensor) -> tuple:
        """Project all four branches with one GEMM over dynamically packed weights."""
        weights = [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight]
        local = [weight.to_local() if isinstance(weight, DTensor) else weight for weight in weights]
        packed = _pack_gated_qkv(
            local[0], local[1], local[2], self.num_key_value_heads, self.num_key_value_groups,
            self.qk_head_dim, self.v_head_dim,
        )
        shape = hidden_states.shape[:-1]
        projected = functional.linear(hidden_states, packed).view(
            *shape, self.num_key_value_heads, self.gated_qkv_group_width,
        )
        query, key, value, gate = projected.split(
            (*self.qkv_split_sizes, self.num_key_value_groups * self.qk_head_dim), dim=-1,
        )
        return (
            query.reshape(*shape, self.num_heads, self.qk_head_dim),
            key,
            value,
            gate.reshape(*shape, -1),
        )

    def make_transforms(self) -> list:
        """No checkpoint transform is needed; every source parameter is retained."""
        return []


@module_replacement
def gated_gqa(*, module: nn.Module, module_fqn: str, context: Any, offset_norm: bool = False) -> nn.Module:
    """Replacement factory for Qwen3.5 full-attention layers."""
    del module_fqn, context
    return PreservedGatedGroupedQueryAttention(module=module, offset_norm=offset_norm)


@module_replacement
def offset_rms_norm(*, module: nn.Module, module_fqn: str, context: Any) -> nn.Module:
    """Replacement factory for language-model zero-centered RMSNorms."""
    del module_fqn, context
    return OffsetRMSNormModule(module=module)
