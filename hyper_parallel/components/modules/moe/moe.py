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
"""Compose module-family members into a mixture-of-experts layer."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.moe.chunked_moe import chunked_moe, validate_chunk_config
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.components.modules.moe.router import GateModule
from hyper_parallel.components.modules.moe.shared_expert import SharedExpertModule


class MoE(nn.Module):
    """Combine the local router, grouped experts and an optional shared expert.

    Args:
        router_config: Configuration accepted by :class:`GateModule`.
        experts_config: Configuration for the routed experts.
        shared_expert_config: Optional configuration accepted by :class:`SharedExpertModule`.
        chunk_size: Optional number of local source tokens per training block.
        chunk_overlap: Bounded schedule (none, forward, backward, both).
        chunk_overlap_grad: Overlap the output gradient exchange with the NPU expert replay.
        chunk_return_overlap: Use "shared" to overlap gradient returns with the shared backward.
        chunk_cache_bytes: Maximum bytes per EP rank for one cached expert input in this layer.
    """

    def __init__(
        self, *, router_config: Any, experts_config: GroupedExpertsConfig,
        shared_expert_config: Any = None, chunk_size: int | None = None, chunk_overlap: str = "none",
        chunk_overlap_grad: bool = False, chunk_return_overlap: str = "none", chunk_cache_bytes: int = 0,
    ) -> None:
        """Construct the local members from their algorithm configuration."""
        super().__init__()
        validate_chunk_config(chunk_size, chunk_overlap, chunk_overlap_grad=chunk_overlap_grad,
                              chunk_return_overlap=chunk_return_overlap, chunk_cache_bytes=chunk_cache_bytes)
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        self.chunk_overlap_grad = chunk_overlap_grad
        self.chunk_return_overlap = chunk_return_overlap
        self.chunk_cache_bytes = chunk_cache_bytes
        self.gate = GateModule(config=router_config)
        self.experts = GroupedExpertsModule(config=experts_config)
        self.shared_experts = (
            SharedExpertModule(config=shared_expert_config) if shared_expert_config is not None else None
        )

    def forward(
        self, hidden_states: torch.Tensor, *, correction_bias: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None, sequence_ids: torch.Tensor | None = None,
        num_sequences: int | None = None, global_partition_groups: tuple | None = None,
    ) -> torch.Tensor:
        """Route the tokens and add the optional shared expert contribution.

        Args:
            hidden_states: Token activations of shape [..., hidden_size].
            correction_bias: Optional selection-only expert bias.
            token_mask: Boolean mask selecting tokens for balancing statistics.
            sequence_ids: Logical sample IDs for packed sequences.
            num_sequences: Number of logical samples when sequence_ids is provided.
            global_partition_groups: Optional global DP/CP/TP groups for global_aux_loss.

        Returns:
            Expert output in the original token shape and order.
        """
        _, weights, indices = self.gate(
            hidden_states, correction_bias=correction_bias, token_mask=token_mask,
            sequence_ids=sequence_ids, num_sequences=num_sequences,
            global_partition_groups=global_partition_groups,
        )
        if self.training and self.chunk_size is not None:
            return chunked_moe(self, hidden_states, indices, weights)
        routed = self.experts(hidden_states, indices, weights)
        if self.shared_experts is None:
            return routed
        shared = self.shared_experts(hidden_states)
        if isinstance(shared, tuple):
            shared, bias = shared
            if bias is not None:
                shared = shared + bias
        return routed + shared
