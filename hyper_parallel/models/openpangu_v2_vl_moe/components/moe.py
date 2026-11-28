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
"""Model-owned routing and balance state composed with shared expert families."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.functional.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules import GroupedExperts, SharedExpert
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.router import routing_scores
from hyper_parallel.components.modules.mlp.swiglu_mlp import swiglu_activation

from ..configuration_openpangu_v2vl import OpenPanguV2VLTextConfig


class OpenPanguV2Router(nn.Module):
    """Keep Pangu projection precision, group selection and checkpoint names."""

    def __init__(self, config: OpenPanguV2VLTextConfig) -> None:
        """Construct a router with unnormalized scores scaled before bias selection."""
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.score_func = "sigmoid" if config.moe_use_sigmoid_gating else "softmax"
        self.route_scale = config.routed_scaling_factor
        self.num_expert_groups = config.n_group if config.n_group and config.n_group > 1 else None
        self.num_limited_groups = config.topk_group if self.num_expert_groups is not None else None
        if self.top_k < 1 or self.top_k > self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if self.num_expert_groups is not None:
            if (self.num_limited_groups is None or self.num_limited_groups < 1
                    or self.num_experts % self.num_expert_groups
                    or self.num_limited_groups > self.num_expert_groups
                    or self.top_k > self.num_limited_groups * (self.num_experts // self.num_expert_groups)):
                raise ValueError("expert groups must divide experts and cover the selected top_k")
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False)

    def forward(self, x: torch.Tensor, expert_bias: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return unbiased weights, expert IDs and token counts using shared score math."""
        # Public Gate projects FP32 operands and scales after TopK; both differ from Pangu.
        scores = routing_scores(self.gate(x).float(), self.score_func)
        if self.route_scale != 1.0:
            scores = scores * self.route_scale
        selection = scores
        if self.num_expert_groups is not None:
            grouped = scores.view(scores.shape[0], self.num_expert_groups, -1)
            groups = grouped.max(dim=-1).values.topk(self.num_limited_groups, dim=-1).indices
            mask = scores.new_zeros(scores.shape[0], self.num_expert_groups)
            mask.scatter_(1, groups, 1.0)
            mask = mask.unsqueeze(-1).expand_as(grouped).reshape_as(scores)
            selection = scores.masked_fill(mask == 0, float("-inf"))
        if expert_bias is not None:
            selection = selection + expert_bias.float()
        indices = selection.topk(self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        counts = torch.bincount(indices.flatten(), minlength=self.num_experts)
        return weights, indices, counts


class OpenPanguV2MoE(nn.Module):
    """Keep Pangu routing policy outside the shared routed-expert implementation."""

    def __init__(self, config: OpenPanguV2VLTextConfig) -> None:
        """Build the router, routed experts, optional shared expert and balance state."""
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        # The baseline always routes with checkpoint bias and updates it from step-end token counts.
        self.enable_expert_bias = True
        self.load_balance_coeff = (
            config.moe_aux_loss_coeff if config.moe_router_load_balancing_type == "aux_loss" else None
        )
        self.sequence_partition_group = None
        self.last_aux_loss = None
        self.router = OpenPanguV2Router(config)
        self.experts = GroupedExperts(config=GroupedExpertsConfig(
            num_experts=self.num_experts, hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size or config.intermediate_size,
            routing_weight_mode="output", init_method_std=config.moe_init_method_std,
            num_layers=config.num_hidden_layers + config.num_nextn_predict_layers,
            activation=swiglu_activation,
        ))
        self.shared_expert = None
        if config.n_shared_experts:
            source = nn.Module()
            source.config = SimpleNamespace(
                hidden_size=config.hidden_size,
                intermediate_size=config.n_shared_experts * (config.moe_intermediate_size or config.intermediate_size),
                hidden_act="silu", use_fused_swiglu=config.use_fused_swiglu,
            )
            # Source construction preserves the activation choice; direct config always selects fused SwiGLU.
            width = source.config.intermediate_size
            source.gate_proj = nn.Linear(config.hidden_size, width, bias=config.mlp_bias)
            source.up_proj = nn.Linear(config.hidden_size, width, bias=config.mlp_bias)
            source.down_proj = nn.Linear(width, config.hidden_size, bias=config.mlp_bias)
            self.shared_expert = SharedExpert(module=source)
        self.register_buffer("expert_bias", torch.zeros(self.num_experts))
        self.register_buffer("tokens_per_expert", torch.zeros(self.num_experts))

    def _load_balance_loss(self, scores: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Use selected-score balance loss with optional sequence-partition statistics."""
        if scores.shape[0] == 0:
            return scores.sum()
        counts = torch.bincount(indices.flatten(), minlength=self.num_experts).to(scores.dtype)
        partitions = 1
        if self.sequence_partition_group is not None:
            partitions = dist.get_world_size(self.sequence_partition_group)
            dist.all_reduce(counts, group=self.sequence_partition_group)
        token_count = scores.shape[0] * partitions
        fractions = counts / (token_count * self.top_k)
        probabilities = scores.new_zeros(self.num_experts).scatter_add(0, indices.flatten(), scores.flatten())
        return self.num_experts * (fractions * probabilities / token_count).sum()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route tokens while retaining Pangu's weighting before the expert's first projection."""
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        scores, indices, counts = self.router(flat, self.expert_bias)
        with torch.no_grad():
            self.tokens_per_expert.add_(counts.to(self.tokens_per_expert.dtype))
        aux_loss = None
        if self.load_balance_coeff is not None:
            aux_loss = self.load_balance_coeff * self._load_balance_loss(scores, indices)
            self.last_aux_loss = aux_loss.detach()
            scores = aux_loss_auto_scale(scores, aux_loss)
        else:
            self.last_aux_loss = None
        # Keep FP32 route multiplication and the baseline expert-major scatter order.
        order = indices.flatten().argsort(stable=True)
        token_indices = order // self.top_k
        slots = flat[token_indices] * scores.flatten()[order].unsqueeze(-1)
        slot_ids = indices.flatten()[order].unsqueeze(-1)
        # Restore the activation dtype after FP32 routing; shared GMM requires matching input and weight dtypes.
        values = self.experts(slots.to(flat.dtype), slot_ids, torch.ones_like(slot_ids, dtype=scores.dtype))
        values = values.to(slots.dtype)
        output = values.new_zeros(flat.shape).scatter_add(
            0, token_indices.unsqueeze(-1).expand_as(values), values,
        )
        if self.shared_expert is not None:
            output = output + self.shared_expert(flat)
        output = output.reshape_as(hidden_states)
        if aux_loss is not None:
            output._load_balance_loss = aux_loss  # pylint: disable=protected-access
        return output

    @torch.no_grad()
    def update_expert_bias(self, lr: float = 1e-3, num_recomputations: int = 1) -> None:
        """Update selection-only correction bias after the framework synchronizes counts."""
        if not self.enable_expert_bias:
            return
        counts = self.tokens_per_expert / num_recomputations
        self.expert_bias.add_(lr * torch.sign(counts.mean() - counts))
        self.tokens_per_expert.zero_()
