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
"""Qwen4 Exp routed and shared experts.

Upstream: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/
qwen4_exp/modeling_qwen4_exp.py
Reference Transformers: 5.24.1 (checkpoint/precision); repository compatibility: 5.19.0.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.module_family import (
    build_family,
    get_module_family,
    register_module_family,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import (
    EPGroupedExperts,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.components.ops import swiglu


class _SharedExpert(hf.Qwen4ExpTextMLP):
    """Keep separate HF projection weights and fuse the activation and multiply."""

    def forward(self, x: Tensor) -> Tensor:
        """Apply the gate before the up-projection half."""
        return self.down_proj(swiglu(torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)))


class _Qwen4RoutingMixin:
    """Match HF per-expert BF16 accumulation on CPU while retaining grouped GEMMs and EP transport."""

    def validate_and_flatten_inputs(self, hidden_states: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> Tensor:
        """Keep the existing 2D view shared by the gate and both expert branches."""
        flat = super().validate_and_flatten_inputs(hidden_states, topk_ids, topk_weights)
        return hidden_states if hidden_states.ndim == 2 else flat

    def permute(self, hidden_states: Tensor, topk_ids: Tensor, topk_weights: Tensor) -> tuple:
        """Gather each expert independently so backward sums its contributions in reverse order."""
        if hidden_states.device.type != "cpu" or hidden_states.dtype != torch.bfloat16 or not topk_ids.numel():
            return super().permute(hidden_states, topk_ids, topk_weights)
        # HF gathers each expert in (top-k slot, token) order. Changing the row order
        # changes the reduction order of the BF16 expert weight gradients.
        tokens, top_k = topk_ids.shape
        ids, order = topk_ids.t().flatten().sort(stable=True)
        counts = ids.bincount(minlength=self.config.num_experts)
        rows = order % tokens
        hidden = torch.cat([hidden_states[group] for group in rows.split(counts.tolist()) if group.numel()])
        inverse = order.argsort().view(top_k, tokens).t().reshape(-1)
        return hidden, ids, counts, None, inverse

    def unpermute(self, values: Tensor, unpermute_indices: Tensor, topk_weights: Tensor, output_shape: tuple) -> Tensor:
        """Round after each expert contribution, as in the HF index_add_ loop."""
        if values.device.type != "cpu" or values.dtype != torch.bfloat16 or not values.numel():
            return super().unpermute(values, unpermute_indices, topk_weights, output_shape)
        weighted = values * topk_weights.flatten()[unpermute_indices.argsort(), None]
        slots = unpermute_indices.view_as(topk_weights).sort(dim=1).values
        combined = values.new_zeros((topk_weights.shape[0], values.shape[-1]))
        for slot in slots.unbind(1):
            combined = combined + weighted[slot].to(values.dtype)
        return combined.reshape(output_shape)


class Qwen4ExpGroupedExperts(_Qwen4RoutingMixin, GroupedExpertsModule):
    """Local routed experts."""


class Qwen4ExpEPGroupedExperts(_Qwen4RoutingMixin, EPGroupedExperts):
    """Routed experts with the standard expert-parallel dispatcher."""


def _build_experts(*, config: GroupedExpertsConfig, context: dict | None, overlap_shared_expert: bool) -> nn.Module:
    return build_family(_build_experts, config=config, context=context, overlap_shared_expert=overlap_shared_expert)


_EXPERTS = get_module_family(GroupedExperts)
register_module_family(replace(
    _EXPERTS, name="qwen4_exp_grouped_experts", baseline=_build_experts,
    variants={**_EXPERTS.variants,
              "local": f"{__name__}.Qwen4ExpGroupedExperts", "ep": f"{__name__}.Qwen4ExpEPGroupedExperts"},
))


class Qwen4ExpTextSparseMoeBlock(hf.Qwen4ExpTextSparseMoeBlock):
    """Compose HF routing and shared-expert math with a single packed expert table."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, context: dict | None = None) -> None:
        """Construct the final experts directly to avoid allocating a second MoE."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        if config.hidden_act != "silu":
            raise ValueError("Qwen4 Exp grouped experts require SwiGLU")
        self.gate = hf.Qwen4ExpTextTopKRouter(config)
        self.experts = _build_experts(
            config=GroupedExpertsConfig(
                num_experts=config.num_experts,
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
                routing_weight_mode="output",
                init_method_std=config.initializer_range,
                num_layers=config.num_hidden_layers,
                top_k=config.num_experts_per_tok,
            ),
            context=context,
            overlap_shared_expert=False,
        )
        self.shared_expert = _SharedExpert(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Pack a CP sequence slice before HF flattens batch and sequence with view.

        Args:
            hidden_states: Local tokens with shape [batch, local_sequence, hidden_size].
        """
        return super().forward(hidden_states.contiguous())
