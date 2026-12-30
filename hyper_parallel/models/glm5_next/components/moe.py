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
"""GLM routing precision at the boundary of local and EP grouped experts."""

import torch
from torch import nn
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextMoE

from hyper_parallel.components.modules import GroupedExperts


class Glm5NextTrainingMoE(nn.Module):
    """Reuse the HF router and shared expert with the standard grouped expert family."""

    def __init__(self, source: Glm5NextTextMoE, num_layers: int) -> None:
        """Adopt the initialized projections without allocating a second parameter tree."""
        super().__init__()
        self.config = source.config
        mega = getattr(source.config, "use_megamoe", False)
        context = {"num_layers": num_layers}
        if mega:
            # The HF expert weights do not carry the router's top-k.
            context["module_configs"] = (source.config,)
        self.experts = GroupedExperts(module=source.experts, context=context, megakernel=mega)
        # The text model may already have initialized both adopted parameters.
        # Keep the outer multimodal post_init from drawing them a second time.
        if getattr(source.experts, "_is_hf_initialized", False) and not self.experts.gate_up_proj.is_meta:
            self.experts._is_hf_initialized = True  # pylint: disable=protected-access
        self.gate = source.gate
        self.shared_experts = source.shared_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Keep FP32 selection and match the expert compute dtype for fused token restoration.

        Args:
            hidden_states: Decoder states with the hidden dimension last.
        """
        # The HF router flattens with view. A TP sequence slice may leave gaps between rows.
        hidden_states = hidden_states.contiguous()
        _, weights, indices = self.gate(hidden_states)
        tokens = hidden_states.view(-1, hidden_states.shape[-1])
        routed = self.experts(tokens, indices, weights.to(tokens.dtype))
        return routed.view_as(hidden_states) + self.shared_experts(hidden_states)
