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
"""One GLM next-token prediction block with checkpoint-compatible names."""

from copy import copy

import torch
from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextAttention, Glm5NextTextMoE, Glm5NextTextRMSNorm,
)

from hyper_parallel.components.modules import KPoolSparseAttention


class Glm5NextMTP(nn.Module):
    """Predict the second future token with a separate attention and MoE block."""

    def __init__(self, config: Glm5NextTextConfig) -> None:
        """Keep the extra decoder outside the HF trunk's layer count."""
        super().__init__()
        width, eps = config.hidden_size, config.rms_norm_eps
        self.enorm = Glm5NextTextRMSNorm(width, eps)
        self.hnorm = Glm5NextTextRMSNorm(width, eps)
        self.eh_proj = nn.Linear(2 * width, width, bias=False)
        self.input_layernorm = Glm5NextTextRMSNorm(width, eps)
        self.post_attention_layernorm = Glm5NextTextRMSNorm(width, eps)
        extra = copy(config)
        extra.indexer_types = [*config.indexer_types[:config.num_hidden_layers], "full"]
        self.self_attn = KPoolSparseAttention(
            module=Glm5NextTextAttention(extra, config.num_hidden_layers),
            indexer_loss_coeff=getattr(config, "indexer_loss_coeff", 0.0),
        )
        self.mlp = Glm5NextTextMoE(config)
        self.shared_head = nn.Module()
        self.shared_head.norm = Glm5NextTextRMSNorm(width, eps)

    def forward(self, hidden: torch.Tensor, next_embedding: torch.Tensor) -> torch.Tensor:
        """Fuse trunk output at t with the input embedding at t+1.

        Args:
            hidden: Last normalized decoder state.
            next_embedding: Next token embedding aligned before sequence partitioning.
        """
        hidden = self.eh_proj(torch.cat((self.enorm(next_embedding), self.hnorm(hidden)), dim=-1))
        hidden = hidden + self.self_attn(self.input_layernorm(hidden))[0]
        return self.shared_head.norm(hidden + self.mlp(self.post_attention_layernorm(hidden)))
