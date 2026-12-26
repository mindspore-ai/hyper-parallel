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
"""Optional teacher-forced draft prediction over pre-mixer residual streams."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextConfig,
    Qwen4ExpTextRotaryEmbedding,
)

from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNorm

from .decoder import DecoderInitialization, Qwen4ExpTextDecoderLayer, build_residual
from .sequence import head_input, local_slice, sequence_context


@dataclass
class DraftInputs:
    """Carry differentiable activations for one call without hooks or module-global caches."""

    streams: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    mask: torch.Tensor | None = None


class Qwen4ExpMultiTokenPrediction(DecoderInitialization, Qwen4ExpPreTrainedModel):
    """Predict one extra token from the decoder's pre-mixer streams and next-token embedding."""

    def __init__(self, config: Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Construct the draft layer and its independently parameterized residual mixer."""
        self.cp = sequence_context(context)
        self.sp = None
        draft = deepcopy(config)
        draft.num_hidden_layers = 1
        draft.layer_types = ["indexed_attention"]
        draft.ple_layer_ids = []
        draft.rope_parameters["rope_theta"] = config.mtp["rope_theta"]
        draft._experts_implementation = "eager"  # pylint: disable=protected-access
        super().__init__(draft)
        width = config.hidden_size
        self.pre_fc_norm_hidden = OffsetRMSNorm(hidden_size=config.hc_count * width, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = OffsetRMSNorm(hidden_size=width, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(width, width, bias=False)
        self.fc_hidden = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer(draft, 0, context=context)])
        self.hyper_connection_mixer = build_residual(draft, use_combine=False)
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(draft)
        self.post_init()

    def forward(
        self,
        hidden_states: torch.Tensor,
        next_embeddings: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply MTP fusion, QSA and MoE to teacher-forced input embeddings.

        Args:
            hidden_states: Input activations with features on the last dimension.
            next_embeddings: Teacher-forced embeddings of the next token.
            position_ids: Global text or multimodal rotary position indices.
            attention_mask: Padding or causal visibility mask.
        """
        if self.cp is not None:
            next_embeddings = local_slice(next_embeddings, self.cp)
        if self.sp is not None:
            next_embeddings = local_slice(next_embeddings, self.sp)
        streams = self.pre_fc_norm_hidden(hidden_states).unflatten(-1, (-1, self.config.hidden_size))
        next_embeddings = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        hidden_states = (self.fc_hidden(streams) + next_embeddings.unsqueeze(-2)).flatten(-2)
        rope = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.layers[0](hidden_states, position_embeddings=rope, attention_mask=attention_mask)
        output = self.hyper_connection_mixer(hidden_states)
        return head_input(output, self.cp, self.sp)
