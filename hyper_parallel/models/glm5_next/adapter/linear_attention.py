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
"""Packed GLM KDA backed by HyperParallel's sequence-aware operators."""

from __future__ import annotations

from functools import wraps
from typing import Any

import torch
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextLinearAttention

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from hyper_parallel.components.ops import causal_conv1d, kda
from hyper_parallel.models.glm5_next.modeling_glm5_next import DecoderInput, PackedTraining


class Glm5NextPackedKDA(Glm5NextTextLinearAttention):
    """GLM parameters and split short convolutions with HyperParallel packed KDA."""

    supports_packed_training = True

    @wraps(Glm5NextTextLinearAttention.forward)
    def forward(
        self, hidden_states: torch.Tensor, *args: Any, hp_training: PackedTraining | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        """Keep the installed Transformers cache API for calls without packed metadata.

        Args:
            hidden_states: Input representations with shape [batch, sequence, hidden].
            *args: Optional positional arguments accepted by the source attention.
            hp_training: Optional document and query intervals for packed training.
            **kwargs: Keyword arguments accepted by the source attention.
        """
        if hp_training is None:
            return super().forward(hidden_states, *args, **kwargs)
        return self._packed_forward(hidden_states, hp_training.geometry)

    def _packed_forward(self, hidden_states: torch.Tensor, geometry: DecoderInput) -> torch.Tensor:
        """Run the packed convolution and recurrence."""
        forget = self.forget_gate
        decay = forget.f_b_proj(forget.f_a_proj(hidden_states))
        projected = tuple(tensor.unflatten(-1, (self.num_heads, self.head_dim)) for tensor in (
            self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states), decay,
        ))
        beta = self.b_proj(hidden_states).unsqueeze(-1)
        result = self._run_recurrence(projected, beta, geometry.offsets)
        gate = self.g_b_proj(self.g_a_proj(hidden_states)).unflatten(-1, (self.num_heads, self.head_dim))
        return self.o_proj(self.o_norm(result, gate).flatten(2))

    def _run_recurrence(
        self, projected: tuple[torch.Tensor, ...], beta: torch.Tensor, offsets: tuple[int, ...],
    ) -> torch.Tensor:
        return self._apply_recurrence(projected, beta, offsets, 0, self.num_heads)

    def _apply_recurrence(
        self, projected: tuple[torch.Tensor, ...], beta: torch.Tensor, offsets: tuple[int, ...],
        head_start: int, head_stop: int,
    ) -> torch.Tensor:
        info = PackedSequenceInfo(offsets, 0, projected[0].shape[1])
        forget = self.forget_gate
        begin, end = head_start * self.head_dim, head_stop * self.head_dim
        streams = tuple(
            causal_conv1d(tokens.flatten(2).to(weight.dtype), weight[begin:end], None, info)
            .to(tokens.dtype).unflatten(-1, (head_stop - head_start, self.head_dim))
            for tokens, weight in zip(projected[:3], self.conv1d.weight.chunk(3, dim=0))
        )
        return kda(
            *streams, projected[3], beta.squeeze(-1), a_log=forget.A_log[head_start:head_stop],
            dt_bias=forget.dt_bias[begin:end], lower_bound=forget.safe_gate_lower_bound, info=info,
        )
