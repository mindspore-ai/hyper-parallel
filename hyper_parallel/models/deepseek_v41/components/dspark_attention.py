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
"""Sliding-window attention over backbone KV entries for DSpark draft positions."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension halves for rotary embedding."""
    half = tensor.shape[-1] // 2
    return torch.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)


def _apply_rope(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding on the trailing rope dimensions."""
    return tensor * cos + _rotate_half(tensor) * sin


class DSparkDraftAttention(nn.Module):
    """Sliding-window MQA over backbone-projected KV for draft positions.

    Queries come from the draft stream ``[batch, seq, block, dim]``; keys and
    values come from one shared low-rank projection of the stage input stream
    ``main_x`` (multi-query, matching the single ``wkv`` projection of the
    ``mtp.K.attn`` checkpoint layout), windowed causally over the last
    ``window`` backbone positions.  A learned per-head scalar sink joins the
    softmax normalization, matching V4.1 scalar-sink attention.
    """

    def __init__(self, config: Any) -> None:
        """Create the checkpoint-shaped projection set."""
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.rope_dim = int(round(self.head_dim * float(config.partial_rotary_factor)))
        self.window = int(config.v41_dspark_window)
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_groups = int(config.o_groups)
        self.o_lora_rank = int(config.o_lora_rank)
        if self.num_heads % self.o_groups:
            raise ValueError("num_attention_heads must divide into o_groups")
        self.scaling = self.head_dim ** -0.5
        self.wq_a = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_norm = nn.RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = nn.Linear(self.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wkv = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        heads_per_group = self.num_heads // self.o_groups
        self.wo_a = nn.Linear(heads_per_group * self.head_dim, self.o_lora_rank * self.o_groups, bias=False)
        self.wo_b = nn.Linear(self.o_lora_rank * self.o_groups, self.hidden_size, bias=False)
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads))

    def forward(
            self,
            draft_states: torch.Tensor,
            main_states: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
    ) -> torch.Tensor:
        """Attend draft queries over the windowed backbone KV stream.

        Args:
            draft_states: ``[batch, seq, block, hidden]`` collapsed draft input.
            main_states: ``[batch, seq, hidden]`` stage KV source stream.
            rope_cos: ``[batch, seq, rope_dim]`` cosine table for positions.
            rope_sin: ``[batch, seq, rope_dim]`` sine table for positions.

        Returns:
            ``[batch, seq, block, hidden]`` attention output.
        """
        batch, seq, block, _ = draft_states.shape
        query = self.wq_b(self.q_norm(self.wq_a(draft_states)))
        query = query.view(batch, seq, block, self.num_heads, self.head_dim)
        key_value = self.kv_norm(self.wkv(main_states))
        rope = self.rope_dim
        query_rot = _apply_rope(query[..., -rope:], rope_cos[:, :, None, None], rope_sin[:, :, None, None])
        query = torch.cat([query[..., :-rope], query_rot], dim=-1)
        key = torch.cat(
            [key_value[..., :-rope], _apply_rope(key_value[..., -rope:], rope_cos, rope_sin)],
            dim=-1,
        )
        # Windowed causal gather: position t sees backbone entries
        # [t-window+1, t].  Advanced indexing keeps the backward on the
        # mature gather/scatter kernels (``Tensor.unfold`` backward is
        # unreliable on the current CANN toolkit); clamped out-of-range
        # rows are masked below.
        window = self.window
        positions = torch.arange(seq, device=draft_states.device)
        offsets_back = torch.arange(window - 1, -1, -1, device=draft_states.device)
        window_index = positions.unsqueeze(1) - offsets_back.unsqueeze(0)
        valid = window_index >= 0
        window_index = window_index.clamp(min=0)
        gathered_key = key[:, window_index]
        gathered_value = key_value[:, window_index]
        scores = torch.einsum("bsjhd,bswd->bshjw", query, gathered_key.to(query.dtype)) * self.scaling
        scores = scores.masked_fill(~valid[None, :, None, None, :], torch.finfo(scores.dtype).min)
        sink = self.attn_sink.view(1, 1, self.num_heads, 1, 1).to(scores.dtype)
        joined = torch.cat([scores, sink.expand(batch, seq, -1, block, 1)], dim=-1)
        weights = joined.float().softmax(dim=-1).to(query.dtype)[..., :-1]
        context = torch.einsum("bshjw,bswd->bsjhd", weights, gathered_value.to(query.dtype))
        grouped = context.reshape(batch, seq, block, self.o_groups, -1)
        wo_a = self.wo_a.weight.view(self.o_groups, self.o_lora_rank, -1)
        reduced = torch.einsum("bsjgd,grd->bsjgr", grouped, wo_a.to(context.dtype))
        return self.wo_b(reduced.flatten(3))
