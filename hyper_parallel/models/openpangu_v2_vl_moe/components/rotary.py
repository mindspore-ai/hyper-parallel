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
"""Multimodal rotary frequency generation for the text model."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from typing import List, Optional

import torch
from torch import Tensor
from torch import nn

from hyper_parallel.models.materialization import register_rebuildable_buffer


def get_mrope_interleaved_id_list(a: int, b: int, c: int, force_last: bool = False) -> List[int]:
    """Return mrope interleaved id list."""
    if force_last:
        a -= 1
    counts = {0: a, 1: b, 2: c}
    placed = dict.fromkeys(counts, 0)   # Number of times each symbol has been placed
    rem = counts.copy()               # Remaining placement count
    seq: List[int] = []
    last = None

    total = a + b + c
    for _ in range(total):
        # Candidates: remaining > 0 and ≠ last
        cands = [k for k, count in rem.items() if count > 0 and k != last]
        if not cands:
            # If only last remains, or no last in first iteration, relax the condition
            cands = [k for k, count in rem.items() if count > 0]

        # Among candidates, select the most "rare" (smallest placed/total ratio), with smaller index as tiebreaker
        try:
            best = min(
                cands,
                key=lambda k: (placed[k] / counts[k], k)
            )
        except KeyError:
            best = 0

        seq.append(best)
        placed[best] += 1
        rem[best] -= 1
        last = best
    if force_last:
        seq.append(0)
    return seq


class MultimodalRotaryEmbedding(nn.Module):
    """
    Multimodal Rotary Position Embedding for vision-language models.

    Supports 2D (height, width) and 3D (time, height, width) position encoding
    with optional high-low frequency interleaving for better distribution.

    Args:
        kv_channels: Projection weights dimension in multi-head attention
        rotary_percent: Percent of rotary dimension to use for rotary position embeddings
        rotary_interleaved: Whether to use interleaved rotary embedding mode
        seq_len_interpolation_factor: Scale of linearly interpolating RoPE for longer sequences
        rotary_base: Base period for rotary position embeddings (default: 10000)
        mrope_section: List specifying dimension split for each modality axis
                       [h, w] for 2D images, [t, h, w] for 3D videos
        mrope_ids_interleaved: Whether to use high-low frequency interleaving
        qk_rope_head_dim: Optional explicit head dimension for Q/K
    """

    def __init__(
        self,
        kv_channels: int,
        rotary_percent: float = 1.0,
        rotary_interleaved: bool = False,
        seq_len_interpolation_factor: float = None,
        rotary_base: int = 10000,
        mrope_section: list = None,
        mrope_ids_interleaved: bool = False,
        qk_rope_head_dim: Optional[int] = None,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()

        self.rotary_base = rotary_base
        if qk_rope_head_dim is not None:
            dim = qk_rope_head_dim
        else:
            dim = kv_channels

        if rotary_percent < 1.0:
            dim = int(dim * rotary_percent)
        self.rotary_interleaved = rotary_interleaved
        self.mrope_ids_interleaved = mrope_ids_interleaved

        self.seq_len_interpolation_factor = seq_len_interpolation_factor

        inv_freq = 1.0 / (self.rotary_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim))
        register_rebuildable_buffer(self, "inv_freq", value=inv_freq, persistent=False)
        self.mrope_section = mrope_section if mrope_section is not None else [dim // 2, 0, 0]
        if len(self.mrope_section) not in (2, 3) or sum(self.mrope_section) != dim // 2:
            raise ValueError("mrope_section must have two or three entries summing to half the rotary dimension")

        # Setup high-low frequency interleaving if enabled
        if self.mrope_ids_interleaved:
            if len(self.mrope_section) == 2:
                h_num, w_num = self.mrope_section[0], self.mrope_section[1]
                mrope_dim = get_mrope_interleaved_id_list(h_num, w_num, 0)
            elif len(self.mrope_section) == 3:
                t_num, h_num, w_num = self.mrope_section[0], self.mrope_section[1], self.mrope_section[2]
                mrope_dim = get_mrope_interleaved_id_list(t_num, h_num, w_num, force_last=True)
            else:
                raise ValueError("Cannot support the length of mrope section is not 2 or 3.")

            if not self.rotary_interleaved:
                mrope_dim = mrope_dim * 2
            else:
                mrope_dim = [item for item in mrope_dim for _ in range(2)]

            # Register buffers (non-persistent to avoid saving in state_dict)
            register_rebuildable_buffer(
                self, "id_D", value=torch.tensor(mrope_dim, dtype=torch.long, device="cpu"), persistent=False,
            )
            register_rebuildable_buffer(
                self, "id_S", value=torch.arange(len(mrope_dim), device="cpu"), persistent=False,
            )

    def forward(self, position_ids: Tensor, offset: int = 0) -> tuple[Tensor, Tensor]:
        """Execute the single-device forward contract."""
        parts = len(self.mrope_section)
        positions = position_ids.to(device=self.inv_freq.device, dtype=self.inv_freq.dtype) + offset
        if self.seq_len_interpolation_factor is not None:
            positions = positions / self.seq_len_interpolation_factor
        freqs = positions.unsqueeze(-1) * self.inv_freq

        # Duplicate frequencies based on interleaved mode
        if not self.rotary_interleaved:
            emb = torch.cat((freqs, freqs), dim=-1)  # [max_seq_len, dim]
        else:
            emb = torch.stack((freqs, freqs), dim=-1).flatten(-2)

        # Index by position_ids to get position-specific embeddings

        if self.mrope_ids_interleaved:
            emb = emb[self.id_D, :, :, self.id_S]
            emb = emb.permute(1, 2, 0)
        else:
            if not self.rotary_interleaved:
                mrope_section = self.mrope_section * 2
            else:
                mrope_section = [item for item in self.mrope_section for _ in range(2)]
            emb = torch.cat(
                [m[i % parts] for i, m in enumerate(emb.split(mrope_section, dim=-1))], dim=-1
            )

        # Removed parallel processing code - this version is for single-device use

        mscale = 1.0
        return emb.cos() * mscale, emb.sin() * mscale
