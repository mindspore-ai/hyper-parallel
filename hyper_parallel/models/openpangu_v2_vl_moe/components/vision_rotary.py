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
"""Two- and three-dimensional rotary frequencies for the vision encoder."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from typing import Any, Optional

import torch
from torch import nn

from hyper_parallel.models.materialization import register_rebuildable_buffer


class OpenPanguVideoRotaryEmbedding3D(nn.Module):
    """
    3D (T,H,W) RoPE frequency generator.
    mrope_section controls dimension allocation, e.g., [8,12,12] means t/h/w occupy 8/12/12 dimensions respectively.
    """

    def __init__(self, kv_channels: int, rotary_base: float = 10000.0,
                 mrope_section: Optional[list[int]] = None) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        head_dim = kv_channels
        half = head_dim // 2

        if mrope_section is not None:
            self.t_size, self.h_size, self.w_size = mrope_section
        else:
            unit = half // 16
            self.t_size = 4 * unit
            self.h_size = 6 * unit
            self.w_size = 6 * unit

        for axis, size in (("t", self.t_size), ("h", self.h_size), ("w", self.w_size)):
            frequencies = 1.0 / (rotary_base ** (torch.arange(size, dtype=torch.float32, device="cpu") / size))
            register_rebuildable_buffer(self, f"inv_freq_{axis}", value=frequencies.to(torch.bfloat16))

    def forward(self, t: int, h: int, w: int, device: Any = None) -> torch.Tensor:
        """Execute the single-device forward contract."""
        if device is None:
            device = self.inv_freq_t.device
        inv_t = self.inv_freq_t.to(device=device)
        inv_h = self.inv_freq_h.to(device=device)
        inv_w = self.inv_freq_w.to(device=device)

        ft = torch.outer(torch.arange(t, device=device, dtype=torch.float32), inv_t)
        fh = torch.outer(torch.arange(h, device=device, dtype=torch.float32), inv_h)
        fw = torch.outer(torch.arange(w, device=device, dtype=torch.float32), inv_w)

        t_ids = torch.arange(t, device=device).repeat_interleave(h * w)
        h_ids = torch.arange(h, device=device).repeat_interleave(w).repeat(t)
        w_ids = torch.arange(w, device=device).repeat(h).repeat(t)

        return torch.cat([ft[t_ids], fh[h_ids], fw[w_ids]], dim=-1)

    def forward_from_positions(self, patch_positions: torch.Tensor) -> torch.Tensor:
        """Compute frequency from explicit patch positions. patch_positions: [batch_size, seq_len, 3]"""
        device = patch_positions.device
        inv_t = self.inv_freq_t.to(device=device)
        inv_h = self.inv_freq_h.to(device=device)
        inv_w = self.inv_freq_w.to(device=device)

        t_pos = patch_positions[..., 0].float()
        h_pos = patch_positions[..., 1].float()
        w_pos = patch_positions[..., 2].float()

        ft = torch.einsum("bs,d->bsd", t_pos, inv_t)
        fh = torch.einsum("bs,d->bsd", h_pos, inv_h)
        fw = torch.einsum("bs,d->bsd", w_pos, inv_w)

        return torch.cat([ft, fh, fw], dim=-1)


class OpenPanguVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float, device="cpu") / dim))
        register_rebuildable_buffer(self, "inv_freq", value=inv_freq)

    def forward(self, seqlen: int) -> torch.Tensor:
        """Execute the single-device forward contract."""
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(seq, self.inv_freq)
        return freqs
