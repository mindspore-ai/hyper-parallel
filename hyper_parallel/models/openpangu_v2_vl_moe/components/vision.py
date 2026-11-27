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
"""Vision patch extraction, feature merging, and multimodal projection."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.modules import Linear


class OpenPanguLayerNorm(nn.LayerNorm):
    """Align vision activations with the materialized affine parameter dtype."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize after FSDP has selected the affine parameter precision.

        Args:
            hidden_states: Vision activations, potentially from an FP32 projection.

        Returns:
            Activations normalized in the affine parameter dtype.
        """
        if self.weight is not None:
            hidden_states = hidden_states.to(self.weight.dtype)
        return super().forward(hidden_states)


class OpenPanguVisionPatchEmbed(nn.Module):
    def __init__(
            self,
            patch_size: int = 14,
            temporal_patch_size: int = 2,
            in_channels: int = 3,
            embed_dim: int = 1152,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.input_size = self.patch_size * self.patch_size * in_channels * self.temporal_patch_size
        self.proj = nn.Linear(self.input_size, embed_dim, bias=False)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, local_metadata: dict, strict: bool,
                              missing_keys: list, unexpected_keys: list, error_msgs: list) -> None:
        """Accept both legacy Conv3d and current Linear projection weights."""
        key = prefix + "proj.weight"
        weight = state_dict.get(key)
        expected = (self.embed_dim, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        if weight is not None and tuple(weight.shape) == expected:
            state_dict[key] = weight.flatten(1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        if hidden_states.shape[-1] != self.input_size:
            hidden_states = torch.cat([hidden_states.reshape(-1, self.patch_size * self.patch_size),
                                       hidden_states.reshape(-1, self.patch_size * self.patch_size)], dim=-1).reshape(
                -1, self.input_size)
        hidden_states = hidden_states.reshape(-1, self.input_size).to(self.proj.weight.dtype)
        return self.proj(hidden_states)



class OpenPanguV2VLPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2, use_gatedmerger: bool = False) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.hidden_size = context_dim * (spatial_merge_size ** 2)
        self.gated = use_gatedmerger
        self.ln_q = OpenPanguLayerNorm(context_dim, eps=1e-6)
        self.gate_act = nn.SiLU()
        outdim = dim * 2 if use_gatedmerger else dim
        self.mlp = nn.Sequential(
            Linear(module=nn.Linear(self.hidden_size, self.hidden_size)),
            nn.GELU(),
            Linear(module=nn.Linear(self.hidden_size, outdim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        b, s, h = x.size()
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        if self.gated:
            x, gate = torch.chunk(x, 2, dim=-1)
            x = x * self.gate_act(gate)
        x = x.view(b, s // (self.spatial_merge_size ** 2), -1)
        return x



class ProjectionSingle(nn.Module):
    def __init__(self, i_hidden_size: int, t_hidden_size: int) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        # Aligned with pangu: vision_projection uses F.silu instead of F.gelu for sparse_activation
        self.act = F.silu
        # Match the reference projection by fusing the bias into the linear operation.
        self.fc1 = Linear(module=nn.Linear(i_hidden_size, t_hidden_size, bias=True))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        x = self.act(hidden_states)
        return self.fc1(x)
