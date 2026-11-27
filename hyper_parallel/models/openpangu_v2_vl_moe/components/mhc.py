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
"""Model-owned merge operation for residual streams."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations


import torch
import torch.nn.functional as F
from torch import nn

from ..configuration_openpangu_v2vl import OpenPanguV2VLTextConfig


class OpenPanguV2MhcPostProcessModule(nn.Module):
    """Merge residual streams with a learned, optionally renormalized gate."""

    def __init__(
        self,
        config: OpenPanguV2VLTextConfig,
        layer_number: int = 1,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.config = config
        self.num_stream = config.mhc_num_stream
        self.layer_number = layer_number

        self.phi = nn.Linear(
            config.hidden_size * self.num_stream,
            self.num_stream,
            bias=False,
        )
        self.phi._pangu_init_role = "input"
        if config.perform_initialization:
            config._standalone_init_weights(self.phi)

        self.branch_alpha = nn.Parameter(torch.ones(1) * config.mhc_init_alpha)

        branch_beta = torch.zeros(self.num_stream)
        self.branch_beta = nn.Parameter(branch_beta)

        if config.mhc_use_gamma:
            self.norm_gamma = nn.Parameter(torch.ones(config.hidden_size * self.num_stream) *
                                           config.mhc_init_gamma)

        self.hc_eps = config.hc_eps
        self.norm_eps = self.hc_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        dtype = x.dtype

        x = x.float()

        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        if self.config.mhc_use_gamma:
            weight = F.linear(x * rsqrt * self.norm_gamma, self.phi.weight)  # pylint: disable=not-callable
        else:
            weight = F.linear(x, self.phi.weight) * rsqrt  # pylint: disable=not-callable
        h_pre = F.sigmoid(weight * self.branch_alpha + self.branch_beta.unsqueeze(0).unsqueeze(0)) + self.hc_eps

        if self.config.mhc_hpre_renorm:
            eps_cache = torch.full(
                (),
                1e-30,
                dtype=h_pre.dtype,
                device=h_pre.device
            )
            h_pre = h_pre / h_pre.sum(dim=-1, keepdim=True).maximum(eps_cache)

        y = torch.sum(h_pre.unsqueeze(-1) * x.unflatten(dim=-1, sizes=(self.num_stream, -1)), dim=2).to(dtype)

        return y
