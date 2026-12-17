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
"""Checkpoint-compatible projection of independent spatiotemporal patches."""

import torch
import torch.nn.functional as F
from torch import nn


class Qwen4ExpVisionPatchProjection(nn.Conv3d):
    """Evaluate one full-patch convolution per sample as a matrix multiplication.

    The input contains already extracted, non-overlapping patches. Keeping the
    Conv3d parameter shape preserves checkpoints and initialization, while the
    linear operation avoids the accelerator's general convolution backward.
    """

    def __init__(self, in_channels: int, embed_dim: int, kernel_size: tuple[int, int, int]) -> None:
        """Construct the released five-dimensional kernel and projection bias."""
        super().__init__(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Project [N,C,T,H,W] full patches to [N,D,1,1,1].

        Args:
            patches: Independent full spatiotemporal patches.
        """
        if patches.ndim != 5 or tuple(patches.shape[1:]) != (self.in_channels, *self.kernel_size):
            raise ValueError("patch projection expects one complete [C,T,H,W] kernel per sample")
        projected = F.linear(patches.flatten(1), self.weight.flatten(1), self.bias)  # pylint: disable=not-callable
        return projected[:, :, None, None, None]
