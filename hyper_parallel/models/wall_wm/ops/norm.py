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
"""WALL-WM normalization with its original FP32 affine calculation."""

import torch

from hyper_parallel.components.ops import rms_norm_fp32_affine


def rmsnorm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Normalize states and apply the model-owned affine weight in FP32.

    Args:
        hidden_states: Floating states with the normalized dimension last.
        weight: Affine scale for the last dimension.
        eps: Stability term added to the mean square.
        zero_centered: Add one to the stored scale before normalization.

    Returns:
        Normalized states with the input shape and dtype. Backend selection
        follows the process-wide ``ops.rms_norm`` configuration.
    """
    effective_weight = weight + 1.0 if zero_centered else weight
    return rms_norm_fp32_affine(hidden_states, effective_weight, eps)
