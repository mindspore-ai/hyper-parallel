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
"""Parameter copies for model-owned initialization after FSDP materialization."""

import torch

from hyper_parallel import DTensor, distribute_tensor


def full_parameter(value: torch.Tensor) -> torch.Tensor:
    """Gather one source parameter for native cross-tower interpolation."""
    return value.full_tensor() if isinstance(value, DTensor) else value


@torch.no_grad()
def copy_parameter_(target: torch.Tensor, value: torch.Tensor) -> None:
    """Copy a global value into existing storage without replacing shard metadata."""
    value = value.to(device=target.device, dtype=target.dtype)
    if isinstance(target, DTensor):
        sharded = distribute_tensor(value, target.device_mesh, target.placements)
        target.to_local().copy_(sharded.to_local())
    else:
        target.copy_(value)
