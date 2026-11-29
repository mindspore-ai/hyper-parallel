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
"""Physical-tensor communication contract for structured FSDP parameters."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class FSDPGatherContext:
    """Describe logical parameter geometry independently of its storage format.

    Args:
        shape: Full parameter shape in the source TP/EP domain.
        padded_shard_shape: Equal-sized logical communication shard.
        shard_dim: Logical dimension partitioned by FSDP.
        param_fqn: Parameter name used in configuration errors.
    """

    shape: tuple[int, ...]
    padded_shard_shape: tuple[int, ...]
    shard_dim: int
    param_fqn: str


def is_fsdp_tensor_extension(tensor: Tensor) -> bool:
    """Return whether a local tensor explicitly implements structured gathering.

    Args:
        tensor: Local tensor, after removing the outer DTensor layout.
    """
    return getattr(tensor, "_hp_fsdp_extension", False) is True
