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
"""Configuration for hyper-offload."""

from __future__ import annotations

from dataclasses import dataclass

from hyper_parallel.auto_parallel.hyper_offload.planning.base import ResidencyPlanner


@dataclass
class OffloadConfig:
    """Configuration for the offload system.

    Args:
        max_resident_activation_mb: Target maximum resident activation memory on device, in MiB.
            HyperOffload evicts available activations and warns if a protected working set
            prevents the target from being met; it does not impose a hard cap.
        max_offload_activation_mb:  Maximum pinned host memory for offload buffers, in MiB.
            Defaults to 65536 (64 GiB).
        planner: Optional residency planner implementation. Defaults to peak planning
            with communication masking.

    """

    max_resident_activation_mb: int = 1024
    max_offload_activation_mb: int = 65536
    planner: ResidencyPlanner | None = None


# Python 3.10+ dataclass options are absent from the gate checker's older stdlib model.
@dataclass(kw_only=True)  # pylint: disable=unexpected-keyword-arg
class HyperOffloadConfig(OffloadConfig):
    """Add an opt-in Trainer switch while reusing the offload budgets."""

    enable: bool = False

    def __post_init__(self) -> None:
        """Validate budgets before training allocates model memory."""
        if not isinstance(self.enable, bool):
            raise TypeError("hyper_offload.enable must be a bool")
        for name in ("max_resident_activation_mb", "max_offload_activation_mb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"hyper_offload.{name} must be a positive integer")
