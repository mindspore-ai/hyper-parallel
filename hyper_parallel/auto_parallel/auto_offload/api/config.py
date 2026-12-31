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
"""Configuration for auto-offload."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hyper_parallel.auto_parallel.auto_offload.planning.base import ResidencyPlanner


@dataclass
class OffloadConfig:
    """Configuration for the offload system.

    Args:
        max_resident_activation_mb: Target maximum resident activation memory on device, in MiB.
            AutoOffload evicts available activations and warns if a protected working set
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
class AutoOffloadConfig(OffloadConfig):
    """Add an opt-in Trainer switch while reusing the offload budgets."""

    enable: bool = False

    def __post_init__(self) -> None:
        """Validate budgets before training allocates model memory."""
        if not isinstance(self.enable, bool):
            raise TypeError("auto_offload.enable must be a bool")
        for name in ("max_resident_activation_mb", "max_offload_activation_mb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"auto_offload.{name} must be a positive integer")

    def validate_joint(self, config: Any, checkpoint: Any, pp_size: int = 1, cp_size: int = 1) -> None:
        """Check native replay restrictions for Trainer and direct PassConfig users."""
        self.__post_init__()
        if not self.enable:
            return
        if self.planner is not None:
            raise ValueError("Joint auto_offload manages its own schedule. Set auto_offload.planner=None")
        if pp_size != 1 or cp_size != 1 or getattr(config, "pp_enabled", False):
            raise ValueError("Joint auto_offload requires pp_size=1 and cp_size=1")
        for name in ("fsdp_allgather_prefetch", "fsdp_overlap_grad_reduce", "dvm"):
            if getattr(config, name, False):
                raise ValueError(f"Joint auto_offload requires native FX without overlap. Set {name}=false")
        for name in ("aclgraph_mode", "inductor_mode"):
            if getattr(config, name, "off") != "off":
                raise ValueError(f"Joint auto_offload requires native FX. Set {name}=off")
        if getattr(config, "backend", None) is not None:
            raise ValueError("Joint auto_offload requires native FX. Unset compile.backend")
        for section, field, path in (("full", "ac_swap_regions", "full.exclude_region.swap"),
                                     ("selective", "ac_selective_swap_regions", "selective.swap")):
            regions = getattr(getattr(checkpoint, section, None), "swap_regions", ())
            if regions or getattr(config, field, None):
                raise ValueError(f"Disable auto_offload or remove activation_checkpoint.{path} ({field})")
