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
"""Model-independent execution options for a single optimizer window."""

from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass(frozen=True)
class LegoConfig:
    """Group sizes count decoder microbatches, not samples or feature rows."""

    schedule: Literal["monolithic", "grouped_encoder", "interleaved_1f1b"] = "monolithic"
    group_size: dict[str, int] = field(default_factory=dict)
    allow_partial_groups: bool = False
    feature_policy: Literal["keep", "cpu_offload", "recompute"] = "keep"
    trace_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.schedule not in ("monolithic", "grouped_encoder", "interleaved_1f1b"):
            raise ValueError(f"Unknown LEGO schedule: {self.schedule}")
        if self.feature_policy not in ("keep", "cpu_offload", "recompute"):
            raise ValueError(f"Unknown LEGO feature policy: {self.feature_policy}")
        if any(not isinstance(size, int) or isinstance(size, bool) or size < 1
               for size in self.group_size.values()):
            raise ValueError("LEGO group sizes must be positive integers")
        if self.schedule == "monolithic" and (self.group_size or self.feature_policy != "keep"):
            raise ValueError("Grouping and feature policies require a staged LEGO schedule")
