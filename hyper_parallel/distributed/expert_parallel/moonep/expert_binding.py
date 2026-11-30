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
"""Internal expert geometry and policy bindings; execution belongs to the Context service."""
from __future__ import annotations

from numbers import Integral
from typing import Any, Callable

import torch
import torch.distributed as dist


class CollectiveExpertBinding:
    """接收原始router结果，在实际experts模块边界内执行脚本MoonEP。"""

    def __init__(
        self,
        owner: torch.nn.Module,
        read_weights: Callable,
        *,
        ep_group: Any,
        ep_size: int,
        num_experts: int,
        top_k: int,
        replica_capacity: int | None = None,
        activation: str = "clipped",
        swiglu_limit: float = 0.0,
        prefetch_depth: int = 1,
        token_dedup: bool = False,
        forward_ratio: float | None = None,
        backward_ratio: float | None = None,
        dedup_protocol: str = "peer_token_v2",
        gradient_accumulation_fusion: bool | None = None,
    ) -> None:
        """绑定布局读取器；例如 EP=4 时按规划同步分发并回传 token。"""
        if ep_size < 1 or num_experts < 1 or num_experts % ep_size or not 0 < top_k <= num_experts:
            raise ValueError("非法EP、专家数或top-k")
        self.gradient_accumulation_fusion = gradient_accumulation_fusion
        self.owner, self.read_weights = owner, read_weights
        self.group, self.ranks, self.experts, self.top_k = ep_group, ep_size, num_experts, top_k
        self.rank = dist.get_rank(ep_group) if ep_size > 1 else 0
        self.home_count = num_experts // ep_size
        self.replica_capacity = self.home_count if replica_capacity is None else replica_capacity
        if (
            isinstance(self.replica_capacity, bool)
            or not isinstance(self.replica_capacity, Integral)
            or self.replica_capacity < 0
        ):
            raise ValueError("副本容量必须是非负整数")
        self.activation, self.limit = activation, swiglu_limit
        if isinstance(prefetch_depth, bool) or not isinstance(prefetch_depth, Integral) or prefetch_depth < 0:
            raise ValueError("standalone prefetch_depth must be a nonnegative integer")
        self.prefetch_depth = prefetch_depth
        if not isinstance(token_dedup, bool):
            raise ValueError("token_dedup must be a boolean")
        self.token_dedup = token_dedup
        self.forward_ratio = 0.75 if forward_ratio is None else float(forward_ratio)
        self.backward_ratio = 1.0 if backward_ratio is None else float(backward_ratio)
        if not (0.0 <= self.forward_ratio <= 1.0 and 0.0 <= self.backward_ratio <= 1.0):
            raise ValueError("MoonEP dedup ratios must be between zero and one")
        if dedup_protocol not in ("peer_token_v2", "selection_v1"):
            raise ValueError("NF dedup_protocol must be peer_token_v2 or selection_v1")
        if dedup_protocol == "selection_v1" and self.backward_ratio != 0.0:
            raise ValueError("NF selection_v1 supports FD only; set backward_ratio=0.0")
        self.dedup_protocol = dedup_protocol
        self.runtime = None
        self.layer = -1
        self.weight_group, self.gradient_group = ep_group, ep_group
        self.gradient_owner = None
        self.chunked = None
