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

import math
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


class MegakernelExpertBinding:
    """Provide real token ranges and replica weights to independent native kernels."""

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
        token_dedup: bool = False,
        forward_ratio: float | None = None,
        backward_ratio: float | None = None,
        dedup_protocol: str = 'selection_v1',
        swiglu_limit: float | None = None,
        gradient_accumulation_fusion: bool | None = None,
        reuse_saved_values: bool = True,
        reuse_preactivation: bool = False,
        token_workspace_rows: int = 0,
        w2_before_input_grad: bool = False,
        reuse_derivative: bool = False,
    ) -> None:
        """Bind the existing expert owner without registering replacement parameters.

        reuse_saved_values hands invocation-owned expert output rows to their
        final score-gradient reader, then reuses them for dV and token return.
        It applies to the selection protocol; deduplicated routes retain their
        own storage contract. The specialized Torch adapter entry is required.

        Args:
            token_workspace_rows: Shared symmetric receive/return/source capacity in
                routed rows. Zero keeps private Torch buffers; larger inputs
                fall back to that lossless path without truncation.
            w2_before_input_grad: Complete W2 gradients on C before dZ/dX,
                preserving existing replica-gradient and FSDP communication.
            reuse_derivative: Consume the phase-local received dY as dX after its
                dA/W2 readers. Requires w2_before_input_grad. Without a
                shared token view, reuse completed forward project storage for
                received dY/dX and keep only a separate I-column dA region.
        """
        if ep_size < 1 or num_experts % ep_size or not 0 < top_k <= num_experts:
            raise ValueError("invalid expert partition or top-k")
        self.gradient_accumulation_fusion = gradient_accumulation_fusion
        if not isinstance(reuse_saved_values, bool):
            raise ValueError("reuse_saved_values must be a boolean")
        self.reuse_saved_values = reuse_saved_values
        if not isinstance(reuse_preactivation, bool):
            raise ValueError("reuse_preactivation must be a boolean")
        self.reuse_preactivation = reuse_preactivation
        if (
            isinstance(token_workspace_rows, bool)
            or not isinstance(token_workspace_rows, int)
            or token_workspace_rows < 0
        ):
            raise ValueError("token workspace capacity must be a nonnegative row count")
        if token_workspace_rows and token_dedup:
            raise ValueError("shared token workspace currently requires the selection protocol without dedup")
        self.token_workspace_rows = token_workspace_rows
        if not isinstance(w2_before_input_grad, bool) or not isinstance(reuse_derivative, bool):
            raise ValueError("backward ordering and derivative reuse options must be booleans")
        if reuse_derivative and not w2_before_input_grad:
            raise ValueError("derivative consumption requires all W2 readers before dX")
        self.w2_before_input_grad = w2_before_input_grad
        self.reuse_derivative = reuse_derivative
        self.owner, self.read_weights, self.group = owner, read_weights, ep_group
        self.ranks, self.experts, self.top_k = ep_size, num_experts, top_k
        if not isinstance(token_dedup, bool):
            raise ValueError("token_dedup must be a boolean")
        self.token_dedup = token_dedup
        if dedup_protocol not in ('selection_v1', 'peer_token_v2') or (
            dedup_protocol != 'selection_v1' and not token_dedup
        ):
            raise ValueError('peer_token_v2 requires token_dedup; unknown packet protocols are not supported')
        self.dedup_protocol = dedup_protocol
        self.forward_ratio = float(0.75 if forward_ratio is None else forward_ratio)
        self.backward_ratio = float(1.0 if backward_ratio is None else backward_ratio)
        if not (0.0 <= self.forward_ratio <= 1.0 and 0.0 <= self.backward_ratio <= 1.0):
            raise ValueError("MoonEP compact unique ratios must be between zero and one")
        if swiglu_limit is not None and (
            isinstance(swiglu_limit, bool)
            or not isinstance(swiglu_limit, (int, float))
            or not math.isfinite(swiglu_limit)
            or swiglu_limit <= 0
        ):
            raise ValueError("swiglu_limit must be a finite positive number or None")
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.rank, self.home_count = dist.get_rank(ep_group), num_experts // ep_size
        self.replica_capacity = self.home_count if replica_capacity is None else replica_capacity
        if (
            isinstance(self.replica_capacity, bool)
            or not isinstance(self.replica_capacity, int)
            or self.replica_capacity < 0
        ):
            raise ValueError("replica capacity must be a nonnegative integer")
        self.runtime = None
        self.layer = -1
        self.shapes = None
        self.transposed = None
