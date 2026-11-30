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
"""NF GMM dispatch using the existing graph-free device-counted transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing.routed_expert_route import (
    compile_routed_rank_route,
)
from hyper_parallel.distributed.expert_parallel.moonep import routed_experts_provider
from hyper_parallel.distributed.expert_parallel.moonep.routing.device_planning_tables import expand_segments


@dataclass(frozen=True)
class DeviceDispatchPlan:
    """Retain one invocation's native route and device-only row permutations."""

    route: routed_experts_provider.RouteDescriptor
    source_rows: torch.Tensor
    target_rows: torch.Tensor
    target_identity: bool = False


def compile_device_forward(
    counts: torch.Tensor, allocation: torch.Tensor, rank: int, entry_order: torch.Tensor, top_k: int
) -> DeviceDispatchPlan:
    """Map the shared CPU placement into native FD and NF home-first coordinates.

    Args:
        counts: Admitted CPU INT64 source/expert histogram.
        allocation: Feasible CPU placement preserving those counts.
        rank: Local rank within the EP group.
        entry_order: Device permutation in stable global-expert order.
        top_k: Original router fanout.

    Returns:
        Native range descriptors and device row maps. Only a small expert
        interval packet crosses H2D; no O(M) routing array is read by the host.
    """
    route = compile_routed_rank_route(counts, allocation, rank)
    home_count = counts.shape[1] // counts.shape[0]
    expert_ids = torch.arange(counts.shape[1], device=allocation.device)
    remote = expert_ids[(expert_ids // home_count != rank) & (allocation[:, rank] > 0)]
    active = torch.cat((expert_ids[rank * home_count : (rank + 1) * home_count], remote))
    rows = allocation[:, rank]
    starts = (rows.cumsum(0) - rows).index_select(0, active)
    lengths = rows.index_select(0, active)
    nonempty = active[lengths > 0]
    target_identity = bool(torch.equal(nonempty, torch.nonzero(rows > 0, as_tuple=False).flatten()))
    if target_identity:
        target_rows = torch.arange(route.received_rows, device=entry_order.device)
    else:
        metadata = torch.stack((starts, lengths)).int()
        if entry_order.device.type != 'cpu':
            metadata = metadata.pin_memory().to(entry_order.device, non_blocking=True)
        target_rows = expand_segments(metadata[0], metadata[1], route.received_rows)
    source_rows = (entry_order.int() // top_k).long()
    return DeviceDispatchPlan(route, source_rows, target_rows, target_identity)


def prepare_device_forward(
    hidden: torch.Tensor,
    plan: DeviceDispatchPlan,
    workspace: routed_experts_provider.RingWorkspace,
    *,
    counted: bool,
    ratio: float,
) -> routed_experts_provider.PreparedExchange:
    """Converge local FD preparation failures before publishing native payloads."""
    error = None
    result = None
    try:
        metadata = (
            torch.empty((plan.route.received_rows, 8), device=hidden.device, dtype=torch.int64)
            if (counted and routed_experts_provider.requires_forward_groups(0.0))
            else None
        )
        result = routed_experts_provider.prepare_exchange(
            hidden.reshape(-1, hidden.shape[-1]).contiguous(),
            plan.route,
            workspace,
            mapping=plan.source_rows,
            dedup=counted,
            group_metadata=metadata,
            publish=False,
            forward_compact_max_unique_ratio=ratio,
            reduce_dense_ratio=0.0,
        )
    except Exception as exc:
        error = exc
    workspace.check_preflight(error)
    return result


class DeviceDispatcher:
    """Own a model-wide FD window, preserving the caller's replica W/G stream."""

    def __init__(self) -> None:
        """Defer collective resources until the first NPU invocation."""
        self.workspace: routed_experts_provider.RingWorkspace | None = None
        self.closed = False
        self.failed = False

    def initialize(self, group: Any, ranks: int, hidden: torch.Tensor, stream: Any) -> None:
        """Validate local operands before constructing the shared window."""
        if self.failed:
            raise RuntimeError('failed native FD initialization requires whole-job termination')
        if self.closed:
            raise RuntimeError('closed device dispatcher')
        if self.workspace is not None:
            if self.workspace.spec.hidden != hidden.shape[-1] or self.workspace.device != hidden.device:
                raise ValueError('all NF device dispatchers must share hidden width and device')
            return
        try:
            if hidden.device.type != 'npu' or hidden.dtype != torch.bfloat16:
                raise ValueError('selection_v1 NF dispatch requires NPU BF16 activations')
            routed_experts_provider.capabilities(("selection_v1", "nf_fd_compact"))
            self.workspace = routed_experts_provider.RingWorkspace(
                routed_experts_provider.RingSpec(ranks, hidden.shape[-1]), group, stream=stream
            )
        except BaseException:
            self.failed = True
            raise

    def forward(self, hidden: torch.Tensor, plan: DeviceDispatchPlan, *, counted: bool, ratio: float) -> torch.Tensor:
        """Dispatch raw token rows, then restore the existing NF GMM expert order."""
        prepared = prepare_device_forward(hidden, plan, self.workspace, counted=counted, ratio=ratio)
        value = routed_experts_provider.submit_prepared(prepared, self.workspace).wait()
        # The admitted CPU topology proves identity, including zero-row homes.
        # Keep the received storage when NF and native expert order coincide.
        return value if plan.target_identity else value.index_select(0, plan.target_rows)

    def forget(self, plan: DeviceDispatchPlan) -> None:
        """Retire completed invocation metadata while preserving window sequences."""
        for phase in (False, True, 'readiness'):
            self.workspace.metadata.pop((plan.route, phase), None)
        self.workspace.metadata.pop((plan.route, 'host_transport', self.workspace.spec.block_rows), None)

    def close(self) -> None:
        """Collectively release the window after all model work has drained."""
        if self.failed:
            raise RuntimeError('failed native FD initialization requires whole-job termination')
        if self.closed:
            return
        if self.workspace is not None:
            self.workspace.close()
            self.workspace = None
        self.closed = True
