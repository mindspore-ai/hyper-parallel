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
"""Compile MoonEP placement into real ranges without a virtual expert dimension."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep import routed_experts_provider
from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.replica_transfer_plan import (
    compile_replica_transfers,
)
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.routing.device_planning_tables import (
    HostControl,
    inverse_permutation,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.routed_expert_route import compile_routed_rank_route
from hyper_parallel.distributed.expert_parallel.moonep.routing.expert_placement import (
    prefer_local_expert_replicas,
    select_expert_allocation,
)

if TYPE_CHECKING:
    from .peer_token_grouping import GroupPlan
    from .replica_transfer_plan import ReplicaTransfer


@dataclass(frozen=True)
class MegakernelExpertExecutionPlan:
    """Immutable native placement and maps reused by replay and backward.

    order maps expert-major source rows to original flattened TopK choices;
    inverse_order reverses that mapping. Transfers describe matrices and element
    counts, rather than storing weight or gradient tensors.
    """

    route: routed_experts_provider.RouteDescriptor
    order: torch.Tensor
    inverse_order: torch.Tensor
    compute: routed_experts_provider.NativeExpertCompute
    weight_transfer: ReplicaTransfer | None
    gradient_transfer: ReplicaTransfer | None
    gradient_staging_elements: tuple[int, int]
    grouped: GroupPlan | None = None


def prepare_megakernel_execution_plan(
    executor: Any, service: Any, ids: torch.Tensor, *, key: ExecutionKey | None = None, error: Exception | None = None
) -> MegakernelExpertExecutionPlan:
    """Admit original call identity with counts, then compile only actual ranges."""
    key = service.trace[-1] if key is None else key
    selections, flat = ids.numel(), None
    local = None
    if error is None:
        try:
            if executor.shapes is None:
                raise ValueError("sparse expert weight shapes have not been admitted")
            if ids.dtype != torch.int64:
                raise ValueError("sparse expert IDs must be int64 before counting")
            if selections > 2**20 or not 1 <= executor.experts <= 2**20:
                raise ValueError("sparse route counts exceed the exact admitted histogram extent")
            flat = ids.reshape(-1)
            # Fixed bins avoid bincount's device-to-host maximum/shape query.
            # Both IDs and integer bin counts are exact in FP32 at this bound.
            local = torch.histc(flat.float(), bins=executor.experts, min=-0.5, max=executor.experts - 0.5).long()
        except Exception as exc:
            error = exc
    if error is not None:
        local = torch.zeros(executor.experts, dtype=torch.int64, device=ids.device)
    header = service.policy.forward_header(service, executor, key, error is not None)
    payload = torch.cat(
        (local, routed_experts_provider.upload_metadata(torch.tensor(header, dtype=torch.int64), ids.device))
    )
    # histc omits invalid IDs. Carry that device-side failure in the same
    # admission header so all peers reject before any token payload starts.
    payload[-1].bitwise_or_((local.sum() != selections).long())
    gathered = payload.new_empty(executor.ranks * payload.numel())
    order = inverse_order = None
    if ids.device.type == 'npu' and executor.token_dedup:
        work = dist.all_gather_into_tensor(gathered, payload, group=executor.group, async_op=True)
        work.wait()
        pending = HostControl(gathered.reshape(executor.ranks, payload.numel()))
        if flat is not None:
            # The copy fence precedes sorting, so its host wait does not
            # drain the independent sort while CPU placement consumes counts.
            order = torch.argsort(flat.float(), stable=True)
            inverse_order = inverse_permutation(order)
        host = pending.wait()
    else:
        dist.all_gather_into_tensor(gathered, payload, group=executor.group)
        host = gathered.reshape(executor.ranks, payload.numel()).cpu()
    service.policy.admit_forward_headers(service, host[:, executor.experts :])
    try:
        source = host[:, : executor.experts]
        allocation, status = select_expert_allocation(source, executor.replica_capacity, implementation="host")
        fallback = bool(status[-1])
        local_first = (executor.token_dedup and executor.dedup_protocol == "selection_v1"
                       and executor.backward_ratio == 0.0)
        if local_first:
            allocation = prefer_local_expert_replicas(source, allocation)
        route = compile_routed_rank_route(
            source, allocation, executor.rank, local_first=local_first,
        )
        # Expert IDs fit exactly in FP32; INT64 argsort falls back to AiCPU.
        if order is None:
            order = torch.argsort(flat.float(), stable=True)
            inverse_order = inverse_permutation(order)
        compute = routed_experts_provider.NativeExpertCompute(
            route.boundaries,
            ids.device,
            vector_stream=service.resources.activation_stream,
            vector_workers=service.resources.forward_vector_workers,
            swiglu_limit=executor.swiglu_limit,
        )
        # The existing count-header admission already rejects missing geometry on every rank.
        gate_up, down = tuple(executor.shapes)
        role_sizes = (("gate", gate_up[0] * gate_up[1]), ("down", down[0] * down[1]))
        service.statistics["max_selection_rows"] = max(service.statistics["max_selection_rows"], selections)
        service.statistics["max_received_rows"] = max(service.statistics["max_received_rows"], route.received_rows)
        service.statistics["remote_experts_max"] = max(
            service.statistics["remote_experts_max"],
            sum(expert // executor.home_count != executor.rank for expert in route.active_experts),
        )
        service.statistics["plans"] += 1
        service.statistics["planner_fallbacks"] += int(fallback)
        source_rows = int(source.sum(axis=1).max())
        if source_rows % executor.top_k:
            raise ValueError("source selection rows must be a multiple of top-k")
        weight_transfer, gradient_transfer = compile_replica_transfers(allocation, role_sizes)
        local = gradient_transfer.local(executor.rank) if gradient_transfer is not None else None
        staging_elements = (sum(local.send_sizes), sum(local.receive_sizes)) if local is not None else (0, 0)
        return MegakernelExpertExecutionPlan(
            route, order, inverse_order, compute, weight_transfer, gradient_transfer, staging_elements
        )

    except BaseException as exc:
        service.policy.poisoned = True
        raise RuntimeError(
            "sparse plan preparation failed after count admission; whole-job termination is required "
            "because peer preparation failures are not collectively converged"
        ) from exc


def validate_megakernel_expert_inputs(
    executor: Any,
    service: Any,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    home: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Check current home views and source tensors inside count admission."""
    service.resources.validate_home(home)
    if (
        hidden.ndim < 2
        or hidden.shape[-1] != home[0].shape[1]
        or hidden.dtype != torch.bfloat16
        or hidden.device != home[0].device
        or ids.ndim != 2
        or ids.shape != scores.shape
        or ids.shape[1] != executor.top_k
        or ids.shape[0] != hidden.numel() // hidden.shape[-1]
        or ids.device != hidden.device
        or scores.device != hidden.device
        or ids.dtype != torch.int64
        or scores.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError("sparse token, expert ID and BF16/FP32 score arguments violate the admitted contract")
