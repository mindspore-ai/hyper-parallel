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
"""Native storage admission, scratch retirement and collective resource ownership."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.expert_parameter_resources import (
    TransferDomain,
    WeightLease,
)
from hyper_parallel.distributed.expert_parallel.moonep import routed_experts_provider
from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.parameter_ownership import (
    validate_parameter_ownership,
)
from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.replica_weight_pool import check_dense
from hyper_parallel.distributed.expert_parallel.moonep.ep_communication_stream import communication_stream
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey


class MegakernelExecutionResources:
    """Coordinate existing native arenas, domains and SHMEM without a second runtime."""

    def __init__(self, executors: list, statistics: Any) -> None:
        """Reserve no device resources until the original legal home admission."""
        self.bindings, self.statistics = executors, statistics
        self.workspace = self.weight_domain = self.gradient_domain = None
        self.arena = None
        self.activation_stream = None
        self.fused_execution = False
        self.forward_vector_workers = 0
        self.home_geometry = None
        self.home_device = None
        self.weight_slots = 2
        for executor in executors:
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                self.weight_slots = max(
                    self.weight_slots,
                    1
                    + max(
                        len(getattr(scheduler, "forward_prefetch_cells", ())),
                        len(getattr(scheduler, "backward_prefetch_cells", ())),
                    ),
                )

    @staticmethod
    def _validate_root_topology(root: Any, group_size: int, configuration: tuple) -> None:
        """Reject invalid root extents before inspecting individual expert groups."""
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in configuration)
            or root.ranks != group_size
            or not 1 <= root.ranks < 2**30
            or root.experts < 1
            or root.experts != root.ranks * root.home_count
            or not 0 < root.top_k <= root.experts
            or root.replica_capacity < 0
        ):
            raise ValueError("sparse experts require a valid EP root and expert partition")

    @staticmethod
    def _validate_peer_topology(
        peer: Any, configuration: tuple, expected_members: tuple[int, ...], group_size: int, local_rank: int
    ) -> None:
        """Check group metadata without changing collective membership or lookup order."""
        local = peer.ranks, peer.experts, peer.home_count, peer.top_k, peer.replica_capacity
        group = dist.group.WORLD if peer.group is None else peer.group
        members = tuple(dist.get_process_group_ranks(group))
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in local)
            or local != configuration
            or members != expected_members
            or dist.get_world_size(peer.group) != group_size
            or isinstance(peer.rank, bool)
            or not isinstance(peer.rank, int)
            or peer.rank != local_rank
            or dist.get_rank(peer.group) != peer.rank
        ):
            raise ValueError("all sparse experts must share EP membership, local rank, and expert partition")

    def _validate_topology(self, executor: Any) -> tuple[int, ...]:
        """Validate stable host metadata for every owner without restoring any weights."""
        root = self.bindings[0]
        group_size, local_rank = dist.get_world_size(root.group), dist.get_rank(root.group)
        group = dist.group.WORLD if root.group is None else root.group
        expected_members = tuple(dist.get_process_group_ranks(group))
        configuration = root.ranks, root.experts, root.home_count, root.top_k, root.replica_capacity
        if executor is not root:
            raise ValueError("sparse initialization requires the first registered expert")
        self._validate_root_topology(root, group_size, configuration)
        for peer in self.bindings:
            self._validate_peer_topology(peer, configuration, expected_members, group_size, local_rank)
            if peer.token_dedup != root.token_dedup:
                raise ValueError("all sparse experts must use the same device-counted transport mode")
            if getattr(peer, 'dedup_protocol', 'selection_v1') != getattr(root, 'dedup_protocol', 'selection_v1'):
                raise ValueError("all sparse experts must use the same token packet protocol")
            if (peer.forward_ratio, peer.backward_ratio, peer.swiglu_limit) != (
                root.forward_ratio,
                root.backward_ratio,
                root.swiglu_limit,
            ):
                raise ValueError("all sparse experts must share compact ratios and activation semantics")
        return expected_members

    def validate_home(self, home: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Check restored full views against startup geometry before count admission."""
        gate_up, down = home
        geometry = tuple(gate_up.shape), tuple(down.shape), gate_up.stride(), down.stride()
        if (
            self.home_geometry is None
            or geometry != self.home_geometry
            or gate_up.dtype != torch.bfloat16
            or down.dtype != torch.bfloat16
            or gate_up.device != self.home_device
            or down.device != self.home_device
        ):
            raise ValueError("sparse home shape, stride, dtype, or device differs from initial admission")
        for value in home:
            check_dense(value, tuple(value.shape), torch.bfloat16, self.home_device, transposed=value.stride(-2) == 1)

    def _validate_initial_home(self, executor: Any, home: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        """Validate local provider, home geometry, and ownership before initialization."""
        gate_up, down = home
        if (
            gate_up.dtype != torch.bfloat16
            or down.dtype != gate_up.dtype
            or gate_up.device.type != "npu"
            or down.device != gate_up.device
        ):
            raise ValueError("sparse executor requires same-device NPU BF16 home weights after FSDP unshard")
        gate_up_shape, down_shape = tuple(gate_up.shape), tuple(down.shape)
        if (
            len(gate_up_shape) != 3
            or len(down_shape) != 3
            or any(size < 1 for size in (*gate_up_shape, *down_shape))
            or gate_up_shape[0] != executor.home_count
            or down_shape[0] != executor.home_count
            or gate_up_shape[1] != down_shape[2]
            or gate_up_shape[2] != 2 * down_shape[1]
        ):
            raise ValueError("sparse home weights must have positive [home,H,2I] and [home,I,H] shapes")
        features = [getattr(executor, "dedup_protocol", "selection_v1"), "mapped_fp32_wgrad"]
        for option, feature in (
            ("reuse_saved_values", "saved_values"),
            ("reuse_preactivation", "preactivation"),
            ("token_workspace_rows", "shared_token_workspace"),
            ("w2_before_input_grad", "w2_first"),
            ("reuse_derivative", "derivative_consume"),
        ):
            if getattr(executor, option, False):
                features.append(feature)
        capabilities = routed_experts_provider.capabilities(tuple(features))
        self.fused_execution = "token_megakernel_v1" in capabilities[2]
        validate_parameter_ownership(tuple(peer.owner for peer in self.bindings))
        return gate_up_shape, down_shape, gate_up.stride(), down.stride()

    def _initialize_resources(self, executor: Any, home: tuple[torch.Tensor, torch.Tensor], geometry: tuple) -> None:
        """Build resources once; local construction errors require whole-job termination."""
        gate_up, down = home
        stream = communication_stream(executor.group, gate_up.device)
        self.workspace = routed_experts_provider.RingWorkspace(
            routed_experts_provider.RingSpec(
                executor.ranks, gate_up.shape[1], token_rows=getattr(executor, "token_workspace_rows", 0)
            ),
            executor.group,
            stream=stream,
        )
        self.arena = routed_experts_provider.PhaseArena(gate_up.device)
        self.weight_domain = TransferDomain(
            executor.group,
            executor.rank,
            gate_up.device,
            weight_slots=self.weight_slots,
            stream=stream,
        )
        self.gradient_domain = TransferDomain(
            executor.group,
            executor.rank,
            gate_up.device,
            dtype=torch.float32,
            stream=stream,
        )
        shapes = tuple(gate_up.shape[1:]), tuple(down.shape[1:])
        transposed = gate_up.stride(-2) == 1, down.stride(-2) == 1
        error = None
        try:
            vector_cores = routed_experts_provider.vector_core_count()
            if any(getattr(peer, "reuse_saved_values", False) for peer in self.bindings) and not hasattr(
                torch.ops.hyper_parallel, "routed_experts_combine_backward_consume"
            ):
                raise RuntimeError("saved-value reuse requires rebuilding the routed-experts Torch adapter")
            if any(getattr(peer, "reuse_preactivation", False) for peer in self.bindings) and not hasattr(
                torch.ops.hyper_parallel, "routed_experts_swiglu_backward_consume"
            ):
                raise RuntimeError("preactivation reuse requires rebuilding the routed-experts Torch adapter")
            if any(getattr(peer, "w2_before_input_grad", False) for peer in self.bindings):
                required = (
                    "routed_experts_mapped_gradient",
                    "routed_experts_backward_tail_w2_first",
                    "routed_experts_backward_accumulate_w2_first",
                )
                if any(not hasattr(torch.ops.hyper_parallel, name) for name in required):
                    raise RuntimeError("W2-first backward requires its matching native kernels and Torch adapter")
            transport_workers = routed_experts_provider.transport_worker_count(executor.ranks, vector_cores)
            self.forward_vector_workers = routed_experts_provider.forward_vector_budget(transport_workers, vector_cores)
            self.statistics.update(
                logical_peers=executor.ranks, transport_workers=transport_workers, vector_cores=vector_cores
            )
            if transposed[0] != transposed[1]:
                self.forward_vector_workers = 0
            if self.forward_vector_workers:
                self.activation_stream = torch.npu.Stream(device=gate_up.device)
            self.weight_domain.admit(executor.home_count, executor.replica_capacity, shapes, transposed)
            self.gradient_domain.admit(executor.home_count, executor.replica_capacity, shapes, transposed)
        except Exception as exc:
            error = exc
        self.workspace.check_preflight(error)
        self.home_geometry = geometry
        self.home_device = gate_up.device
        for peer in self.bindings:
            peer.shapes = shapes
            peer.transposed = gate_up.stride(-2) == 1, down.stride(-2) == 1

    def _retire_backward_scratch(self) -> None:
        """Drop completed phase storage before dense backward or the next step."""
        if self.arena is None:
            return
        regions = (
            "selections",
            "incoming",
            "down_gradient",
            "gate_gradient",
            "activation",
            "backward_activation",
            "project",
            "forward_activation",
            "gradient_staging",
            "backward_project",
        )
        self.arena.release_regions(regions)
        self.statistics["scratch_reserved_bytes"] = self.arena.reserved_bytes

    @torch.no_grad()
    def prepare_expert_weights(
        self, executor: Any, plan: Any, key: ExecutionKey, *, ready_events: tuple = ()
    ) -> WeightLease:
        """Copy remote experts from home parameter views already restored by FSDP."""
        del key  # Identity was checked by Service; the domain owns physical generations.
        lease = self.weight_domain.materialize(
            plan.route.active_experts,
            executor.home_count,
            executor.read_weights,
            plan.weight_transfer,
            executor.shapes,
            executor.transposed,
            ready_events=ready_events,
        )
        return lease

    def acquire_expert_weight_views(
        self, executor: Any, plan: Any, lease: WeightLease
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], Any]:
        """Bind fresh weight views and return the fence guarding their contents.

        Restoration has installed valid storage before this call returns. View
        construction and pointer-table preparation may precede its device writes;
        the caller must wait for the returned event before the first weight read.
        Keeping that wait after token submission lets compute prepare its inputs
        while the shared communication stream finishes replica and token work.
        """
        current = torch.npu.current_stream(self.workspace.device)
        home = executor.read_weights()
        result = []
        for role, tensor in zip(("gate", "down"), home):
            if not tensor.untyped_storage().nbytes():
                raise RuntimeError("FSDP home storage was released before sparse expert consumption")
            result.append(
                [
                    (
                        tensor[expert % executor.home_count]
                        if expert // executor.home_count == executor.rank
                        else lease.remote[expert, role]
                    )
                    for expert in plan.route.active_experts
                ]
            )
            for value in result[-1]:
                value.record_stream(current)
        return result[0], result[1], lease.ready

    def release_expert_weight_lease(self, lease: WeightLease) -> None:
        """Join the last W reader onto the stream that FSDP uses for reshard."""
        self.weight_domain.release_lease(lease)

    def retire_forward_scratch(self) -> None:
        """Drop phase-local projection storage after control admission."""
        self.arena.release_regions(("project", "forward_activation"))
        self.statistics["scratch_reserved_bytes"] = self.arena.reserved_bytes

    def close(self) -> None:
        """Drain physical resources after Service validates/version-retires work."""
        if self.workspace is not None:
            self.weight_domain.drain()
            self.gradient_domain.drain()
            self.workspace.close()
            self.arena.close()
            self.arena = None
            self.activation_stream = None
            self.workspace = None
            self.weight_domain = self.gradient_domain = None

    def discard_failed_initialization(self) -> None:
        """Drop local unsubmitted references without attempting collective teardown."""
        self.weight_domain = self.gradient_domain = None
        self.arena = self.activation_stream = None

    def restore_weight_storage(self, error: Any = None) -> None:
        """Reject local preparation errors and restore the parked physical storage."""
        self.weight_domain.restore_storage(error)

    def retire_weight_storage(self) -> None:
        """Retire drained replica storage at the admitted loss boundary."""
        self.statistics["weight_retired_bytes"] = self.weight_domain.retire_storage()
