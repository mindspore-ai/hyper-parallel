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
"""Context-callable expert execution service shared by a compatible model group."""
from __future__ import annotations

import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from numbers import Integral
from typing import Any, Callable

import torch
import torch.distributed as dist

from .expert_parameters import CollectiveExpertParameterResources, MEGA_LAYOUT, NF_LAYOUT
from .gradient_exchange import ExpertGradientExchange
from .moonep_collective import MoonEPCollectiveExecution
from .checkpoint_replay import bind_execution, is_recording
from .lifecycle import ExecutionKey, ExpertExecutionPolicy, MoonEPExecutionLifecycle
from .routing.bounded import (
    allocate, bind_current, current_counts, current_k64, device_ids, device_k64,
    device_slot_priority, device_slots, manifest_plan, replica_plan,
)
from .routing.device_routing_tables import HostControl, gather_route_counts, route_histogram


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
        gradient_accumulation_fusion: bool | None = None,
        initial_token_capacity: int | None = None,
        initial_receive_capacity: int | None = None,
        device_route_token_bound: int | None = None,
        placement_policy: str = "balanced",
        early_prepare: bool = False,
        compact_ids: bool = False,
        precision: str = "bf16",
        cache_backward_weights: bool = False,
        device_route_receive_factor: float | None = None,
        balance_target: float | None = None,
        replica_planner: str = "host",
        weight_transport: str | None = None,
        defer_replica_gradients: bool | None = None,
        overlap_router: bool = False,
        async_router: bool = False,
        prioritize_replay: bool = False,
        readiness_planner: bool = False,
        gradient_overlap_rows: int = 0,
        replica_cost_rows: tuple[int, int, int] | None = None,
        overlap_home_copy: bool = False,
        gather_physical_ids: bool = False,
    ) -> None:
        """绑定布局读取器；例如 EP=4 时按规划同步分发并回传 token。"""
        if ep_size < 1 or num_experts < 1 or num_experts % ep_size or not 0 < top_k <= num_experts:
            raise ValueError("非法EP、专家数或top-k")
        self.gradient_accumulation_fusion = gradient_accumulation_fusion
        self.initial_token_capacity = initial_token_capacity
        self.initial_receive_capacity = initial_receive_capacity
        # Legacy YAML coupled planner selection with the weight transport.
        if replica_planner in ("k64", "k64_peer"):
            legacy = "peer" if replica_planner == "k64_peer" else "hccl"
            if weight_transport not in (None, legacy):
                raise ValueError("Legacy planner and weight_transport disagree")
            replica_planner, weight_transport = "moonep", legacy
        if weight_transport is None:
            weight_transport = "hccl"
        if weight_transport not in ("hccl", "peer") or (
                weight_transport == "peer" and (replica_planner != "moonep" or precision != "mxfp8")):
            raise ValueError("Peer weight transport requires MoonEPDevicePlanner and MXFP8")
        self.weight_transport = weight_transport
        if placement_policy not in ("balanced", "traffic", "selective", "bounded"):
            raise ValueError("Unsupported MoonEP placement_policy")
        if replica_planner not in ("host", "moonep") or (
                replica_planner == "moonep" and (placement_policy != "bounded" or balance_target is not None)):
            raise ValueError("MoonEPDevicePlanner requires bounded placement without a host balance_target")
        if type(overlap_router) is not bool or (overlap_router and (
                weight_transport != "peer" or cache_backward_weights)):
            raise ValueError("overlap_router requires uncached peer weights")
        self.overlap_router = overlap_router
        if type(async_router) is not bool or (async_router and not overlap_router):
            raise ValueError("async_router requires overlap_router")
        if type(prioritize_replay) is not bool or (prioritize_replay and (
                weight_transport != "peer" or cache_backward_weights)):
            raise ValueError("prioritize_replay requires uncached peer transport")
        if type(readiness_planner) is not bool or (readiness_planner and replica_planner != "moonep"):
            raise ValueError("readiness_planner requires MoonEP device placement")
        if (type(gradient_overlap_rows) is not int or not 0 <= gradient_overlap_rows <= 2**30
                or (gradient_overlap_rows and not readiness_planner)):
            raise ValueError("gradient_overlap_rows requires readiness_planner and a nonnegative row count")
        self.async_router = async_router
        self.prioritize_replay = prioritize_replay
        self.readiness_planner = readiness_planner
        self.gradient_overlap_rows = gradient_overlap_rows
        if replica_cost_rows is not None and (replica_planner != "moonep"
                or not isinstance(replica_cost_rows, (tuple, list)) or len(replica_cost_rows) != 3
                or any(type(v) is not int or not 0 <= v <= 2**30 for v in replica_cost_rows)):
            raise ValueError("replica_cost_rows requires three nonnegative integer costs for MoonEPDevicePlanner")
        self.replica_cost_rows = tuple(replica_cost_rows or (0, 0, 0))
        self.replica_planner = replica_planner
        bf16_device = precision == "bf16" and replica_planner == "moonep"
        if device_route_token_bound is not None and (
                (precision != "mxfp8" and not bf16_device)
                or type(device_route_token_bound) is not int or device_route_token_bound <= 0):
            raise ValueError("device_route_token_bound requires a positive integer and MXFP8 or BF16 MoonEPDevicePlanner")
        if placement_policy == "bounded":
            if (type(device_route_receive_factor) not in (int, float) or not 1 <= device_route_receive_factor <= 4
                    or not device_route_token_bound or device_route_token_bound * top_k > 2**20
                    or (replica_planner == "host" and (ep_size, num_experts, replica_capacity, top_k) != (8, 16, 2, 6))
                    or ep_size < 2 or (replica_capacity is not None and not 1 <= replica_capacity <= num_experts // ep_size)
                    or early_prepare or compact_ids):
                raise ValueError("Bounded MoonEP needs a token bound, factor [1,4], 1..home guest slots and "
                                 "host MXFP8 requires EP8 E16 B2 K6")
        elif device_route_receive_factor is not None:
            raise ValueError("device_route_receive_factor requires bounded placement")
        if balance_target is not None and (
                placement_policy != "bounded" or type(balance_target) not in (float, int)
                or not 1 <= balance_target <= device_route_receive_factor):
            raise ValueError("balance_target requires bounded placement and 1 <= target <= receive factor")
        self.balance_target = balance_target
        self.device_route_receive_factor = device_route_receive_factor
        if type(early_prepare) is not bool or type(compact_ids) is not bool:
            raise TypeError("early_prepare and compact_ids must be boolean")
        if (early_prepare or placement_policy == "selective") and device_route_token_bound is None:
            raise ValueError("Early preparation and selective placement require device_route_token_bound")
        if defer_replica_gradients is not None and (
                type(defer_replica_gradients) is not bool or (precision != "mxfp8" and not bf16_device)):
            raise ValueError("defer_replica_gradients requires MXFP8 or BF16 MoonEPDevicePlanner and a boolean")
        self.defer_replica_gradients = defer_replica_gradients
        if type(overlap_home_copy) is not bool or (overlap_home_copy and precision != "bf16"):
            raise ValueError("overlap_home_copy requires a boolean and BF16 weights")
        self.overlap_home_copy = overlap_home_copy
        if type(gather_physical_ids) is not bool or (gather_physical_ids and not bf16_device):
            raise ValueError("gather_physical_ids requires a boolean and BF16 MoonEP device placement")
        self.gather_physical_ids = gather_physical_ids
        if (compact_ids or placement_policy in ("selective", "traffic")) and (
                precision != "mxfp8" or (ep_size, num_experts, replica_capacity) != (8, 16, 2)):
            raise ValueError("Compact IDs and traffic policies require indexed MXFP8 EP8 with 16 experts and B=2")
        if type(cache_backward_weights) is not bool or (cache_backward_weights and precision != "mxfp8"):
            raise ValueError("cache_backward_weights requires MXFP8")
        self.cache_backward_weights = cache_backward_weights
        self.placement_policy = placement_policy
        self.early_prepare = early_prepare
        self.compact_ids = compact_ids
        self.device_route_token_bound = device_route_token_bound
        self.precision = precision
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
        self.runtime = None
        self.layer = -1
        self.weight_group = ep_group
        self.gradient_owner = None


class MoonEPExecutionService(MoonEPExecutionLifecycle):
    """Own one retained trace and lease registry; Context borrows this object."""

    def __init__(
        self,
        executors: list,
        *,
        standalone_prefetch: bool = False,
        use_megamoe: bool = False,
    ) -> None:
        """Bind common owners and construct optional physical resources lazily."""
        if not use_megamoe and any(getattr(item, "replica_planner", "host") != "host" for item in executors):
            raise ValueError("NF uses the HyperParallel planner. Remove replica_planner or select megamoe_managed.")
        super().__init__(executors)
        self.gradient_merge_stream = None
        self._gradient_exchanges: dict[tuple, ExpertGradientExchange | None] = {}
        self.policy = ExpertExecutionPolicy(standalone_prefetch)
        self._routing_admitted = False
        self.use_megamoe = use_megamoe
        self.layout = MEGA_LAYOUT if use_megamoe else NF_LAYOUT
        for binding in executors:
            binding.prefetch_axes = use_megamoe or getattr(binding, "cache_backward_weights", False)
            if getattr(binding, "defer_replica_gradients", None) is None:
                binding.defer_replica_gradients = use_megamoe
        self.device_planner = None
        self.local_slots = None
        self.peer_weights = None
        self.manifest_group = None
        self.manifest_stream = None
        self.peer_initialized = False
        self.route_worker = None
        self.return_group = None
        self.early_read = None
        self.staged_publication = None
        self.pending_rows = {}
        self.peer_slots = {}
        self.manifest = None
        self.megamoe = None
        self.replica_group = None
        self.forward_prefetch = {}
        self.replay_weights = {}
        self.backward_weights = {}
        self.checkpointed: set[ExecutionKey] = set()
        self._configure_groups()
        self.resources = CollectiveExpertParameterResources(executors)
        self.resources.layout = self.layout
        self.stages = ()

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Create one original invocation."""
        if self.policy.closed or self.policy.poisoned:
            raise RuntimeError("MoonEP is closed or has failed")
        key = super().create_execution_key(executor)
        self.policy.record_new_execution(key)
        if (self.use_megamoe or getattr(executor, "cache_backward_weights", False)) and is_recording():
            self.checkpointed.add(key)
        return key

    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Publish a lease only after the backend has prepared the home and replica views."""
        if key.version != self.version:
            raise RuntimeError("An old execution cannot read weights after an optimizer update")
        if key in self.weight_leases:
            return self.weight_leases[key]
        # Resolve the batch once before restoring any uncached replay/B lease.
        # Original forward still owns its prefetched home lease at this point.
        if key in self.peer_slots and key.layer not in self.forward_prefetch:
            self._resolve_manifest()
        binding, plan = self.executions[key]
        if key in self.pending_rows and binding.layer not in self.forward_prefetch:
            self._prefetch_row(key)
        if key in self.backward_weights:
            lease = self.resources.restore_mxfp8_axes(
                self.backward_weights[key], self.replay_weights.get(key), self.layout,
            )
            self.weight_leases[key] = lease
            return lease
        if binding.layer in self.forward_prefetch:
            lease = self.forward_prefetch.pop(binding.layer)
            lease.slot.key = key
        elif (ready_events and self.use_megamoe and key.layer in self.fsdp_layers
              and getattr(binding, "weight_transport", None) == "peer"
              and not binding.cache_backward_weights and self.resources.stream is not None):
            lease = self.resources.quantize_restored_home(binding, ready_events, replay=key in self.checkpointed)
        else:
            lease = self.resources.prepare_expert_weights(binding, plan, key, ready_events=ready_events)
        if key in self.replay_weights:
            lease.mx_axes = {self.layout.axis(False): self.replay_weights[key]}
        self.weight_leases[key] = lease
        return lease

    def acquire_expert_weight_views(self, key: ExecutionKey, *, backward: bool = False) -> Any:
        """Borrow fresh views of the currently restored home parameters."""
        lease = self.require_weight_lease(key)
        binding, plan = self.executions[key]
        if binding.precision == "mxfp8":
            return self.resources.acquire_mxfp8_weights(binding, plan, lease, self.use_megamoe, backward)
        return self.resources.acquire_expert_weight_views(lease)

    def release_expert_weight_lease(self, key: ExecutionKey) -> None:
        """Release the physical lease before retiring its shared invocation."""
        lease = self.weight_leases[key]
        self.resources.release_expert_weight_lease(lease)
        del self.weight_leases[key]

    def complete_expert_execution(self, key: ExecutionKey) -> None:
        """Retire per-call resources while keeping the parameter version intact."""
        self.pending_rows.pop(key, None)
        if self.peer_slots.pop(key, None) is not None:
            self.manifest = None
        self.backward_weights.pop(key, None)
        self.replay_weights.pop(key, None)
        self.checkpointed.discard(key)
        super().complete_expert_execution(key)
        self.policy.retire_completed_execution(key)

    @torch.no_grad()
    def prefetch_replay_before_return(self):
        """Give checkpoint recomputation first use of the weight link."""
        if not self.trace or self.policy.closed or self.policy.poisoned:
            return
        target = self.trace[-1]
        lease = self.weight_leases.get(target)
        if (target in self.checkpointed and lease is not None and not lease.consumed
                and target.version == self.version):
            binding, plan = self.executions[target]
            self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=False)

    @torch.no_grad()
    def prefetch_mxfp8_after_return(self):
        """Use the next restored home lease after submitting the current replica return."""
        if not self.trace or self.policy.closed or self.policy.poisoned:
            return
        target = self.trace[-1]
        lease = self.weight_leases.get(target)
        if lease is None or lease.consumed or target.version != self.version:
            return
        binding, plan = self.executions[target]
        if binding.precision == "mxfp8" and (self.use_megamoe or getattr(binding, "prefetch_axes", False)):
            if target in self.checkpointed:
                self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=False)
            self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=True)

    def _drain_forward_prefetch(self):
        if self.early_read is not None:
            self.policy.poisoned = True
            raise RuntimeError("Unconsumed MoonEP TopK submission at step boundary")
        self.staged_publication = None
        for lease in self.forward_prefetch.values():
            self.resources.acquire_expert_weight_views(lease)
            self.resources.release_expert_weight_lease(lease)
        self.forward_prefetch.clear()

    def finish_step(self) -> None:
        """Require complete gradient delivery before advancing the parameter version."""
        if self.policy.closed:
            raise RuntimeError("MoonEP service is closed")
        self.policy.validate_parameter_version_end(self)
        self._drain_forward_prefetch()
        self.resources.weight_workspace.clear()
        self.fsdp_prefetch_candidates.clear()
        self.version += 1

    def close(self) -> None:
        """Validate ownership and drain the selected physical backend."""
        if self.policy.closed:
            return
        self.policy.validate_parameter_version_end(self)
        self._drain_forward_prefetch()
        if self.route_worker is not None:
            self.route_worker.shutdown()
            self.route_worker = None
        if self.return_group is not None:
            dist.destroy_process_group(self.return_group)
            self.return_group = None
        if self.megamoe is not None:
            self.megamoe.close()
        if self.peer_weights is not None:
            self.peer_weights.close()
            self.peer_weights = None
        if self.replica_group is not None:
            dist.destroy_process_group(self.replica_group)
            self.replica_group = None
        self.fsdp_prefetch_candidates.clear()
        self._gradient_exchanges.clear()
        self.policy.closed = True

    def admit_backward(self, key: ExecutionKey) -> None:
        """Admit the true backward before FSDP prefetch or checkpoint replay can issue W."""
        if self.policy.closed or self.policy.poisoned or not self.trace or self.trace[-1] != key:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward requires the last live forward execution")
        if key.version != self.version or key not in self.executions:
            self.policy.poisoned = True
            raise RuntimeError("MoonEP backward received a retired execution")

        self._prefetch_row(key)
        if len(self.trace) > 1:
            self._prefetch_row(self.trace[-2])

    def prepare_backward_weight_access(self, executor: Any, key: ExecutionKey) -> None:
        """Restore standalone weights at their original replay and prefetch boundary."""
        if executor.layer not in self.fsdp_layers:
            self.prepare_expert_weights(key)
            self.policy.prefetch_previous(self, key)

    def prepare_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        """Build the original route once; checkpoint replay reuses its retained plan."""
        if not self._routing_admitted:
            self._admit_routing_configuration(executor, hidden.device)
        self._collective_forward_execution(executor, key, hidden, ids, scores)

    def _admit_routing_configuration(self, executor, device):
        """Agree on the execution mode and geometry before routing tokens."""
        error = None
        layers = ()
        megamoe = None
        try:
            layers = tuple((item.top_k, item.experts, item.replica_capacity, getattr(item, "precision", "bf16"),
                            getattr(item, "placement_policy", "balanced"), getattr(item, "device_route_token_bound", None),
                            getattr(item, "compact_ids", False), getattr(item, "early_prepare", False),
                            getattr(item, "cache_backward_weights", False), getattr(item, "defer_replica_gradients", False),
                            getattr(item, "device_route_receive_factor", None), getattr(item, "balance_target", None),
                            getattr(item, "replica_planner", "host"), getattr(item, "weight_transport", "hccl"),
                            getattr(item, "overlap_router", False), getattr(item, "replica_cost_rows", (0, 0, 0)),
                            getattr(item, "async_router", False), getattr(item, "prioritize_replay", False),
                            getattr(item, "readiness_planner", False), getattr(item, "gradient_overlap_rows", 0),
                            getattr(item, "overlap_home_copy", False), getattr(item, "gather_physical_ids", False))
                           for item in self.executors)
            bounded = any(row[4] == "bounded" for row in layers)
            cached = any(row[8] for row in layers)
            if cached and (len(self.fsdp_layers) != len(layers) or (self.use_megamoe and not bounded)):
                raise ValueError("Dual cache requires managed FSDP NF or bounded MegaMoE")
            if bounded or (cached and not self.use_megamoe):
                if not all(row == layers[0] for row in layers) or len(self.fsdp_layers) != len(layers):
                    raise ValueError("Replica lookahead requires homogeneous managed FSDP layers")
                if executor.replica_planner == "host" and (
                        dist.get_world_size() != 8 or dist.get_process_group_ranks(executor.group) != list(range(8))
                        or any(p.shard_world_size != 1 or p.replicate_world_size != 1
                               for item in self.executors for p in item.owner.hsdp_scheduler.hsdp_state.hsdp_params)):
                    raise ValueError("Host lookahead requires FSDP EFS1, world EP8")
            if bounded and executor.replica_planner != "host":
                if dist.get_world_size(executor.group) != executor.ranks:
                    raise ValueError("Inconsistent EP topology")
            if self.use_megamoe:
                # HyperMulticore is optional for collective-only installations.
                from .megamoe_execution import MegaMoeExecution

                for item in self.executors:
                    if (getattr(item, "weight_transport", None) != "peer"
                            and (getattr(item, "placement_policy", "balanced") != "balanced"
                            or getattr(item, "compact_ids", False))) and getattr(
                                item.owner, "expert_gradient_forward_routing", None) is not None:
                        raise ValueError("EP8 host optimizations require the single EP gradient plane")
                megamoe = MegaMoeExecution(executor)
            else:
                self.stages = tuple(MoonEPCollectiveExecution(item, self.resources) for item in self.executors)
        except Exception as exc:
            error = exc
        routing = getattr(getattr(executor, "owner", None), "expert_gradient_forward_routing", None)
        axes = ()
        if routing is not None and getattr(executor, "weight_transport", None) == "peer":
            axes = tuple((p.hsdp_placement.dim, tuple(p.padded_sharded_param_size))
                         for p in executor.owner.hsdp_scheduler.hsdp_state.hsdp_params)
        digest = hashlib.sha256(repr((8, layers, self.use_megamoe, routing is not None, axes)).encode()).digest()
        record = torch.tensor((len(layers), *digest, int(error is not None)),
                              dtype=torch.int32, device="cpu")
        if device.type != "cpu":
            record = record.pin_memory().to(device, non_blocking=True)
        gathered, work = gather_route_counts(record, executor.ranks, executor.group, async_op=True)
        if work is not None:
            work.wait()
        if getattr(executor, "weight_transport", None) == "peer" and executor.layer in self.fsdp_layers:
            # Both EFS halves must vote even when only one can use direct exchange.
            param = executor.owner.hsdp_scheduler.hsdp_state.hsdp_params[0]
            if param.shard_world_size == 2:
                shard = param.mesh_info.shard_process_group
                both, _ = gather_route_counts(gathered.flatten(), 2, shard, async_op=False)
                gathered = both.view(-1, record.numel())
                if routing is not None:
                    self.manifest_group = shard
        records = HostControl(gathered).tolist() if executor.ranks > 1 else None
        if error is not None or (records and any(row[-1] or row[:-1] != records[0][:-1] for row in records)):
            self.policy.poisoned = True
            raise RuntimeError("MoonEP EP ranks disagreed on the backend, routing geometry or ABI"
                               + (f": {error}" if error is not None else "")) from error
        if bounded or (cached and not self.use_megamoe):
            # Separate replica traffic from the FSDP data-parallel collectives.
            members = dist.get_process_group_ranks(executor.group)
            order = {"sort_ranks": False} if members != sorted(members) else {}
            self.replica_group = dist.new_group(members, backend="hccl", use_local_synchronization=True, **order)
            if dist.get_process_group_ranks(self.replica_group) != members:
                raise RuntimeError("Replica and EP group order differ")
            if self.use_megamoe and bounded and executor.replica_planner != "host":
                from .peer_weights import ep_topology
                self.topology = ep_topology(self.replica_group, device)
                nodes = tuple(self.topology.index(peer) for peer in self.topology)
                from .routing.replica_links import ReplicaLinks
                links = ReplicaLinks(nodes, device)
                self.device_planner = megamoe.bind_replica_planner(executor, device, nodes)
                if links.has_candidates and getattr(executor, "readiness_planner", False):
                    self.device_planner.link_candidate = partial(device_slots, links=links)
                    links = None
                for item in self.executors:
                    item.replica_links = links if links is not None and links.has_candidates else None
                self.home_ids = torch.arange(executor.experts, dtype=torch.int32, device=device).view(
                    executor.ranks, executor.home_count)
                self.local_slots = torch.arange(executor.home_count, dtype=torch.int64, device=device)
                self.priority = device_slot_priority(device, executor.ranks, executor.home_count,
                                                     executor.replica_capacity)
            if getattr(executor, "prioritize_replay", False):
                # Lookahead availability is rank-local. Keep the G sequence independent
                # of W even when only part of the group has a restored lease.
                self.return_group = dist.new_group(members, backend="hccl", use_local_synchronization=True, **order)
            for item in self.executors:
                item.return_group = self.return_group if self.return_group is not None else self.replica_group
                item.weight_group = self.replica_group
                if getattr(item, "overlap_router", False):
                    item.route_group = self.replica_group
        self.megamoe = megamoe
        self._routing_admitted = True

    def execute_experts(
        self,
        execution_layer_index: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        expert_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
        output_shape: tuple | None = None,
    ) -> torch.Tensor:
        """Execute the selected path on original tokens and router outputs."""
        executor = self.executors[execution_layer_index]
        key = self.resolve_forward_execution_key(executor, hidden_states, topk_ids, topk_weights)
        output = self._execute_expert_graph(executor, key, hidden_states, topk_weights, expert_weights)
        if output_shape is not None:
            output = output.reshape(output_shape)
        return output

    def _configure_groups(self) -> None:
        """Reuse EP payload groups and register the common FSDP gradient owner."""
        for executor in self.executors:
            executor.weight_group = executor.group
            scheduler = getattr(executor.owner, "hsdp_scheduler", None)
            if scheduler is not None:
                groups = {
                    param.mesh_info.shard_process_group for param in scheduler.hsdp_state.hsdp_params
                    if param.shard_world_size > 1
                }
                if len(groups) > 1:
                    raise ValueError("All expert weights in a unit must share the EFS group")
                executor.gradient_owner = executor.owner._prepare_fsdp_runtime(self, executor)

    def _execute_expert_graph(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        expert_weights: Any,
    ) -> torch.Tensor:
        """Preserve graph-external weighting and inference retirement for each ABI."""
        weights = expert_weights if expert_weights is not None else executor.read_weights()
        if self.megamoe is not None:
            return self.megamoe.run_forward(self, key, hidden, scores, weights)
        return self.stages[key.layer].run_forward(self, key, hidden, scores, weights)

    def finish_raw(self, key, raw):
        """Retire inference calls before path-specific output combination."""
        if not (torch.is_grad_enabled() and raw.requires_grad):
            self.complete_expert_execution(key)

    def gradient_exchange_for(
        self, ep_group: dist.ProcessGroup, shard_group: dist.ProcessGroup, device: torch.device,
    ) -> ExpertGradientExchange | None:
        """Share the plane group and exchange stream across layers with the same EP and EFS groups."""
        key = (ep_group, shard_group)
        if key not in self._gradient_exchanges:
            self._gradient_exchanges[key] = ExpertGradientExchange.from_groups(ep_group, shard_group, device)
        return self._gradient_exchanges[key]

    def register_fsdp_layer(self, layer: int) -> None:
        """Record a validated independent expert FSDP unit."""
        self.fsdp_layers.add(layer)

    def _forward_home(self, binding, key):
        """Share local quantization between FSDP lookahead and demand."""
        lease = self.forward_prefetch.get(binding.layer)
        if lease is None:
            lease = self.resources.quantize_home(binding, key)
            self.forward_prefetch[binding.layer] = lease
        return lease

    def notify_fsdp_prefetch(self, binding: Any, owner: Any, state: Any, direction: str) -> None:
        """Admit a candidate only for a schedule with a shared compute-stream order."""
        # NF admission installs the dedicated weight group before its stream is created.
        if (direction == "forward" and binding.precision == "mxfp8"
                and (getattr(binding, "placement_policy", None) == "bounded" if self.use_megamoe
                     else self._routing_admitted and getattr(binding, "cache_backward_weights", False))
                and not state.scheduler_ctx.root_bp_state and not self.policy.closed and not self.policy.poisoned
                and binding.layer not in self.forward_prefetch and not any(k.layer == binding.layer for k in self.trace)):
            key = ExecutionKey(binding.layer, -1, self.version)
            stream = self.resources.stream if not self.use_megamoe or self.device_planner is not None else None
            if stream is None:
                state.wait_for_unshard()
                self._forward_home(binding, key)
            else:
                # Copy restored weights on the weight stream. The expert consumer
                # joins the lease before FSDP can release its source views.
                stream.wait_stream(torch.npu.current_stream(state.device))
                with torch.npu.stream(stream):
                    state.wait_for_unshard()
                    lease = self._forward_home(binding, key)
                    # The current vote retires readers of the alternate bank.
                    # An asynchronous worker may not have enqueued that fence
                    # yet. Leave staging to demand while the vote is pending.
                    if (self.peer_weights is not None and self.staged_publication is None
                            and not (getattr(binding, "async_router", False) and self.early_read is not None)):
                        staged = self.peer_weights.stage(lease.quantized_home[0][:4])
                        self.staged_publication = (binding.layer, staged)
            return
        if (direction != "backward" or not self.fsdp_backward_prefetch_enabled
                or self.policy.closed or self.policy.poisoned or state.scheduler_ctx.defer_grad_finalize):
            return
        # Start the first row transfer during backward FSDP lookahead, before
        # expert demand. Never wait for an unfinished host copy in this hook.
        if (getattr(binding, "weight_transport", None) == "peer" and self.manifest is not None
                and self.trace and self.trace[-1].layer == binding.layer
                and (self.manifest.ready is None or self.manifest.ready.query())):
            self._prefetch_row(self.trace[-1])
        key = self.policy.select_prefetch_execution(self, binding)
        if key is not None:
            self.record_fsdp_prefetch(key, owner, state.device)

    def prepare_fsdp_home(self, binding: Any, *, backward: bool) -> None:
        """Use the current invocation's routing inputs or retained backward plan."""
        pending = self.forward_inputs.get(binding.layer)
        submit_forward = False
        if pending is not None:
            key, values = pending
            if key in self.weight_leases:
                return
            # Replay already owns a route and follows backward lease scheduling.
            submit_forward = ((self.use_megamoe or getattr(binding, "cache_backward_weights", False))
                              and binding.precision == "mxfp8" and key not in self.executions)
            if (not backward and key not in self.executions and getattr(binding, "overlap_home_copy", False)):
                # FSDP has restored this version. Only stage local rows, never guess the route.
                self.resources.stage_home_for_routing(binding, key)
            self.prepare_forward_execution(binding, key, *values)
        elif backward and self.trace and self.trace[-1].layer == binding.layer:
            key = self.trace[-1]
        else:
            return
        self.prepare_restored_weights(key)
        if submit_forward:
            _, plan = self.executions[key]
            lease = self.require_weight_lease(key)
            with torch.profiler.record_function("MoonEP.forward_weights.route_ready"):
                self.resources.prefetch_mxfp8_axis(binding, plan, lease, backward=False)
                if getattr(binding, "cache_backward_weights", False) and key not in self.pending_rows:
                    self.backward_weights[key] = lease.mx_axes[self.layout.axis(True)]
                if key in self.checkpointed and binding.cache_backward_weights:
                    self.replay_weights[key] = lease.mx_axes[self.layout.axis(False)]

    def capture_fsdp_forward_inputs(self, binding: Any, values: tuple) -> None:
        """Own invocation creation and the original pending/live-call guards."""
        if len(values) != 3 or binding.layer in self.forward_inputs:
            raise RuntimeError("MoonEP requires one pending (hidden, ids, scores) invocation per expert module")
        key = bind_execution(binding, lambda: self.create_execution_key(binding))
        if torch.is_grad_enabled() and any(
            retained.layer == key.layer and retained != key for retained in self.executions
        ):
            raise RuntimeError("FSDP MoonEP requires backward before reusing the same expert module")
        self.forward_inputs[binding.layer] = key, values

    def on_selected(self, executor, ids):
        """Launch only from an existing FSDP lease, never from checkpoint replay."""
        if (ids.is_inference() or self.peer_weights is None or self.peer_weights.mixed or self.policy.closed
                or self.policy.poisoned or executor.layer not in self.forward_prefetch
                or any(key.layer == executor.layer for key in self.trace)):
            return
        if self.early_read is not None:
            raise RuntimeError("MoonEP requires one gate followed by its expert consumer")
        lease = self.forward_prefetch[executor.layer]
        homes = lease.quantized_home[0][:4]
        stream = self.resources.stream
        stream.wait_stream(torch.npu.current_stream(ids.device))
        ids.record_stream(stream)
        try:
            # Bank ownership stays on the calling thread. The worker only uses
            # immutable views and the dedicated EP vote group until demand.
            with torch.npu.stream(stream):
                publication = self._publish(executor, homes)
            args = (executor, ids, homes, publication, stream)
            version = ids._version
            if getattr(executor, "async_router", False):
                if self.route_worker is None:
                    self.route_worker = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="moonep-route",
                        initializer=torch.npu.set_device, initargs=(ids.device,))
                result = self.route_worker.submit(self._issue_route, *args)
            else:
                result = self._issue_route(*args)
            self.early_read = (executor.layer, ids, version, result)
        except BaseException:
            self.policy.poisoned = True
            raise

    @torch.no_grad()
    def _issue_route(self, executor, ids, homes, publication, stream):
        with torch.npu.stream(stream):
            flat = ids.reshape(-1, executor.top_k)
            slots, row, valid, order = device_k64(executor, flat, self.device_planner)
            physical = self.peer_weights.read(homes, slots[executor.rank], publication)
            virtual = device_ids(flat, slots, row, self.home_ids, self.priority, order)
            return (slots, valid, virtual), physical, stream.record_event()

    def _publish(self, executor, homes):
        previous, self.staged_publication = self.staged_publication, None
        staged = previous[1] if previous is not None and previous[0] == executor.layer else None
        return self.peer_weights.publish(homes, staged=staged, route_fence=True)

    def _bind_peer(self, executor, key, ids):
        """Use device IDs for both mapped and sparse HCCL weights. Defer reverse splits."""
        from .peer_weights import PeerWeights
        lease = self._forward_home(executor, key)
        homes, _, quantizer, dtypes = lease.quantized_home
        if not self.peer_initialized:
            width = sum(t[0].numel() * t.element_size() for t in homes[:4])
            self.peer_weights = PeerWeights.try_open(
                self.replica_group, ids.device, width, executor.home_count, self.topology,
            )
            self.empty_replica = replica_plan((), executor.rank, ids.device, executor.ranks, executor.home_count)
            self.peer_initialized = True
        stream = self.resources.stream
        early, self.early_read = self.early_read, None
        if early is not None:
            layer, original, version, result = early
            try:
                route, physical, ready = result.result() if isinstance(result, Future) else result
            except BaseException:
                self.policy.poisoned = True
                raise
            if (layer != executor.layer or original._version != version
                    or ids.data_ptr() != original.data_ptr() or ids.stride() != original.reshape_as(ids).stride()):
                raise RuntimeError("MoonEP gate changed TopK before expert consumption")
            consumer = torch.npu.current_stream(ids.device)
            consumer.wait_event(ready)
            for tensor in route:
                tensor.record_stream(consumer)
            slots, valid, virtual = route
        else:
            published = None
            if self.peer_weights is not None:
                # Lookahead can skip a layer. Only demand commits a bank, in EP order.
                with torch.npu.stream(stream):
                    publication = self._publish(executor, homes[:4])
                    published = stream.record_event()
            slots, row, valid, order = device_k64(executor, ids, self.device_planner, published)
            needs_splits = self.peer_weights is None or self.peer_weights.mixed
            pending = HostControl(slots.masked_fill(~valid, -2)) if needs_splits else None
            routed = torch.npu.Event(enable_timing=True)
            routed.record(torch.npu.current_stream(ids.device))
            stream.wait_event(routed)
            slots.record_stream(stream)
            if pending is not None:
                virtual = device_ids(ids, slots, row, self.home_ids, self.priority, order)
                replica = manifest_plan(pending.tolist(), executor.rank, executor.home_count)
            with torch.npu.stream(stream):
                if pending is None:
                    physical = self.peer_weights.read(homes[:4], slots[executor.rank], publication)
                elif self.peer_weights is not None:
                    physical = self.peer_weights.read_mixed(executor, homes[:4], replica, publication)
                else:
                    physical = self.resources.exchange_mxfp8_axis(
                        executor, replica, homes[:4], executor.home_count + executor.replica_capacity)

                ready = torch.npu.Event(enable_timing=True)
                ready.record(stream)
        self.peer_slots[key] = slots.masked_fill(~valid, -2)
        lease.mx_axes = {"col": (physical, ready, quantizer, dtypes)}
        lease.quantized_home = None
        lease.slot.home_layout_read_done = ready
        if executor.cache_backward_weights:
            self.pending_rows[key] = (homes[4:], quantizer, dtypes)
        if len(self.peer_slots) == len(self.executors):
            self._submit_manifest()
        if early is None and pending is None:
            virtual = device_ids(ids, slots, row, self.home_ids, self.priority, order)
        # Invalid votes are rejected by the fused route and batch manifest.
        virtual.masked_fill_(~valid, -1)
        return self.megamoe.bind_physical_ids(self.empty_replica, virtual)

    def _submit_manifest(self):
        self.manifest_keys = sorted(self.peer_slots, key=lambda key: key.layer)
        local = torch.stack([self.peer_slots[key] for key in self.manifest_keys])
        # During no_sync, the EP return accumulates locally. EFS participates
        # only on the microbatch that actually delivers final shards.
        if self.manifest_group is None or not self.executors[0].owner.hsdp_scheduler.hsdp_state.reduce_grads:
            self.manifest = HostControl(local.unsqueeze(0))
            return
        # Queue one pair exchange and one pinned copy outside the compute stream.
        if self.manifest_stream is None:
            self.manifest_stream = torch.npu.Stream(device=local.device)
        stream = self.manifest_stream
        stream.wait_stream(torch.npu.current_stream(local.device))
        local.record_stream(stream)
        with torch.npu.stream(stream):
            both, work = gather_route_counts(local.flatten(), 2, self.manifest_group, async_op=True)
            work.wait()
            self.manifest = HostControl(both.view(2, *local.shape))

    def _resolve_manifest(self):
        """One host join per microbatch, shared by backward W and gradient return."""
        if not self.peer_slots:
            return
        if self.manifest is None:
            self._submit_manifest()
        tables = self.manifest.tolist()
        if set(self.manifest_keys) != set(self.peer_slots):
            raise RuntimeError("MoonEP peer manifest does not match live forward calls")
        plans = []
        for index, key in enumerate(self.manifest_keys):
            executor, _ = self.executions[key]
            routing = getattr(getattr(executor, "owner", None), "expert_gradient_forward_routing", None)
            if routing is not None and not executor.owner.hsdp_scheduler.hsdp_state.reduce_grads:
                routing = None
            if (routing is None) != (len(tables) == 1):
                raise RuntimeError("MoonEP layers disagree on direct gradient exchange")
            shard = 0 if routing is None else routing.shard
            partner = None if routing is None else tables[1-shard][index]
            plans.append(manifest_plan(tables[shard][index], executor.rank, executor.home_count, routing, partner))
        # Both cached MXFP8 packing and bounded gradient merging use send_slots
        # in wire order. Leave the equivalent send_ids on CPU to avoid an H2D.
        for key, replica in zip(self.manifest_keys, plans):
            executor, plan = self.executions[key]
            self.executions[key] = executor, replace(plan, **vars(replica))
        self.peer_slots.clear()
        self.manifest = None

    def _prefetch_row(self, key):
        if key not in self.pending_rows:
            return
        self._resolve_manifest()
        executor, plan = self.executions[key]
        local, quantizer, dtypes = self.pending_rows.pop(key)
        with torch.npu.stream(self.resources.stream):
            table = self.resources.exchange_mxfp8_axis(
                executor, plan, local, executor.home_count + executor.replica_capacity)
            ready = self.resources.stream.record_event()
        self.backward_weights[key] = (table, ready, quantizer, dtypes)

    def _bind_bounded(self, executor, hidden, ids, scores, key=None):
        """All ranks agree on the current bounded allocation before exchanging any weights."""
        if self.megamoe is not None:
            self.megamoe.validate_inputs(hidden, ids, scores, executor.read_weights(), executor)
        elif (ids.shape != scores.shape or ids.numel() != hidden.numel() // hidden.shape[-1] * executor.top_k
              or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Bounded NF requires integral Top-K IDs matching tokens and scores")
        ids = ids.reshape(-1, executor.top_k)
        if getattr(executor, "weight_transport", None) == "peer":
            return self._bind_peer(executor, key, ids)
        if executor.replica_planner == "moonep":
            if self.device_planner is None:
                raise RuntimeError("MoonEPDevicePlanner was not bound during routing admission")
            guests, physical, counts, device_counts = current_k64(
                executor, ids, self.device_planner, self.home_ids, self.priority,
            )
        else:
            counts, order = current_counts(executor, ids)
            allocation, guests = allocate(counts, executor.device_route_receive_factor, executor.balance_target)
        replica = replica_plan(guests, executor.rank, ids.device, executor.ranks, executor.home_count,
                               local_slots=self.local_slots)
        if executor.precision == "bf16":
            # BF16 Push needs explicit physical counts. Use the same compact
            # columns as HCCL so empty guest slots cannot shift the weight rows.
            return self.megamoe.bind_physical_ids(replica, physical, counts, executor.rank, device_counts)
        # Submit W as soon as the validated guest list is available.
        lease = self.forward_prefetch.get(executor.layer)
        if lease is not None:
            self.resources.prefetch_mxfp8_axis(executor, replica, lease, backward=False)
        if executor.replica_planner == "moonep":
            return self.megamoe.bind_physical_ids(replica, physical)
        return bind_current(replica, executor.rank, ids, order, counts, allocation, self.megamoe)

    def _collective_forward_execution(
        self,
        executor: Any,
        key: ExecutionKey,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        """Build the original route from the restoration hook; replay reuses it.

        Args:
            key: Invocation captured before FSDP's parameter restoration.
            hidden: Source token activations, used only for metadata dimensions.
            ids: Original Top-K expert IDs.
            scores: Original differentiable routing weights, retaining their dtype.
        """
        if key in self.executions:
            return
        try:
            # First layer or missed lookahead. Start only local work before the
            # current route is known. Replay returned above with the retained plan.
            if (not self.use_megamoe and key.layer in self.fsdp_layers
                    and getattr(executor, "cache_backward_weights", False)):
                self._forward_home(executor, key)
            if getattr(executor, "placement_policy", None) == "bounded":
                plan = self._bind_bounded(executor, hidden, ids, scores, key)
            elif self.megamoe is not None:
                home = executor.read_weights()
                gathered, work, error = self._exchange_route_counts(executor, key, hidden, ids, scores, home)
                if getattr(executor, "early_prepare", False):
                    plan = self.megamoe.build_token_plan(executor, ids, gathered, work, error, hidden=hidden)
                else:
                    plan = self.megamoe.build_token_plan(executor, ids, gathered, work, error)
            else:
                plan = self.stages[key.layer].build_token_plan(
                    hidden, ids, scores, graphs=self.resources.planning_graphs,
                )
            self.executions[key] = executor, plan
        except BaseException:
            if self.megamoe is not None or getattr(executor, "placement_policy", None) == "bounded":
                self.policy.poisoned = True
            raise

    def _exchange_route_counts(
        self, executor: Any, key: ExecutionKey, hidden: torch.Tensor, ids: torch.Tensor,
        scores: torch.Tensor, home: tuple,
    ) -> tuple[torch.Tensor, dist.Work | None, Exception | None]:
        """Exchange extent and execution identity together before replica or token payloads."""
        error = None
        flat = ids.reshape(-1)
        try:
            self.megamoe.validate_inputs(hidden, ids, scores, home, executor)
            if ids.numel() > 2**20 or not 1 <= executor.experts <= 2**20:
                raise ValueError("expert counts exceed the exact histogram extent")
            local = route_histogram(flat, executor.experts)
        except Exception as exc:
            error = exc
            local = torch.zeros(executor.experts, dtype=torch.int64, device=ids.device)
        expected = (key.invocation - 1) % len(self.executors)
        invalid = (
            error is not None or self.policy.poisoned or self.policy.closed
            or key.version != self.version or key.invocation != self.sequence or key.layer != executor.layer
            or not self.trace or self.trace[-1] != key
        )
        mask = sum(int(value.requires_grad) << i for i, value in enumerate((hidden, scores, *home)))
        identity = (key.layer, key.invocation, key.version, len(self.executors), expected, int(torch.is_grad_enabled()), mask)
        duplicate = None
        if error is None and ids.shape[1] > 1:
            sorted_choices = ids.float().sort(dim=1).values
            duplicate = (sorted_choices[:, 1:] == sorted_choices[:, :-1]).any()
        header = torch.tensor((*identity, int(invalid)), dtype=torch.int64)
        payload = torch.cat((local, header.pin_memory(device=ids.device).to(ids.device, non_blocking=True)))
        payload[-1].bitwise_or_((local.sum() != ids.numel()).long())
        if duplicate is not None:
            payload[-1].bitwise_or_(duplicate.long())
        routing = getattr(getattr(executor, "owner", None), "expert_gradient_forward_routing", None)
        group = executor.group if routing is None else routing.group
        size = executor.ranks if routing is None else len(routing.peers)
        gathered, work = gather_route_counts(payload, size, group, async_op=True)
        return gathered, work, error

    def begin_checkpoint_replay(self, backward_key: ExecutionKey, *, error: Any = None) -> None:
        """Allow replay before the output gradient hook without consuming the true B key."""
        if error is None and (
            backward_key.version != self.version
            or backward_key not in self.executions
            or backward_key not in self.trace
        ):
            error = RuntimeError("MoonEP replay requires a live original invocation")
        if error is not None:
            raise error
        if self.trace[-1] == backward_key:
            self.admit_backward(backward_key)

    def release_replay_lease(self, key: ExecutionKey) -> None:
        """Return only a live intermediate R lease, retaining its original plan/trace."""
        if key not in self.executions or key not in self.trace:
            raise RuntimeError("MoonEP replay release requires a live original invocation")
        self.require_weight_lease(key)
        self.release_expert_weight_lease(key)
        if key.layer in self.fsdp_layers:
            self.fsdp_prefetch_candidates.pop(key, None)
            self.replay_released.add(key)
