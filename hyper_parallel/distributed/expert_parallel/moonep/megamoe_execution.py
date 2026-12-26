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
"""Connect upstream BF16 and MXFP8 MegaMoE to the HP-owned replica lifecycle."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

import numpy as np
import torch

from hyper_multicore import (
    MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, PreparedExpertInvocation, SwiGLUParameters,
)
from hyper_multicore.experimental import MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding

from .checkpoint_replay import is_replaying
from .expert_parameters import return_home_gradients
from .routing.device_routing_tables import HostControl
from .routing.bounded import render_ids as _render_ids
from .routing.host_ep8 import compile_host_ep8, supports_traffic_policy
from .routing.native_plan import native_plan_for
from .routing.placement import RoutingPlacement, plan_host_placement
from .routing.plan import ExecutionPlan, ReplicaPlan

if TYPE_CHECKING:
    from .gradient_exchange import AllToAllExpertGradientExchange
    from .runtime import CollectiveExpertBinding


@dataclass(frozen=True, kw_only=True)
class MegaMoeExecutionPlan(ExecutionPlan):
    """The shared W/G plan and the admitted physical MegaMoE layout."""

    prepared: PreparedExpertInvocation


def _check_route_votes(rows: list, reference: list, error: Exception | None = None) -> None:
    """Admit a peer EP group and the shared plane invocation."""
    if (not rows or any(row[-1] or row[:-1] != rows[0][:-1] for row in rows)
            or rows[0][:6] != reference[:6]):
        raise RuntimeError(f"MoonEP route admission failed across the gradient plane: {rows}") from error


def _compile_native_route(
    executor: CollectiveExpertBinding, ids: torch.Tensor, gathered: torch.Tensor, order: torch.Tensor,
    allocator, ub_bytes: int, guest_capacity: int, error: Exception | None,
    routing: AllToAllExpertGradientExchange | None = None,
) -> MegaMoeExecutionPlan:
    """Build physical routing and W/G controls from the same device allocation."""
    ranks, experts = executor.ranks, executor.experts
    if routing is not None:
        gathered, peer_votes = routing.split_forward_votes(gathered)
        gathered = gathered.contiguous()
    counts = gathered[:, :experts].to(torch.int32).contiguous()
    ends, copies, status = allocator.moonep_allocate(counts, guest_capacity, ub_bytes)
    table, repeats, labels, control = allocator.moonep_render(
        gathered, counts, ends, copies, status, executor.rank, guest_capacity,
        executor.top_k, order.numel(), ub_bytes,
    )
    packet_values = control
    if routing is not None:
        peer_counts = peer_votes[:, :experts].to(torch.int32).contiguous()
        _, peer_copies, peer_status = allocator.moonep_allocate(peer_counts, guest_capacity, ub_bytes)
        packet_values = torch.cat((
            control, peer_status[:1], peer_copies.flatten(), gathered[0, experts:],
            peer_votes[:, experts:].flatten(),
        ))
    packet = HostControl(packet_values)
    offset = 8 + 4 * ranks
    sorted_ids = torch.repeat_interleave(labels, repeats, output_size=order.numel())
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, sorted_ids)
    send_ids = control[offset:offset + experts].long()
    host = packet.tolist()
    if not host[7]:
        raise RuntimeError("MoonEP device route admission failed") from error
    token_send, token_recv, weight_send, weight_recv = (
        host[8 + i * ranks:8 + (i + 1) * ranks] for i in range(4)
    )
    sent = sum(weight_send)
    send_slots = tuple(host[offset:offset + sent])
    offset += experts
    rows = [host[offset + i * 7:offset + (i + 1) * 7] for i in range(ranks)]
    receive_rows = None
    if routing is not None:
        extra = offset + 7 * ranks
        if not host[extra]:
            raise RuntimeError("MoonEP could not allocate the other EP coordinate in the gradient plane")
        copies_begin = extra + 1
        vote_begin = copies_begin + experts
        home_count = executor.home_count
        peer_slots = tuple(
            tuple(expert % home_count for expert in host[start:start + home_count]
                  if expert >= 0 and expert // home_count == executor.rank)
            for start in range(copies_begin, vote_begin, home_count)
        )
        peer_rows = [host[start:start + 8] for start in range(vote_begin + 8, len(host), 8)]
        _check_route_votes(peer_rows, host[vote_begin:vote_begin + 8], error)
        receive_rows = routing.receive_rows(weight_send, send_slots, peer_slots)
    return MegaMoeExecutionPlan(
        token_send=token_send, token_recv=token_recv, weight_send=weight_send, weight_recv=weight_recv,
        send_ids=send_ids[:sent], home_count=executor.home_count, any_migration=bool(host[3]),
        send_slots=send_slots,
        prepared=PreparedExpertInvocation(virtual.view_as(ids), table, None, host_summary_rows=rows),
        direct_gradient_receive_rows=receive_rows,
    )


def _compile_host_route(
    placement: RoutingPlacement,
    ids: torch.Tensor,
    order: torch.Tensor,
    rank: int,
    guest_capacity: int,
    routing: AllToAllExpertGradientExchange | None = None,
    peer_placement: RoutingPlacement | None = None,
) -> MegaMoeExecutionPlan:
    """Build both layouts from the already admitted CPU tables in one pass."""
    counts, allocation = placement.counts.numpy(), placement.allocation.numpy()
    ranks, experts = counts.shape
    home = experts // ranks
    width = home + guest_capacity
    peers = np.arange(ranks)
    logical = np.arange(experts)
    is_home = logical[:, None] // home == peers
    guests = ~is_home & (allocation > 0)
    home_begin, home_end = rank * home, (rank + 1) * home
    home_guests = guests[home_begin:home_end]

    source_ends = counts.cumsum(axis=0)
    source_starts = source_ends - counts
    target_ends = allocation.cumsum(axis=1)
    overlap = np.minimum(source_ends[:, :, None], target_ends[None])
    overlap -= np.maximum(source_starts[:, :, None], (target_ends - allocation)[None])
    overlap.clip(0, None, out=overlap)
    # Project the same intersections used by W/G onto home followed by guest slots.
    physical = peers * width + np.where(is_home, logical[:, None] % home, home + guests.cumsum(axis=0) - 1)
    table = np.zeros((ranks, ranks * width), dtype=np.int32)
    present = is_home | guests
    table[:, physical[present]] = overlap[:, present]

    local = counts[rank]
    offsets = source_starts[rank] - (local.cumsum() - local)
    controls = np.column_stack((offsets, target_ends, physical))
    send_slots = np.flatnonzero(home_guests.T) % home
    packed = torch.from_numpy(np.concatenate((controls.ravel(), send_slots)))
    virtual, send_ids = _render_ids(ids, order, packed, ranks, experts)

    weight_send = home_guests.sum(axis=0).tolist()
    receive_rows = None
    if routing is not None:
        remote = peer_placement.allocation.numpy()[home_begin:home_end]
        peer_slots = tuple(tuple(np.flatnonzero(remote[:, peer]).tolist()) if peer != rank else ()
                           for peer in range(ranks))
        receive_rows = routing.receive_rows(weight_send, tuple(send_slots.tolist()), peer_slots)
    return MegaMoeExecutionPlan(
        token_send=overlap[rank].sum(axis=0).tolist(),
        token_recv=overlap[:, :, rank].sum(axis=1).tolist(),
        weight_send=weight_send,
        weight_recv=guests[:, rank].reshape(ranks, home).sum(axis=1).tolist(),
        send_ids=send_ids,
        home_count=home,
        any_migration=placement.any_migration,
        send_slots=tuple(send_slots.tolist()),
        prepared=PreparedExpertInvocation(virtual.view_as(ids), torch.from_numpy(table), None),
        direct_gradient_receive_rows=receive_rows,
    )


def _compact_ep8_ids(ids, order, control, local_counts):
    """Expand at most 128 sorted segments without per-token peer comparisons."""
    rows = control[:272].reshape(16, 17)
    local = local_counts.numpy()
    starts = rows[:, 0] + local.cumsum() - local
    ends = np.clip(rows[:, 1:9] - starts[:, None], 0, local[:, None])
    repeats = np.diff(ends, axis=1, prepend=0).reshape(-1)
    packed = torch.from_numpy(np.concatenate((repeats, rows[:, 9:].reshape(-1), control[272:])))
    if ids.device.type != "cpu":
        packed = packed.pin_memory().to(ids.device, non_blocking=True)
    lengths, labels, send_ids = packed.split((128, 128, packed.numel() - 256))
    sorted_ids = torch.repeat_interleave(labels, lengths, output_size=order.numel())
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, sorted_ids.int())
    return virtual, send_ids


def _compile_ep8_route(packet, ids, order, local_counts=None):
    """Construct the same prepared invocation without a second placement pass."""
    control, table, splits, migration = packet
    if local_counts is None:
        virtual, send_ids = _render_ids(ids, order, torch.from_numpy(control), 8, 16)
    else:
        virtual, send_ids = _compact_ep8_ids(ids, order, control, local_counts)
    return MegaMoeExecutionPlan(
        token_send=splits[0], token_recv=splits[1], weight_send=splits[2], weight_recv=splits[3],
        send_ids=send_ids, home_count=2, any_migration=migration,
        send_slots=tuple(control[16 * 17:].tolist()),
        prepared=PreparedExpertInvocation(virtual.view_as(ids), torch.from_numpy(table), None),
    )


class MegaMoeExecution:
    """Own one upstream executor for a compatible MoonEP runtime group."""

    @staticmethod
    def bind_replica_planner(executor, device, nodes):
        """Load the optional device planner only for MegaMoE K64 placement."""
        from hyper_multicore.experimental import MoonEPDevicePlanner

        if getattr(executor, "readiness_planner", False):
            from hyper_multicore.experimental import MoonEPReadinessPlanner

            planner = MoonEPReadinessPlanner(executor.replica_capacity, executor.replica_cost_rows,
                                             executor.gradient_overlap_rows)
        else:
            planner = MoonEPDevicePlanner(replica_slots_per_rank=executor.replica_capacity)
        return planner.bind_device(
            ep_size=executor.ranks, num_experts=executor.experts, top_k=executor.top_k,
            hidden_size=executor.owner.config.hidden_size, token_bound=executor.device_route_token_bound,
            receive_factor=executor.device_route_receive_factor, device=device, rank_nodes=nodes,
        )

    def __init__(self, executor):
        self.guest_capacity = min(executor.replica_capacity, executor.experts - executor.home_count)
        config = executor.owner.config
        policy = getattr(executor, "placement_policy", "balanced")
        if policy in ("traffic", "selective") and not supports_traffic_policy():
            raise RuntimeError("Traffic-aware MoonEP needs the updated EP8 host compiler on every rank")
        capacity_options = {
            name: value for name, value in (
                ("initial_token_capacity", executor.initial_token_capacity),
                ("initial_receive_capacity", executor.initial_receive_capacity),
            ) if value is not None
        }
        mx = executor.precision == "mxfp8"
        receive_factor = executor.device_route_receive_factor if policy == "bounded" else 1.0
        if executor.device_route_token_bound is not None and (mx or policy == "bounded"):
            bound = executor.device_route_token_bound
            capacity_options.setdefault("initial_token_capacity", bound)
            # BF16 keeps exact routing but can reserve the same capacity
            # as fused MXFP8 to avoid growing the heap on the first route.
            rows = bound * executor.top_k
            if policy == "bounded":
                rows = math.ceil(rows * receive_factor / 128) * 128
            capacity_options.setdefault("initial_receive_capacity", rows)
        if mx or capacity_options:
            capacity_options["initial_capacity_factor"] = 1.0
        if mx:
            capacity_options.update(
                forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
                fuse_route_metadata=policy == "bounded", device_route_receive_factor=receive_factor,
                device_route_token_bound=executor.device_route_token_bound,
            )
        self.engine = MegaMoeExperts(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_experts=executor.ranks * (executor.home_count + self.guest_capacity),
            top_k=executor.top_k, ep_group=executor.group,
            precision=executor.precision,
            activation=SwiGLUParameters(clamp_limit=config.swiglu_limit or None),
            numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32", apply_probs_before_fc2=mx),
            tuning_options=MegaMoeTuningOptions(
                dispatch_mode="push", route_mode="bounded_device" if mx else "exact", **capacity_options,
            ),
            recompute_options=MegaMoeRecomputeOptions(permute=True) if mx else None,
        )

    @staticmethod
    def bind_physical_ids(placement: ReplicaPlan, ids, counts=None, rank=None, device_counts=None):
        """BF16 consumes explicit source quotas. MXFP8 fuses metadata into Push."""
        if counts is not None:
            if device_counts is None or device_counts.shape != counts.shape or device_counts.device != ids.device:
                raise ValueError("BF16 MoonEP requires matching host and device physical counts")
            ranks = len(placement.weight_send)
            by_peer = counts.reshape(ranks, ranks, -1).sum(2)
            # Reuse the HCCL admission readback. Each row describes one source,
            # except the last two fields which describe the destination.
            total = by_peer.sum(1)
            loads = counts.sum(0).reshape(ranks, -1)
            rows = np.zeros((ranks, 8), dtype=np.int64)
            rows[:, 1] = total // ids.shape[1]
            rows[:, 3] = total
            rows[:, 4] = counts.min(1)
            rows[:, 5] = counts.max(1)
            rows[:, 6] = loads.sum(1)
            rows[:, 7] = loads.min(1)
            return MegaMoeExecutionPlan(
                **vars(placement), token_send=by_peer[rank].tolist(), token_recv=by_peer[:, rank].tolist(),
                prepared=PreparedExpertInvocation(ids, device_counts, None, host_summary_rows=rows.tolist()),
            )
        return MegaMoeExecutionPlan(
            **vars(placement), token_send=[], token_recv=[], prepared=PreparedExpertInvocation(ids, None, None),
        )

    def validate_inputs(self, hidden, ids, scores, home, executor):
        """Check local inputs before the shared fixed-shape route vote."""
        local = executor.home_count
        width, inner = self.engine.hidden_size, self.engine.intermediate_size
        if (hidden.device.type != "npu" or hidden.dtype != torch.bfloat16 or hidden.shape[-1] != width
                or tuple(value.shape for value in home) != ((local, width, 2 * inner), (local, inner, width))
                or any(value.dtype != hidden.dtype or value.device != hidden.device for value in home)
                or ids.shape != scores.shape or ids.shape != (hidden.numel() // width, executor.top_k)
                or ids.dtype not in (torch.int32, torch.int64) or ids.device != hidden.device
                or scores.device != hidden.device or not scores.is_floating_point()):
            raise ValueError("Managed MegaMoE requires aligned BF16 NPU weights, tokens and top-k routing")

    def build_token_plan(
        self,
        executor: CollectiveExpertBinding,
        ids: torch.Tensor,
        gathered: torch.Tensor,
        work: torch.distributed.Work | None,
        error: Exception | None,
        *,
        hidden: torch.Tensor | None = None,
    ) -> MegaMoeExecutionPlan:
        """Admit the shared count vote and build the original MegaMoE route."""
        routing = getattr(executor.owner, "expert_gradient_forward_routing", None)
        backend = native_plan_for(ids.device, executor.ranks, executor.experts, self.guest_capacity)
        if backend is not None:
            order = (torch.argsort(ids.flatten().float(), stable=True) if error is None
                     else ids.new_empty(0, dtype=torch.long))
            if work is not None:
                work.wait()
            allocator, ub_bytes = backend
            return _compile_native_route(
                executor, ids, gathered, order, allocator, ub_bytes, self.guest_capacity, error, routing,
            )

        order = None
        early = None
        if work is not None:
            work.wait()
            snapshot = HostControl(gathered)
            if error is None:
                order = torch.argsort(ids.flatten().float(), stable=True)
                if getattr(executor, "early_prepare", False) and hidden is not None:
                    with torch.profiler.record_function("MoonEP.prepare_indexed_push"):
                        early = self.engine.prepare_indexed_push(hidden)
            host = snapshot.wait()
        else:
            host = gathered.cpu()
        peer_placement = None
        if routing is not None:
            host, peer_host = routing.split_forward_votes(host)
            _check_route_votes(peer_host[:, executor.experts:].tolist(), host[0, executor.experts:].tolist(), error)
            peer_placement = plan_host_placement(peer_host[:, :executor.experts], executor.replica_capacity)
        rows = host[:, executor.experts:].tolist()
        if not rows or any(row[-1] or row[:-1] != rows[0][:-1] for row in rows):
            raise RuntimeError(f"MoonEP route admission failed across the EP group: {rows}") from error
        if order is None:
            order = torch.argsort(ids.flatten().float(), stable=True)
        counts = host[:, :executor.experts]
        if routing is None and executor.precision == "mxfp8" and executor.replica_capacity == self.guest_capacity == 2:
            policy = getattr(executor, "placement_policy", "balanced")
            if policy == "balanced":
                packet = compile_host_ep8(counts, executor.rank, self.guest_capacity)
            else:
                limit = executor.device_route_token_bound * executor.top_k if policy == "selective" else 0
                packet = compile_host_ep8(counts, executor.rank, self.guest_capacity, receive_limit=limit)
            if packet is not None:
                local = counts[executor.rank] if getattr(executor, "compact_ids", False) else None
                if local is None:
                    result = _compile_ep8_route(packet, ids, order)
                else:
                    with torch.profiler.record_function("MoonEP.render_ep8"):
                        result = _compile_ep8_route(packet, ids, order, local)
                if early is not None:
                    result.prepared.forward_preparation = early
                return result
        placement = plan_host_placement(counts, executor.replica_capacity)
        return _compile_host_route(placement, ids, order, executor.rank, self.guest_capacity, routing, peer_placement)

    def run_forward(self, runtime, key, hidden, scores, weights):
        """Use the upstream forward and autograd without a second expert graph."""
        executor, plan = runtime.executions[key]
        if plan.prepared.weight_binding is None:
            plan.prepared.weight_binding = _ManagedWeights(runtime, key, executor.home_count)
        try:
            return self.engine(hidden, plan.prepared.virtual_ids, scores,
                               expert_weights=weights, prepared=plan.prepared)
        except BaseException:
            plan.prepared.weight_binding.fail()
            raise

    def close(self):
        """Release the upstream token workspace after all invocations retire."""
        self.engine.close()


class _ManagedWeights:
    """Per-invocation adapter from physical MegaMoE slots to HP owner gradients."""

    def __init__(self, runtime, key, home_experts):
        self._runtime = ref(runtime)
        self.key = key
        self.home_experts = home_experts
        self.backward = False

    def acquire(self, _owner_weights):
        """Wait for the existing W producer on the consuming native stream."""
        runtime = self._runtime()
        if self.backward and not is_replaying():
            executor, _ = runtime.executions[self.key]
            runtime.prepare_backward_weight_access(executor, self.key)
        lease = runtime.require_weight_lease(self.key)
        executor, _ = runtime.executions[self.key]
        if executor.precision == "mxfp8":
            backward = self.backward and not is_replaying()
            weights = runtime.acquire_expert_weight_views(self.key, backward=backward)
            self.device = weights[0].device
            return tuple(MXFP8ExpertWeightBinding(weight, tuple(weight.shape)).resolve(
                "backward" if backward else "forward",
            ) for weight in weights)
        weights = runtime.acquire_expert_weight_views(self.key)
        self.device = weights[0].device
        # Slots are allocated to configured capacity. Trailing guests have
        # empty groups and no native compute or G readers.
        width = runtime.megamoe.guest_capacity + self.home_experts
        return lease.slot.gate_up[:width], lease.slot.down[:width]

    def take_zeroed_grads(self):
        """Transfer the current lease's FP32 buffers after acquire joined W."""
        lease = self._runtime().require_weight_lease(self.key)
        gradients, lease.zeroed_grads = lease.zeroed_grads, None
        if gradients is not None:
            stream = torch.npu.current_stream(self.device)
            for tensor in gradients:
                tensor.record_stream(stream)
        return gradients

    def release(self):
        """Retire the read at the existing F/R/B lease boundary."""
        # Saved-tensor unpack can enter replay after begin_backward has fired.
        # The replay tape still owns the replay lease until the next consumer.
        if not is_replaying():
            self._runtime().release_expert_weight_lease(self.key)

    def finish_forward(self, requires_backward):
        """Handles inference and score-only graph termination before combine."""
        if not requires_backward:
            self._runtime().complete_expert_execution(self.key)

    def begin_backward(self):
        """Admit the true B before reading checkpoint saved tensors."""
        runtime = self._runtime()
        runtime.admit_backward(self.key)
        self.backward = True

    @torch.no_grad()
    def gradients(self, gradients, _owner_weights):
        """Publish MegaMoE gradients for the shared FSDP reduction hook."""
        runtime = self._runtime()
        executor, plan = runtime.executions[self.key]
        active = plan.active_experts
        gradients = tuple(value[:active] for value in gradients)
        owner = executor.gradient_owner
        if owner is None:
            weights = executor.read_weights()
            owner_gradients = return_home_gradients(*gradients, plan, executor.group)
            return tuple(value.to(weight.dtype) for value, weight in zip(owner_gradients, weights))

        state = executor.owner.hsdp_scheduler.hsdp_state
        dtype = runtime.require_weight_lease(self.key).home_dtype
        guest = tuple(value[self.home_experts:] for value in gradients)
        home = tuple(value[:self.home_experts] for value in gradients)
        if owner.uses_accumulated_grad(state):
            for target, (_, transposed), contribution in zip(
                owner.accumulation_buffers(state), owner._layouts(state), home
            ):
                target.add_(contribution.mT if transposed else contribution)
            home = None
        elif (getattr(executor, "defer_replica_gradients", False) and plan.any_migration
              and (getattr(executor, "weight_transport", None) == "peer"
                   or (getattr(executor, "precision", None) == "bf16"
                       and getattr(executor, "replica_planner", None) == "moonep"))):
            # Let MoonEP launch the reverse exchange before converting local rows.
            owner.publish_expert_gradients(home, guest, plan, home_dtype=dtype)
            return None, None
        else:
            home = tuple(value.to(dtype).contiguous() for value in home)
        owner.publish_expert_gradients(home, guest, plan)
        return None, None

    def finish_backward(self):
        """Retire true B before letting HP join the next already submitted home AG."""
        runtime = self._runtime()
        runtime.complete_expert_execution(self.key)
        runtime.prepare_next_weights_after_backward(self.key, self.device)

    def fail(self):
        """Poison the runtime after partially submitted native work."""
        runtime = self._runtime()
        runtime.policy.poisoned = True
        runtime.fsdp_prefetch_candidates.clear()
