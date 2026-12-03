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
"""Connect upstream BF16 MegaMoE to the HP-owned replica lifecycle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

import numpy as np
import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, PreparedExpertInvocation, SwiGLUParameters
from hyper_multicore.experimental import MegaMoeTuningOptions

from .checkpoint_replay import is_replaying
from .expert_parameters import launch_replica_gradients, return_home_gradients
from .fsdp import publish_parameter_gradient_delivery
from .routing.placement import RoutingPlacement, plan_host_placement
from .routing.plan import ExecutionPlan

if TYPE_CHECKING:
    from .runtime import CollectiveExpertBinding


@dataclass(frozen=True, kw_only=True)
class MegaMoeExecutionPlan(ExecutionPlan):
    """The shared W/G plan and the admitted physical MegaMoE layout."""

    prepared: PreparedExpertInvocation


def _compile_host_route(
    placement: RoutingPlacement,
    ids: torch.Tensor,
    order: torch.Tensor,
    rank: int,
    guest_capacity: int,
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
    if ids.device.type != "cpu":
        packed = packed.pin_memory().to(ids.device, non_blocking=True)
    controls_device, send_ids = packed.split((controls.size, send_slots.size))
    controls_device = controls_device.view(controls.shape)

    sorted_ids = ids.reshape(-1).index_select(0, order).long()
    source = controls_device.index_select(0, sorted_ids)
    ordinal = torch.arange(order.numel(), device=ids.device) + source[:, 0]
    peer = (ordinal[:, None] >= source[:, 1:ranks + 1]).sum(1)
    physical_ids = source[:, ranks + 1:].gather(1, peer[:, None]).squeeze(1)
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, physical_ids.int())

    metrics = tuple(placement.status.tolist()[:6])
    return MegaMoeExecutionPlan(
        token_send=overlap[rank].sum(axis=0).tolist(),
        token_recv=overlap[:, :, rank].sum(axis=1).tolist(),
        weight_send=home_guests.sum(axis=0).tolist(),
        weight_recv=guests[:, rank].reshape(ranks, home).sum(axis=1).tolist(),
        send_ids=send_ids,
        home_count=home,
        any_migration=bool(metrics[3]),
        metrics=metrics,
        send_slots=tuple(send_slots.tolist()),
        planner_fallback=placement.fallback,
        prepared=PreparedExpertInvocation(virtual.view_as(ids), torch.from_numpy(table), None),
    )


class MegaMoeExecution:
    """Own one upstream executor for a compatible MoonEP runtime group."""

    def __init__(self, executor):
        self.guest_capacity = min(executor.replica_capacity, executor.experts - executor.home_count)
        config = executor.owner.config
        self.engine = MegaMoeExperts(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            num_experts=executor.ranks * (executor.home_count + self.guest_capacity),
            top_k=executor.top_k, ep_group=executor.group,
            activation=SwiGLUParameters(clamp_limit=config.swiglu_limit or None),
            numerics_options=MegaMoeNumericsOptions(
                partial_weight_grad_dtype="float32" if executor.gradient_accumulation_fusion is not False else "native",
            ),
            tuning_options=MegaMoeTuningOptions(dispatch_mode="push"),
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
        counts: torch.Tensor,
        order: torch.Tensor,
    ) -> MegaMoeExecutionPlan:
        """Compile shared W/G geometry and lower the same allocation to MegaMoE slots."""
        placement = plan_host_placement(counts, executor.replica_capacity)
        return _compile_host_route(placement, ids, order, executor.rank, self.guest_capacity)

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

    def external_memory_bytes(self):
        """Report the symmetric heap used by the shared upstream executor."""
        return self.engine.external_memory_bytes()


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
        with torch.profiler.record_function("moonep::megamoe::weight_acquire"):
            weights = runtime.acquire_expert_weight_views(self.key)
        self.device = weights[0].device
        # Slots are allocated to configured capacity. Trailing guests have
        # empty groups and no native compute or G readers.
        width = runtime.megamoe.guest_capacity + self.home_experts
        return lease.slot.gate_up[:width], lease.slot.down[:width]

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
        """Submit guest G and publish home contributions at the fused producer boundary."""
        runtime = self._runtime()
        executor, plan = runtime.executions[self.key]
        active = plan.active_experts
        gradients = tuple(value[:active] for value in gradients)
        owner = executor.gradient_owner
        if owner is None:
            weights = executor.read_weights()
            native_dtype = tuple(value.to(weight.dtype) for value, weight in zip(gradients, weights))
            return return_home_gradients(*native_dtype, plan, executor.gradient_group)

        state = executor.owner.hsdp_scheduler.hsdp_state
        dtype = runtime.require_weight_lease(self.key).gate_up.dtype
        guest = tuple(value[self.home_experts:].to(dtype) for value in gradients)
        stream = runtime.resources.gradient_stream(executor, self.device) if plan.any_migration else None
        packet = launch_replica_gradients(*guest, plan, executor.gradient_group, stream)
        if packet is not None:
            runtime.statistics["gradient_exchanges"] += 1
        home = tuple(value[:self.home_experts] for value in gradients)
        if owner.uses_accumulated_grad(state):
            for target, (_, transposed), contribution in zip(
                owner.accumulation_buffers(state), owner._layouts(state), home
            ):
                target.add_(contribution.mT if transposed else contribution)
            runtime.statistics["home_wgrad_add_calls"] += 2
            home = None
        else:
            home = tuple(value.to(dtype).contiguous() for value in home)
        return publish_parameter_gradient_delivery(executor, home, packet)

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
