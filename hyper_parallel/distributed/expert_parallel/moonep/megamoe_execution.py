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

from dataclasses import dataclass, fields
from weakref import ref

import torch

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, PreparedExpertInvocation, SwiGLUParameters
from hyper_multicore.experimental import MegaMoeTuningOptions

from .checkpoint_replay import is_replaying
from .expert_parameters import launch_replica_gradients, return_home_gradients
from .fsdp import publish_parameter_gradient_delivery
from .routing.placement import plan_host_placement
from .routing.plan import ExecutionPlan, compile_plan_from_host_tables


@dataclass(frozen=True, kw_only=True)
class MegaMoeExecutionPlan(ExecutionPlan):
    """The shared W/G plan and the admitted physical MegaMoE layout."""

    prepared: PreparedExpertInvocation


def lower_virtual_route(counts, allocation, ids, order, rank, guest_capacity):
    """Map stable logical choices onto home slots followed by sorted guest slots."""
    ranks, experts = counts.shape
    home = experts // ranks
    width = home + guest_capacity
    logical = torch.arange(experts)
    owners = logical // home
    slots = torch.full((experts, ranks), -1, dtype=torch.int32)
    slots[logical, owners] = (logical % home).int()
    for peer in range(ranks):
        guests = logical[(owners != peer) & (allocation[:, peer] > 0)]
        if guests.numel() > guest_capacity:
            raise ValueError("MoonEP placement exceeds the MegaMoE physical replica capacity")
        slots[guests, peer] = torch.arange(home, home + guests.numel(), dtype=torch.int32)

    table = torch.zeros((ranks, ranks * width), dtype=torch.int32)
    source_end = counts.cumsum(0)
    target_end = allocation.cumsum(1)
    for peer in range(ranks):
        active = slots[:, peer] >= 0
        columns = peer * width + slots[active, peer].long()
        end = torch.minimum(source_end[:, active], target_end[active, peer])
        begin = torch.maximum(source_end[:, active] - counts[:, active],
                              target_end[active, peer] - allocation[active, peer])
        table[:, columns] = (end - begin).clamp_min(0).int()

    source_offsets = source_end[rank] - counts[rank] - (counts[rank].cumsum(0) - counts[rank])
    controls = torch.cat((source_offsets[:, None], target_end, slots), dim=1)
    if ids.device.type != "cpu":
        controls = controls.pin_memory().to(ids.device, non_blocking=True)
    sorted_ids = ids.reshape(-1).index_select(0, order).long()
    source = controls.index_select(0, sorted_ids)
    ordinal = torch.arange(order.numel(), device=ids.device) + source[:, 0]
    peer = (ordinal[:, None] >= source[:, 1:ranks + 1]).sum(1)
    row_slots = source[:, ranks + 1:].gather(1, peer[:, None]).squeeze(1)
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, (peer * width + row_slots).int())
    return virtual.view_as(ids), table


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

    def build_token_plan(self, executor, ids, *, admit_counts):
        """Compile shared W/G geometry and lower the same allocation to MegaMoE slots."""
        counts, order, _ = admit_counts()
        placement = plan_host_placement(counts, executor.replica_capacity)
        allocation = placement.allocation
        virtual, table = lower_virtual_route(counts, allocation, ids, order, executor.rank, self.guest_capacity)
        plan = compile_plan_from_host_tables(
            counts, allocation, ids.device, executor.rank, replica_capacity=executor.replica_capacity,
            planner_fallback=placement.fallback,
        )
        return MegaMoeExecutionPlan(
            **{field.name: getattr(plan, field.name) for field in fields(plan)},
            prepared=PreparedExpertInvocation(virtual, table, None),
        )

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
        active = len(plan.group_counts)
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
