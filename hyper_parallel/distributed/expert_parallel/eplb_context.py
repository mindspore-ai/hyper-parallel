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
"""Step-boundary expert relocation over borrowed EP resources."""

from __future__ import annotations

import logging
from typing import Any
from weakref import ref

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn

from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.activation_memory import get_recompute_state
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.expert_parallel.eplb_planner import (
    expert_relocation_greedy, validate_relocation_options,
)

logger = logging.getLogger(__name__)


def expert_relocation_options(module: nn.Module) -> dict:
    """Read optional runtime arguments without selecting another expert family member.

    Args:
        module: Ordinary EP family member with construction metadata.
    """
    info = get_family_build_info(module)
    options = info.resolved.arguments if info is not None else {}
    if not (options.get("enable_expert_relocation") or options.get("print_expert_load")):
        return {}
    return {name: options[name] for name in (
        "enable_expert_relocation", "print_expert_load",
        "expert_relocation_initial_iteration", "expert_relocation_freq",
    )}


class _ObserveRoutes(torch.autograd.Function):
    """Count trained invocations once and keep empty ranks in checkpoint replay."""

    @staticmethod
    def forward(ctx: Any, output: Tensor, counts: Tensor, context: Any, observe: bool) -> Tensor:
        """Retain an observation sentinel without changing expert outputs.

        Args:
            ctx: Autograd invocation context.
            output: Ordinary EP output.
            counts: Logical expert histogram.
            context: Job-owned relocation context.
            observe: Whether this graph contributes a new observation.
        """
        # The sentinel forces empty ranks to replay before EP backward collectives.
        ctx.save_for_backward(counts)
        ctx.context, ctx.observe = context, observe
        if observe:
            context.pending_forwards += 1
        return output

    @staticmethod
    def backward(ctx: Any, gradient: Tensor) -> tuple[Tensor, None, None, None]:
        """Record routes after replay and continue the ordinary expert backward.

        Args:
            ctx: Saved observation context.
            gradient: Upstream output gradient.
        """
        counts, = ctx.saved_tensors
        if ctx.observe:
            ctx.context.num_tokens_per_expert.add_(counts)
            ctx.context.pending_forwards -= 1
        return gradient, None, None, None


class EPLBContext(EPContext):
    """Keep logical routing stable while physical expert slots are periodically rearranged."""

    def __init__(
        self, mesh: Any, *, num_experts: int, overlap_shared_expert: bool = True,
        enable_expert_relocation: bool = True, expert_relocation_initial_iteration: int = 20,
        expert_relocation_freq: int = 50, print_expert_load: bool = False,
    ) -> None:
        """Borrow existing EP resources without allocating expert or optimizer storage."""
        super().__init__(mesh, num_experts=num_experts, overlap_shared_expert=overlap_shared_expert)
        if not isinstance(enable_expert_relocation, bool) or not isinstance(print_expert_load, bool):
            raise ValueError("enable_expert_relocation and print_expert_load must be bool")
        validate_relocation_options(expert_relocation_initial_iteration, expert_relocation_freq)
        self.enable_expert_relocation = enable_expert_relocation
        self.expert_relocation_initial_iteration = expert_relocation_initial_iteration
        self.expert_relocation_freq = expert_relocation_freq
        self.print_expert_load = print_expert_load
        self._owner = None
        self.replica_group = None
        self.expert_mapping: Tensor | None = None
        self.num_tokens_per_expert: Tensor | None = None
        self.expert_load_history: Tensor | None = None
        self.expert_load_history_cnt = 0
        self.pending_forwards = 0
        self.relocated = False

    def bind_experts(self, module: nn.Module, binding: Any) -> None:
        """Borrow expert replica resources and guard standalone serialization.

        Args:
            module: Bound ordinary EP member owning canonical expert parameters.
            binding: Existing job-owned expert mesh binding.
        """
        if self._owner is not None:
            if self._owner() is not module:
                raise ValueError("expert relocation context already has a different owner")
            return
        expert_mesh = binding.mesh_binding.mesh_context.fsdp_moe_mesh if binding.mesh_binding is not None else None
        if expert_mesh is not None:
            if self.enable_expert_relocation and expert_mesh["edp_shard"].size() > 1:
                raise ValueError("expert relocation requires edp_shard_size=1")
            if "edp_replicate" in tuple(expert_mesh.mesh_dim_names):
                self.replica_group = expert_mesh["edp_replicate"].get_group()
        self._owner = ref(module)
        module.register_state_dict_pre_hook(self._require_canonical_state)
        module.register_load_state_dict_pre_hook(self._require_canonical_state)

    def _require_canonical_state(self, *_args) -> None:
        """Prevent physical-order weights from being saved with logical checkpoint metadata."""
        if self.pending_forwards:
            raise ValueError("finish expert backward before saving or loading expert weights")
        if self.relocated:
            raise ValueError("restore_expert_placement() before saving or loading relocated experts")

    def prepare_routes(self, ids: Tensor) -> tuple[Tensor, tuple[Tensor, bool]]:
        """Map before source permutation and retain invocation-local observation metadata.

        Args:
            ids: Validated logical expert IDs.
        """
        state = get_recompute_state()
        observed_forward = state.get_resource((self, "route_observation"), torch.is_grad_enabled) if state else False
        observe = state is None or not state.is_recomputing or not observed_forward
        return self.map_experts(ids), (ids, observe)

    def observe_output(self, output: Tensor, observation: tuple[Tensor, bool], *, training: bool) -> Tensor:
        """Attach route observation after the existing EP computation.

        Args:
            output: Expert output in source token order.
            observation: Logical IDs and observation flag for this invocation.
            training: Whether the expert member is training.
        """
        if training and output.requires_grad:
            ids, observe = observation
            ids = ids.reshape(-1).long()
            counts = ids.new_zeros(self.num_experts).scatter_add_(0, ids, torch.ones_like(ids))
            return _ObserveRoutes.apply(output, counts, self, observe)
        return output

    def map_experts(self, ids: Tensor) -> Tensor:
        """Map logical expert IDs onto the current physical slots.

        Args:
            ids: Validated logical expert IDs on the activation device.

        Returns:
            Physical expert IDs with the same shape.
        """
        if self.expert_mapping is None:
            self.expert_mapping = torch.arange(self.num_experts, device=ids.device)
            self.num_tokens_per_expert = torch.zeros(self.num_experts, device=ids.device, dtype=torch.int64)
            self.expert_load_history = torch.zeros(self.num_experts, device=ids.device, dtype=torch.float64)
        if self.expert_mapping.device != ids.device:
            raise ValueError("move/materialize the model before starting expert relocation")
        return self.expert_mapping.index_select(0, ids.long().reshape(-1)).reshape_as(ids)

    def validate_collectively(self, error: str | None, signature: Any) -> None:
        """Make validation failures uniform before any rank changes weights or mappings.

        Args:
            error: Local validation failure, or None.
            signature: Comparable metadata that must agree across EP and expert replicas.
        """
        reports = [(error, signature)]
        groups = [self.mesh.get_group()]
        if self.replica_group is not None:
            groups.append(self.replica_group)
        for group in groups:
            gathered = [None] * dist.get_world_size(group)
            dist.all_gather_object(gathered, reports, group=group)
            reports = [report for rank_reports in gathered for report in rank_reports]
        failures = [message for message, _ in reports if message]
        if failures:
            raise ValueError("Expert relocation validation failed: " + "; ".join(sorted(set(failures))))
        if any(value != reports[0][1] for _, value in reports):
            raise ValueError("Expert relocation requires matching layouts, optimizer state and step metadata")

    @torch.no_grad()
    def update_expert_load_history(self) -> None:
        """Accumulate one optimizer step of completed backward routes into the history mean."""
        counts = self.num_tokens_per_expert.clone()
        dist.all_reduce(counts, group=self.mesh.get_group())
        replicas = 1
        if self.replica_group is not None:
            dist.all_reduce(counts, group=self.replica_group)
            replicas = dist.get_world_size(self.replica_group)
        self.expert_load_history_cnt += 1
        self.expert_load_history.add_(
            (counts.to(self.expert_load_history.dtype) / replicas - self.expert_load_history)
            / self.expert_load_history_cnt,
        )
        self.num_tokens_per_expert.zero_()

    def planned_order(self) -> np.ndarray:
        """Return a greedy new physical-slot order from logical load history."""
        return expert_relocation_greedy(self.expert_load_history.cpu().numpy(), self.mesh.size())

    @torch.no_grad()
    def relocate(self, tensors: list[Tensor], order: np.ndarray) -> None:
        """Stage every received weight/state tensor before committing the new layout.

        Args:
            tensors: Validated full local expert rows, including the optimizer's matching state.
            order: Logical expert IDs in desired global physical-slot order.
        """
        mapping = self.expert_mapping.cpu().numpy()
        old_slots = mapping[order].reshape(self.mesh.size(), self.local_experts)
        if np.array_equal(old_slots.ravel(), np.arange(self.num_experts)):
            return
        owners = old_slots // self.local_experts
        send_counts = (owners == self.rank).sum(axis=1).tolist()
        recv_counts = np.bincount(owners[self.rank], minlength=self.mesh.size()).tolist()
        indices = torch.from_numpy(old_slots[owners == self.rank] % self.local_experts).to(tensors[0].device)
        inverse = torch.from_numpy(np.argsort(np.argsort(owners[self.rank], kind="stable"))).to(tensors[0].device)
        received = []
        for tensor in tensors:
            packet = tensor.index_select(0, indices).contiguous()
            output = torch.empty_like(tensor, memory_format=torch.contiguous_format)
            dist.all_to_all_single(output, packet, recv_counts, send_counts, group=self.mesh.get_group())
            received.append(output.index_select(0, inverse))
        for tensor, output in zip(tensors, received):
            tensor.copy_(output)
        updated = np.argsort(order)
        self.expert_mapping.copy_(torch.from_numpy(updated).to(self.expert_mapping.device))
        self.relocated = not np.array_equal(updated, np.arange(self.num_experts))

    @torch.no_grad()
    def reset_expert_load(self) -> None:
        """Start a new observation window after a relocation attempt or restoration."""
        self.num_tokens_per_expert.zero_()
        self.expert_load_history.zero_()
        self.expert_load_history_cnt = 0

    def log_expert_load(self, step: int) -> None:
        """Report current physical rank loads from logical history.

        Args:
            step: Completed optimizer step number.
        """
        if self.rank == 0:
            order = self.expert_mapping.argsort()
            loads = self.expert_load_history[order].reshape(self.mesh.size(), -1).sum(1).cpu().tolist()
            logger.info("expert load at step %s: %s", step, loads)
