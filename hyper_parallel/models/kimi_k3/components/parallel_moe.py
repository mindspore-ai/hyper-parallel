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
"""Independent Kimi expert ownership and TP/EP transport on borrowed job meshes."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist
from torch.nn import functional as F

from hyper_parallel.components.modules.linear.linear import FP32OutputLinear
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed._builder.precompiled_boundary import PrecompiledBoundary
from hyper_parallel.distributed._builder.tp_collective_lowering import create_tp_collective_lowerer
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


class _CopyToTP(torch.autograd.Function):
    """Replicate an input in forward; sum independent column-shard adjoints."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        return value.view_as(value)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        result = gradient.contiguous().clone()
        dist.all_reduce(result, group=ctx.group)
        return result, None


class _ReduceFromTP(torch.autograd.Function):
    """Sum row-shard outputs; each shard receives the complete output adjoint."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, group: Any) -> torch.Tensor:
        del ctx
        result = value.contiguous().clone()
        dist.all_reduce(result, group=group)
        return result

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        del ctx
        return gradient, None


class _GatherTokens(torch.autograd.Function):
    """Reconstruct TP-replicated tokens without summing duplicate loss adjoints."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        parts = [torch.empty_like(value) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, value.contiguous(), group=group)
        return torch.cat(parts, dim=0)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        return gradient.chunk(dist.get_world_size(ctx.group), dim=0)[dist.get_rank(ctx.group)].contiguous(), None


class _SplitTokens(torch.autograd.Function):
    """Give EP distinct TP-local tokens and reconstruct the replicated input adjoint."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        return value.chunk(dist.get_world_size(group), dim=0)[dist.get_rank(group)].contiguous()

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        parts = [torch.empty_like(gradient) for _ in range(dist.get_world_size(ctx.group))]
        dist.all_gather(parts, gradient.contiguous(), group=ctx.group)
        return torch.cat(parts, dim=0), None


def latent_moe_sharding(*, module: Any, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Place whole experts on EP and shard intermediate dimensions for TP-only experts."""
    del module_fqn, member
    axes = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    ep_size = context.axis_sizes["ep"]
    params = {}
    for name, _ in module.named_parameters():
        placements = dict(axes)
        expert = name.startswith("experts.")
        if expert and ep_size > 1:
            placements = {"ep": Shard(0)}
        elif context.axis_sizes["tp"] > 1 and (expert or name.startswith("shared_experts.")):
            placements["tp"] = Shard(1 if name.endswith(("w2.weight", "down_proj.weight")) else 0)
        params[name] = placements
    tokens = dict(axes)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if context.sequence_parallel and context.axis_sizes["tp"] > 1:
        tokens["tp"] = Shard(1)
    # Packed metadata carries the full CP-local mask, even with SP enabled.
    mask = dict(tokens)
    if "tp" in mask:
        mask["tp"] = Replicate()
    return ModuleShardingSpec(
        params=params,
        in_src={"hidden_states": dict(tokens), "padding_mask_T": mask},
        in_dst={"hidden_states": dict(tokens), "padding_mask_T": dict(mask)},
        out_src={"output": dict(tokens)}, out_dst={"output": dict(tokens)}, is_boundary=True,
    )


def validate_latent_moe_layout(*, module: Any, sharding: Any, context: Any) -> None:
    """Reject overrides that disagree with the actual independent-expert algorithm."""
    expected = latent_moe_sharding(module=module, module_fqn="", member=None, context=context)
    # The generic TP boundary validator expects one tensor input; compare the
    # optional padding mask separately so QB token ownership cannot be changed.
    for field in ("in_src", "in_dst"):
        if getattr(sharding, field).get("padding_mask_T") != getattr(expected, field).get("padding_mask_T"):
            raise ValueError("Kimi QB padding mask must follow the local CP tokens")
    actual_tokens = replace(sharding, in_src={"hidden_states": sharding.in_src["hidden_states"]},
                            in_dst={"hidden_states": sharding.in_dst["hidden_states"]})
    expected_tokens = replace(expected, in_src={"hidden_states": expected.in_src["hidden_states"]},
                              in_dst={"hidden_states": expected.in_dst["hidden_states"]})
    validate_tp_boundary(actual_tokens, expected_tokens, name="Kimi latent MoE")


class KimiMoEParallel:
    """Transport mixin; routing and latent reduction remain in the mathematical module."""

    # The mathematical owner supplies these children and dimensions.
    num_experts: int
    top_k: int
    moe_hidden_size: int
    config: Any
    experts: torch.nn.Module
    shared_experts: torch.nn.Module

    def initialize_parallel(self, context: Any) -> None:
        """Retain logical sizes without allocating process groups or changing parameters."""
        facts = context or {}
        self.tp_size = facts.get("tp_size", 1)
        self.cp_size = facts.get("cp_size", 1)
        self.ep_size = facts.get("ep_size", 1)
        self.sequence_parallel = False
        self.tp_group = None
        self.tp_rank = 0
        self.shared_sp_boundary = None
        self.ep_context = None
        self.quantile_process_groups = ()
        self.parallel_bound = False

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Bind existing mesh resources through the standard family runtime."""
        return ParallelModuleSpec(
            "kimi.independent_latent_moe", "ep" if self.ep_size > 1 else "mesh",
            options={
                "num_experts": self.num_experts,
                "moonep": getattr(self.config, "moonep", False),
                "moonep_replica_capacity": getattr(self.config, "moonep_replica_capacity", None),
                "overlap_shared_expert": False,
            },
            stages={"routed_experts": ("flat", "indices", "weights")},
            validate=validate_latent_moe_layout,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow TP and EP transports; aggregate QB only over distinct dense-token ranks."""
        if self.parallel_bound:
            raise ValueError("Kimi latent MoE already has a parallel binding")
        mesh_context = binding.mesh_binding.mesh_context
        mesh = mesh_context.device_mesh
        self.sequence_parallel = self.tp_size > 1 and mesh_context.sequence_parallel
        if self.tp_size > 1:
            tp_mesh = binding.mesh_binding.axis_mesh("tp")
            self.tp_group = tp_mesh.get_group()
            self.tp_rank = tp_mesh.get_local_rank()
            if self.sequence_parallel and self.config.num_shared_experts is not None:
                down = self.shared_experts.get_submodule(self.shared_experts.projection_names[2])
                shared_spec = ModuleShardingSpec(
                    in_src={"hidden_states": {"tp": Shard(1)}},
                    in_dst={"hidden_states": {"tp": Replicate()}},
                    out_src={"output": {"tp": Partial()}},
                    out_dst={"output": {"tp": Shard(1)}},
                    output_dtype=torch.bfloat16 if isinstance(down, FP32OutputLinear) else None,
                )
                self.shared_sp_boundary = PrecompiledBoundary(
                    shared_spec, tp_mesh, ("tp",),
                    op_lowerer=create_tp_collective_lowerer(tp_mesh, ("tp",)),
                )
        if self.ep_size > 1:
            if binding.ep_context is None or binding.ep_context.num_experts != self.num_experts:
                raise ValueError("K3 requires an EP context matching its global expert count")
            self.ep_context = binding.ep_context
        # TP owns distinct observations only when its activations are sequence-sharded.
        self.quantile_process_groups = tuple(
            mesh[axis].get_group() for axis in mesh.mesh_dim_names
            if axis != "pp" and (axis != "tp" or self.sequence_parallel) and mesh[axis].size() > 1
        )
        self.parallel_bound = True

    def routed_experts(self, flat: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Route ordered slots to owners and return weighted tokens in the original order."""
        if max(self.tp_size, self.cp_size, self.ep_size) > 1 and not self.parallel_bound:
            raise RuntimeError("Parallel Kimi latent MoE requires mesh binding before forward")
        token_count = flat.shape[0]
        # EP consumes the local SP slice directly; without SP the TP input is replicated.
        split_for_ep = self.ep_size > 1 and self.tp_size > 1 and not self.sequence_parallel
        gather_for_expert_tp = self.sequence_parallel and self.ep_size == 1
        if split_for_ep:
            padding = (-token_count) % self.tp_size
            flat = F.pad(flat, (0, 0, 0, padding))
            weights = F.pad(weights, (0, 0, 0, padding))
            indices = F.pad(indices, (0, 0, 0, padding))
            flat, weights = _SplitTokens.apply(flat, self.tp_group), _SplitTokens.apply(weights, self.tp_group)
            indices = indices.chunk(self.tp_size, dim=0)[dist.get_rank(self.tp_group)].contiguous()
        elif gather_for_expert_tp:
            flat = differentiable_all_gather_concat(flat, self.tp_group, self.tp_size, 0)
            indices = _GatherTokens.apply(indices, self.tp_group)
        elif self.ep_size == 1 and self.tp_size > 1:
            flat = _CopyToTP.apply(flat, self.tp_group)
        order = indices.reshape(-1).argsort(stable=True)
        hidden = flat[order // self.top_k]
        if isinstance(self.ep_context, MoonEPContext):
            plan = self.ep_context.plan(indices.reshape(-1)[order])
            hidden, counts, _, inverse = self.ep_context.dispatch(hidden, plan=plan)
            # Exchange weights inside the experts' FSDP forward, after unsharding.
            packed = self.experts(hidden, counts, self.ep_context, plan)
            packed = self.ep_context.combine(packed, plan, inverse)
        elif self.ep_context is not None:
            hidden, counts, _, send, receive, inverse = self.ep_context.dispatch(hidden, indices.reshape(-1)[order])
            packed = self.experts(hidden, counts)
            packed = self.ep_context.combine(packed, send, receive, inverse)
        else:
            counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts).cpu().tolist()
            packed = self.experts(hidden, counts)
            if self.tp_size > 1:
                packed = _ReduceFromTP.apply(packed, self.tp_group)
        restored = torch.empty_like(packed).index_copy(0, order, packed).view(*indices.shape, -1)
        if gather_for_expert_tp:
            # Routing weights belong to the original sequence owner.
            restored = _SplitTokens.apply(restored, self.tp_group)
        routed = (restored.to(weights.dtype) * weights.unsqueeze(-1)).sum(1).to(packed.dtype)
        if split_for_ep:
            routed = _GatherTokens.apply(routed, self.tp_group)[:token_count]
        return routed

    def shared_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the shared branch with column-input and row-output TP adjoints."""
        if self.shared_sp_boundary is not None:
            _, inputs = self.shared_sp_boundary.redistribute_inputs((), {"hidden_states": hidden_states})
            return self.shared_sp_boundary.redistribute_outputs(self.shared_experts(inputs["hidden_states"]))
        if self.tp_size > 1:
            hidden_states = _CopyToTP.apply(hidden_states, self.tp_group)
        result = self.shared_experts(hidden_states)
        return _ReduceFromTP.apply(result, self.tp_group) if self.tp_size > 1 else result
