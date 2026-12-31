# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Vocabulary-parallel output projection for independently owned DP and CP tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput
from hyper_parallel.components.losses.vp_head import vp_head_loss
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.vocab_parallel import VocabPartition


def _head_layout(**_: Any) -> ModuleShardingSpec:
    """Keep the token layout local and let the head own the VP exchanges."""
    return ModuleShardingSpec(params={"weight": {"vp": Shard(0)}}, in_src={}, in_dst={}, is_boundary=False)


def _validate_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Check the final user-overridable layout before binding any collectives."""
    size = context.axis_sizes.get("vp", 1)
    if context.axis_sizes["tp"] != 1 or context.loss_parallel or size < 2:
        raise ValueError("vp_lm_head requires vp_size > 1, tp_size=1 and loss_parallel=false")
    if module.out_features % size:
        raise ValueError(f"vp_lm_head requires vocabulary size {module.out_features} divisible by vp_size={size}")
    placement = sharding.params.get("weight", {})
    if (set(sharding.params) != {"weight"} or placement.get("vp") != Shard(0) or sharding.is_boundary
            or any(not value.is_replicate() for axis, value in placement.items() if axis != "vp")):
        raise ValueError("vp_lm_head requires VP Shard(0) without an activation redistribution boundary")


class VocabParallelLMHead(nn.Linear):
    """Keep a standard LM head checkpoint key and borrow the job's vocabulary mesh."""

    supports_chunked_cross_entropy = True

    def __init__(self, in_features: int, out_features: int, *, context: Mapping[str, Any]) -> None:
        """Construct a bias-free projection before physical partitioning."""
        super().__init__(in_features, out_features, bias=False)
        self.vp_backend = context["vp_lm_head"]
        self.partition: VocabPartition | None = None

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare VP row ownership independently of the dense activation layout."""
        return ParallelModuleSpec(
            "vp_lm_head", "mesh", {"forward": ("hidden_states", "targets")},
            options={"parameter_axes": {"weight": "vp"}}, validate=_validate_layout,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Bind the existing VP group while VDP storage stays managed by FSDP.

        Args:
            binding: Job-owned mesh binding supplied by the distributed planner.
        """
        mesh = binding.mesh_binding.mesh_context
        self.partition = VocabPartition.from_mesh(mesh, self.out_features, self.out_features)

    def forward(
        self, hidden_states: torch.Tensor, *, targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None, chunk_size: int = 1024, ignore_index: int = -100,
    ) -> ChunkedCausalLMOutput:
        """Compute the selected projection and loss over the distributed vocabulary.

        Args:
            hidden_states: Source-local activations with a full hidden dimension.
            targets: Aligned global vocabulary indices, pre-shifted before CP slicing.
            loss_mask: Optional supervision mask aligned with the targets.
            chunk_size: Native projection row budget across all VP sources.
            ignore_index: Label excluded from supervision and the valid count.

        Returns:
            This source rank's loss sum and valid count for Trainer aggregation.
        """
        if targets is None:
            raise ValueError("vp_lm_head requires aligned targets and does not expose inference logits")
        if self.partition is None:
            raise RuntimeError("vp_lm_head requires a bound vocabulary partition")
        if loss_mask is not None:
            if loss_mask.shape != targets.shape:
                raise ValueError("loss_mask and targets must have identical shapes")
            targets = targets.masked_fill(~loss_mask.bool(), ignore_index)
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        loss = vp_head_loss(
            hidden_states, weight, targets, self.partition, chunk_size=chunk_size,
            ignore_index=ignore_index, backend=self.vp_backend,
        )
        return ChunkedCausalLMOutput(loss_sum=loss, valid_token_count=targets.ne(ignore_index).sum())


def build_vp_lm_head(
    in_features: int, out_features: int, *, context: Mapping[str, Any], weight: nn.Parameter | None = None,
) -> nn.Module:
    """Build the independently sharded head for a model that passes aligned targets.

    Args:
        in_features: Hidden width of the backbone.
        out_features: Global vocabulary size before VP and VDP partitioning.
        context: Model build context containing the explicitly selected VP backend.
        weight: Existing output parameter to reuse without allocating a second vocabulary matrix.

    Returns:
        A projection with a registered row layout and controlled communication binding.
    """
    kwargs = {"in_features": in_features, "out_features": out_features, "context": context}
    if weight is None:
        return build_family(build_vp_lm_head, **kwargs)
    if weight.shape != (out_features, in_features):
        raise ValueError("VP source weight must have shape [vocabulary, hidden]")
    # Keep the parameter out of the persistent family request. Otherwise it
    # holds the unsharded source even after the planner localizes the weight.
    with torch.device("meta"):
        head = build_family(build_vp_lm_head, **kwargs)
    head.weight = weight
    return head


register_module_family(ModuleFamily(
    name="vp_lm_head", baseline=build_vp_lm_head,
    variants={"vp": "hyper_parallel.components.modules.common.vp_lm_head.VocabParallelLMHead"},
    default_variant="vp", sharding=_head_layout,
))
