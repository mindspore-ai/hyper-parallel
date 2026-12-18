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
"""Kimi K3 spatial patch projection from grouped visual tokens to the language width."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


def replicated_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Replicate a visual module whose input tokens remain owned by the multimodal model."""
    del module_fqn, member
    placements = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    return ModuleShardingSpec(
        params={name: dict(placements) for name, _ in module.named_parameters()},
        in_src={},
        in_dst={},
        out_src=None,
        out_dst=None,
        is_boundary=True,
    )


class SpatialPatchProjectionModule(nn.Module):
    """Project spatially grouped patches with exact GELU followed by RMSNorm."""

    def __init__(self, *, config: Any) -> None:
        """Allocate the post-normalized PatchMergerV2 projections."""
        super().__init__()
        vision = getattr(config, "vision_config", config)
        if vision.mm_projector_type != "patchmergerv2":
            raise ValueError(f"Unsupported spatial patch projector {vision.mm_projector_type!r}")
        self.hidden_size = vision.mm_hidden_size * math.prod(vision.merge_kernel_size)
        width = vision.text_hidden_size if hasattr(vision, "text_hidden_size") else vision.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size, bias=False),
            nn.GELU(),
            nn.Linear(self.hidden_size, width, bias=False),
        )
        self.post_norm = nn.RMSNorm(width, eps=vision.projector_ln_eps)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize replicated weights after materialization."""
        for child in self.proj:
            if isinstance(child, nn.Linear):
                # Torch trunc_normal_ reduces its rejection mask on the local replica.
                weight = child.weight.to_local() if isinstance(child.weight, DTensor) else child.weight
                nn.init.trunc_normal_(weight, std=math.sqrt(2 / child.in_features))
        nn.init.ones_(self.post_norm.weight)

    @staticmethod
    def make_transforms() -> list:
        """Keep the original projection and normalization keys."""
        return []

    def forward(self, hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Project all media in a single batch and restore each clip's token boundaries."""
        lengths = [item.shape[0] for item in hidden_states]
        packed = torch.cat([item.flatten(1) for item in hidden_states])
        return self.post_norm(self.proj(packed)).split(lengths)


def SpatialPatchProjection(  # pylint: disable=invalid-name
    *, config: Any, context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Build a post-normalized spatial patch projector."""
    return build_family(SpatialPatchProjection, config=config, context=context, mesh=mesh)


register_module_family(
    ModuleFamily(
        name="spatial_patch_projection",
        baseline=SpatialPatchProjection,
        variants={
            "local": "hyper_parallel.models.kimi_k3.components.spatial_patch_projection.SpatialPatchProjectionModule",
        },
        default_variant="local",
        sharding=replicated_sharding,
    )
)
