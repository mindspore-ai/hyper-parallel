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
"""Vision patch extraction, feature merging, and multimodal projection."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


class OpenPanguLayerNorm(nn.LayerNorm):
    """Align vision activations with the materialized affine parameter dtype."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize after FSDP has selected the affine parameter precision.

        Args:
            hidden_states: Vision activations, potentially from an FP32 projection.

        Returns:
            Activations normalized in the affine parameter dtype.
        """
        if self.weight is not None:
            hidden_states = hidden_states.to(self.weight.dtype)
        return super().forward(hidden_states)


class OpenPanguVisionPatchEmbed(nn.Module):
    def __init__(self, config: Any) -> None:
        """Initialize native patch extraction from the vision configuration."""
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        self.input_size = self.patch_size * self.patch_size * self.in_channels * self.temporal_patch_size
        self.proj = nn.Linear(self.input_size, self.embed_dim, bias=False)

    def _load_from_state_dict(self, state_dict: dict, prefix: str, local_metadata: dict, strict: bool,
                              missing_keys: list, unexpected_keys: list, error_msgs: list) -> None:
        """Accept both legacy Conv3d and current Linear projection weights."""
        key = prefix + "proj.weight"
        weight = state_dict.get(key)
        expected = (self.embed_dim, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
        if weight is not None and tuple(weight.shape) == expected:
            state_dict[key] = weight.flatten(1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        if hidden_states.shape[-1] != self.input_size:
            hidden_states = torch.cat([hidden_states.reshape(-1, self.patch_size * self.patch_size),
                                       hidden_states.reshape(-1, self.patch_size * self.patch_size)], dim=-1).reshape(
                -1, self.input_size)
        hidden_states = hidden_states.reshape(-1, self.input_size).to(self.proj.weight.dtype)
        return self.proj(hidden_states)



class OpenPanguV2VLPatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2, use_gatedmerger: bool = False) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.spatial_merge_size = spatial_merge_size
        self.hidden_size = context_dim * (spatial_merge_size ** 2)
        self.gated = use_gatedmerger
        self.ln_q = OpenPanguLayerNorm(context_dim, eps=1e-6)
        self.gate_act = nn.SiLU()
        outdim = dim * 2 if use_gatedmerger else dim
        self.mlp = nn.Sequential(
            OpenPanguVisionMergerLinear(in_features=self.hidden_size, out_features=self.hidden_size),
            nn.GELU(),
            OpenPanguVisionMergerLinear(in_features=self.hidden_size, out_features=outdim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        b, s, h = x.size()
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        if self.gated:
            x, gate = torch.chunk(x, 2, dim=-1)
            x = x * self.gate_act(gate)
        x = x.view(b, s // (self.spatial_merge_size ** 2), -1)
        return x



class ProjectionSingle(nn.Module):
    def __init__(self, config: Any) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        # Aligned with pangu: vision_projection uses F.silu instead of F.gelu for sparse_activation
        self.act = F.silu
        # Match the reference projection by fusing the bias into the linear operation.
        self.fc1 = nn.Linear(config.vision_config.out_hidden_size, config.text_config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        x = self.act(hidden_states)
        return self.fc1(x)


def vision_replicated_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                               context: Any) -> ModuleShardingSpec:
    """Own complete visual projections and preserve the former replicated boundaries.

    Patch extraction can reshape its rows; merger linears consume flat spatial
    groups. Text BSH sequence placements therefore cannot be applied to these
    interfaces. Parameters and activations remain replicated on all job axes.
    """
    del module_fqn, member
    if isinstance(module, OpenPanguVisionPatchEmbed):
        input_name, roles = "hidden_states", {"proj.weight", "proj.bias"}
    elif isinstance(module, ProjectionSingle):
        input_name, roles = "hidden_states", {"fc1.weight", "fc1.bias"}
    elif isinstance(module, nn.Linear):
        input_name, roles = "input", {"weight", "bias"}
    else:
        raise TypeError("Unsupported replicated visual projection")
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    params = {}
    for name, _ in module.named_parameters():
        if name not in roles:
            raise ValueError(f"Visual projection parameter {name!r} has no declared sharding role")
        params[name] = dict(replicated)
    return ModuleShardingSpec(
        params=params, in_src={input_name: dict(replicated)}, in_dst={input_name: dict(replicated)},
        out_src={"output": dict(replicated)}, out_dst={"output": dict(replicated)},
        out_names=("output",), is_boundary=True,
    )


def validate_visual_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Reject feature or token shards that would change spatial grouping semantics."""
    expected = vision_replicated_sharding(module=module, module_fqn="", member=None, context=context)
    if not sharding.is_boundary or sharding.out_names != expected.out_names:
        raise ValueError("Visual projection requires its declared output boundary")
    for field in ("params", "in_src", "in_dst", "out_src", "out_dst"):
        actual, required = getattr(sharding, field), getattr(expected, field)
        if actual is None or set(actual) != set(required):
            raise ValueError(f"Visual projection must declare every {field} port or parameter")
        for name, placements in required.items():
            if any(actual[name].get(axis, Replicate()) != placements.get(axis, Replicate())
                   for axis in set(actual[name]) | set(placements)):
                raise ValueError(f"Visual projection requires replicated {field} layout for {name!r}")


def _visual_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Validate complete visual features independently of their unchanged computation."""
    del module, member
    return ParallelModuleSpec("openpangu.vision.replicated", validate=validate_visual_layout)


def OpenPanguVisionPatchEmbedding(  # pylint: disable=invalid-name
    *, config: Any,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Construct tracked patch extraction with native checkpoint names and initialization."""
    return build_family(OpenPanguVisionPatchEmbedding, config=config,
                        module_fqn=module_fqn, context=context, mesh=mesh)


def OpenPanguVisionProjection(  # pylint: disable=invalid-name
    *, config: Any,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Construct a tracked visual-to-text projection from the complete VL config."""
    return build_family(OpenPanguVisionProjection, config=config,
                        module_fqn=module_fqn, context=context, mesh=mesh)


def OpenPanguVisionMergerLinear(  # pylint: disable=invalid-name
    *, in_features: int, out_features: int, bias: bool = True,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Allocate a native merger Linear with replicated layout ownership."""
    return build_family(OpenPanguVisionMergerLinear, in_features=in_features, out_features=out_features,
                        bias=bias, module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="openpangu_vision_patch_embed", baseline=OpenPanguVisionPatchEmbedding,
    variants={
        "local": "hyper_parallel.models.openpangu_v2_vl_moe.components.vision.OpenPanguVisionPatchEmbed",
    },
    default_variant="local",
    sharding=vision_replicated_sharding, parallel_spec=_visual_parallel_spec,
))
register_module_family(ModuleFamily(
    name="openpangu_vision_projection", baseline=OpenPanguVisionProjection,
    variants={
        "local": "hyper_parallel.models.openpangu_v2_vl_moe.components.vision.ProjectionSingle",
    },
    default_variant="local",
    sharding=vision_replicated_sharding, parallel_spec=_visual_parallel_spec,
))
register_module_family(ModuleFamily(
    name="openpangu_vision_merger_linear", baseline=OpenPanguVisionMergerLinear,
    variants={"local": "torch.nn.Linear"}, default_variant="local",
    sharding=vision_replicated_sharding, parallel_spec=_visual_parallel_spec,
))
