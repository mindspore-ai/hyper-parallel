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
"""Model-owned merge operation for residual streams."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec

from ..configuration_openpangu_v2vl import OpenPanguV2VLTextConfig


class OpenPanguV2MhcPostProcessModule(nn.Module):
    """Merge residual streams with a learned, optionally renormalized gate."""

    def __init__(
        self,
        config: OpenPanguV2VLTextConfig,
        layer_number: int = 1,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        self.config = config
        self.num_stream = config.mhc_num_stream
        self.layer_number = layer_number

        self.phi = nn.Linear(
            config.hidden_size * self.num_stream,
            self.num_stream,
            bias=False,
        )
        self.phi._pangu_init_role = "input"
        if config.perform_initialization:
            config._standalone_init_weights(self.phi)

        self.branch_alpha = nn.Parameter(torch.ones(1) * config.mhc_init_alpha)

        branch_beta = torch.zeros(self.num_stream)
        self.branch_beta = nn.Parameter(branch_beta)

        if config.mhc_use_gamma:
            self.norm_gamma = nn.Parameter(torch.ones(config.hidden_size * self.num_stream) *
                                           config.mhc_init_gamma)

        self.hc_eps = config.hc_eps
        self.norm_eps = self.hc_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the single-device forward contract."""
        dtype = x.dtype

        x = x.float()

        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        if self.config.mhc_use_gamma:
            weight = F.linear(x * rsqrt * self.norm_gamma, self.phi.weight)  # pylint: disable=not-callable
        else:
            weight = F.linear(x, self.phi.weight) * rsqrt  # pylint: disable=not-callable
        h_pre = F.sigmoid(weight * self.branch_alpha + self.branch_beta.unsqueeze(0).unsqueeze(0)) + self.hc_eps

        if self.config.mhc_hpre_renorm:
            eps_cache = torch.full(
                (),
                1e-30,
                dtype=h_pre.dtype,
                device=h_pre.device
            )
            h_pre = h_pre / h_pre.sum(dim=-1, keepdim=True).maximum(eps_cache)

        y = torch.sum(h_pre.unsqueeze(-1) * x.unflatten(dim=-1, sizes=(self.num_stream, -1)), dim=2).to(dtype)

        return y


def mhc_merge_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                       context: Any) -> ModuleShardingSpec:
    """Own complete merge coefficients and preserve each local BSH token partition."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replicated)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    if context.axis_sizes.get("tp", 1) > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    roles = {"phi.weight", "branch_alpha", "branch_beta", "norm_gamma"}
    params = {}
    for name, _ in module.named_parameters():
        if name not in roles:
            raise ValueError(f"MHC merge parameter {name!r} has no declared sharding role")
        params[name] = dict(replicated)
    return ModuleShardingSpec(
        params=params, in_src={"x": dict(tokens)}, in_dst={"x": dict(tokens)},
        out_src={"hidden_states": dict(tokens)}, out_dst={"hidden_states": dict(tokens)},
        out_names=("hidden_states",), is_boundary=True,
    )


def validate_mhc_merge_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Reject coefficient feature shards while allowing external TP token redistribution."""
    expected = mhc_merge_sharding(module=module, module_fqn="", member=None, context=context)
    normalized = []
    for layout in (sharding, expected):
        ports = {}
        for field, source, target in (("in_src", "x", "hidden_states"), ("in_dst", "x", "hidden_states"),
                                      ("out_src", "hidden_states", "output"),
                                      ("out_dst", "hidden_states", "output")):
            values = getattr(layout, field)
            if values is None or set(values) != {source}:
                raise ValueError(f"MHC merge requires the declared {field} token port")
            ports[field] = {target: values[source]}
        normalized.append(replace(layout, **ports))
    if sharding.out_names != expected.out_names:
        raise ValueError("MHC merge requires its declared output name")
    validate_tp_boundary(normalized[0], normalized[1], name="MHC merge")


def _merge_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Keep layout validation separate from merge computation and native initialization."""
    del module, member
    return ParallelModuleSpec("openpangu.mhc_merge.local", validate=validate_mhc_merge_layout)


def OpenPanguV2MhcPostProcess(  # pylint: disable=invalid-name
    *, config: OpenPanguV2VLTextConfig, layer_number: int = 1,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Construct the model-owned merge family directly from its configuration."""
    return build_family(OpenPanguV2MhcPostProcess, config=config, layer_number=layer_number,
                        module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="openpangu_v2_mhc_merge", baseline=OpenPanguV2MhcPostProcess,
    variants={
        "local": "hyper_parallel.models.openpangu_v2_vl_moe.components.mhc.OpenPanguV2MhcPostProcessModule",
    },
    default_variant="local",
    sharding=mhc_merge_sharding, parallel_spec=_merge_parallel_spec,
))
