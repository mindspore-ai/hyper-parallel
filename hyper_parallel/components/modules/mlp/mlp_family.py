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
"""Dense MLP replacement entry points and family declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.mlp.situ_mlp import SiTUMLPModule
from hyper_parallel.components.modules.mlp.swiglu_mlp import SwiGLUMLPModule, _activation_settings
from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    build_family,
    register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


def mlp_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Own all separate MLP parameters and token redistribution at one boundary.

    Example:
        With TP=2, CP=2, sequence parallel and bias enabled, the resulting spec is::

            ModuleShardingSpec(
                params={
                    "gate_proj.weight": {"tp": Shard(0), "cp": Replicate()},
                    "gate_proj.bias": {"tp": Shard(0), "cp": Replicate()},
                    "up_proj.weight": {"tp": Shard(0), "cp": Replicate()},
                    "up_proj.bias": {"tp": Shard(0), "cp": Replicate()},
                    "down_proj.weight": {"tp": Shard(1), "cp": Replicate()},
                    "down_proj.bias": {"tp": Replicate(), "cp": Replicate()},
                },
                in_src={name: {"tp": Shard(1), "cp": Shard(1)}
                        for name in ("hidden_states", "x")},
                in_dst={name: {"tp": Replicate(), "cp": Shard(1)}
                        for name in ("hidden_states", "x")},
                out_src={"output": {"tp": Partial(), "cp": Shard(1)}},
                out_dst={"output": {"tp": Shard(1), "cp": Shard(1)}},
                out_names=("output",), is_boundary=True,
            )

        Bias entries are omitted when absent. Without sequence parallel, the
        external TP token layout is Replicate. TP=1 replicates parameters and
        output; inactive CP replicates tokens. Other mesh axes remain replicated.
        The framework reduces the partial output and adds down bias once.
    """
    del module_fqn, member
    tp = context.axis_sizes["tp"]
    gate, up, down = module.projection_names
    placements = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    roles = {f"{name}.{suffix}": Shard(0) for name in (gate, up) for suffix in ("weight", "bias")}
    roles.update({f"{down}.weight": Shard(1), f"{down}.bias": Replicate()})
    if module.get_submodule(gate).out_features % tp:
        raise ValueError("MLP intermediate size must be divisible by TP degree")
    params = {}
    for name, _ in module.named_parameters():
        if name not in roles:
            raise ValueError(f"MLP parameter {name!r} has no declared sharding role")
        params[name] = dict(placements)
        if tp > 1:
            params[name]["tp"] = roles[name]
    tokens = dict(placements)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    if tp > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    compute_input, compute_output = dict(tokens), dict(tokens)
    if tp > 1:
        compute_input["tp"], compute_output["tp"] = Replicate(), Partial()
    return ModuleShardingSpec(
        params=params,
        in_src={name: dict(tokens) for name in ("hidden_states", "x")},
        in_dst={name: dict(compute_input) for name in ("hidden_states", "x")},
        out_src={"output": compute_output}, out_dst={"output": dict(tokens)},
        out_names=("output",), is_boundary=True,
    )


def validate_mlp_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject incomplete parameter layouts and inconsistent aliases before binding."""
    expected = mlp_sharding(module=module, module_fqn="", member=None, context=context)
    normalized = []
    for layout in (sharding, expected):
        inputs = {}
        for field in ("in_src", "in_dst"):
            ports = getattr(layout, field)
            if ports is None or set(ports) != set(expected.in_src):
                raise ValueError("MLP must declare every supported input alias")
            placements = next(iter(ports.values()))
            if any(value != placements for value in ports.values()):
                raise ValueError("MLP input aliases must use the same layout")
            inputs[field] = {"hidden_states": placements}
        normalized.append(replace(layout, **inputs))
    validate_tp_boundary(normalized[0], normalized[1], name="Gated MLP")


def mlp_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Validate declarative boundaries without binding communication into the math classes."""
    del member
    return ParallelModuleSpec(f"mlp.{module.activation_name}.local", validate=validate_mlp_layout)


def _validate_mlp(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Validate the selected member's supported state naming before allocation."""
    del context
    config = config if module is None else getattr(module, "config", None)
    activation = member.selectors["activation"]
    if activation == "swiglu" and getattr(config, "mlp_state_layout", "gate_up_down") != "gate_up_down":
        raise ValueError("SwiGLU MLP uses gate_up_down state_layout")


def _mlp_selectors(*, config: Any, module: nn.Module | None) -> dict[str, str]:
    """Resolve activation semantics from model metadata before choosing a math class."""
    config = config if module is None else getattr(module, "config", None)
    activation = getattr(config, "hidden_act", getattr(config, "hidden_activation", None))
    if activation not in ("silu", "swiglu", "situ"):
        raise ValueError(f"MLP requires hidden_act to be silu, swiglu or situ, got {activation!r}")
    return {"activation": "situ" if activation == "situ" else "swiglu"}


def _build_mlp(
    member: type[SwiGLUMLPModule] | type[SiTUMLPModule], *,
    config: Any, module: nn.Module | None, context: Mapping[str, Any],
) -> SwiGLUMLPModule | SiTUMLPModule:
    """Construct the chosen MLP or reuse the source projections."""
    del context
    if module is None:
        return member(config)
    if member is SiTUMLPModule:
        return _build_situ_mlp(member, module)

    names = member.projection_names
    missing = [name for name in names if not hasattr(module, name)]
    if missing:
        raise TypeError(f"SwiGLUMLPModule source module is missing: {missing}")
    projections = tuple(getattr(module, name) for name in names)
    if not all(isinstance(projection, nn.Linear) for projection in projections):
        raise TypeError("SwiGLUMLPModule requires Gate, Up, and Down projections to be nn.Linear")
    gate, up, down = projections
    if ((gate.in_features, gate.out_features, down.in_features, down.out_features)
            != (up.in_features, up.out_features, gate.out_features, gate.in_features)):
        raise ValueError("SwiGLU projection shapes must describe one hidden/intermediate pair")
    if len({(item.weight.device, item.weight.dtype) for item in projections}) != 1:
        raise ValueError("SwiGLU projections must share device and dtype")

    source_act = getattr(module, "act_fn", None)
    act_fn = None
    if isinstance(source_act, nn.Module):
        activation_type = type(source_act)
        hf_silu = (activation_type.__module__ == "transformers.activations"
                   and activation_type.__name__ == "SiLUActivation")
        if not isinstance(source_act, nn.SiLU) and not hf_silu:
            raise ValueError("Registered SwiGLU activation must be a supported SiLU module")
        act_fn = nn.SiLU()
        act_fn.training = source_act.training
    source_config = getattr(module, "config", None)
    limit, activation_dtype = _activation_settings(module)
    config = SimpleNamespace(
        hidden_size=gate.in_features, intermediate_size=gate.out_features, bias=gate.bias is not None,
        hidden_act=getattr(source_config, "hidden_act", getattr(source_config, "hidden_activation", None)),
        swiglu_limit=limit, activation_dtype=activation_dtype,
    )
    # These temporary projections are immediately replaced by the loaded ones.
    with torch.device("meta"):
        result = member(config)
    result.config = source_config
    result.gate_proj, result.up_proj, result.down_proj = projections
    if act_fn is not None:
        result.act_fn = act_fn
    result.training = module.training
    return result


def _build_situ_mlp(member: type[SiTUMLPModule], module: nn.Module) -> SiTUMLPModule:
    """Construct with the source's matrix dimensions and install its original projections."""
    source_config = module.config
    uses_w_names = all(hasattr(module, name) for name in ("w1", "w3", "w2"))
    gate = getattr(module, "w1" if uses_w_names else "gate_proj", None)
    if type(gate) is not nn.Linear:  # pylint: disable=unidiomatic-typecheck
        raise ValueError("SiTU source projections must be plain Linear modules")
    config = SimpleNamespace(
        hidden_size=gate.in_features, intermediate_size=gate.out_features,
        mlp_state_layout="w1_w3_w2" if uses_w_names else "gate_up_down",
        hidden_act=getattr(source_config, "hidden_act", "situ"),
        activation_situ_beta=getattr(source_config, "activation_situ_beta", None),
        activation_situ_linear_beta=getattr(source_config, "activation_situ_linear_beta", None),
    )
    with torch.device("meta"):
        result = member(config)
    result.config = source_config
    result._adopt_source(module)  # pylint: disable=protected-access
    return result


@module_replacement
def MLP(  # pylint: disable=invalid-name
    config: Any = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Construct a gated MLP selected by the model's activation configuration.

    Args:
        config: Model-owned dimensions, hidden_act and optional mlp_state_layout for direct construction.
        module: Compatible source module, exclusive with config.
        module_fqn: Fully qualified source name supplied by replacement.
        context: Logical job topology and replacement context.
        mesh: Optional prebuilt job mesh for immediate layout application.

    Returns:
        The selected member with canonical MLP family provenance.
    """
    return build_family(MLP, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mlp",
    baseline=MLP,
    variants={
        "swiglu": "hyper_parallel.components.modules.mlp.swiglu_mlp.SwiGLUMLPModule",
        "situ": "hyper_parallel.components.modules.mlp.situ_mlp.SiTUMLPModule",
    },
    selector_specs={"activation": SelectorSpec(str, "swiglu")},
    variant_rules=(VariantRule({"activation": "situ", "parallel": False}, "situ"),),
    default_variant="swiglu",
    validate=_validate_mlp,
    derive_selectors=_mlp_selectors,
    sharding=mlp_sharding, parallel_spec=mlp_parallel_spec, member_builder=_build_mlp,
))

__all__ = ["MLP"]
