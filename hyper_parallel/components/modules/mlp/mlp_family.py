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
from typing import Any

from torch import nn

from hyper_parallel.components.modules.family import inherit_parent_sharding
from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    build_family,
    register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement


def _gated_mlp_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Shard the two independent input projections and sum the output projection over TP."""
    del module_fqn, member
    placements = {axis: Replicate() for axis in context.mesh_dim_names}
    params = {name: dict(placements) for name, _ in module.named_parameters()}
    input_layout = dict(placements)
    if "cp" in placements:
        input_layout["cp"] = Shard(1)
    local_input, local_output = dict(input_layout), dict(input_layout)
    if "tp" in placements:
        gate, up, down = module.projection_names
        for projection in (gate, up):
            for suffix in ("weight", "bias"):
                name = f"{projection}.{suffix}"
                if name in params:
                    params[name]["tp"] = Shard(0)
        params[f"{down}.weight"]["tp"] = Shard(1)
        local_output["tp"] = Partial()
        if context.sequence_parallel:
            input_layout["tp"] = Shard(1)
    return ModuleShardingSpec(
        params=params,
        in_src={name: dict(input_layout) for name in ("hidden_states", "x")},
        in_dst={name: dict(local_input) for name in ("hidden_states", "x")},
        out_src={"output": local_output},
        out_dst={"output": dict(input_layout)},
    )


def _validate_mlp(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Validate activation-specific precision options for either source layout."""
    del config, module, context
    if member.selectors["activation"] != "situ":
        return
    if any(member.arguments.get(name) is not None for name in ("swiglu_limit", "activation_dtype")):
        raise ValueError("SiTU does not use swiglu_limit or activation_dtype")


@module_replacement
def MLP(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
    activation: str = "swiglu", activation_dtype: str | None = None, swiglu_limit: float | None = None,
    state_layout: str = "auto", shared_expert: bool = False,
) -> nn.Module:
    """Construct a gated MLP from config or adopt the state of a compatible source.

    Args:
        config: Logical dimensions and activation-specific settings for direct construction.
        module: Existing source MLP, exclusive with config.
        module_fqn: Fully qualified name supplied by the replacement executor.
        context: Job topology and construction context.
        mesh: Optional prebuilt job mesh for immediate binding.
        activation: Gate activation, ``swiglu`` or ``situ``.
        activation_dtype: Optional SwiGLU compute dtype, ``input`` or ``float32``.
        swiglu_limit: Optional pre-SiLU clamp for SwiGLU.
        state_layout: ``auto`` detects the layout of a source module. SwiGLU always
            uses independent projections and infers packed checkpoint keys from the
            source module. ``w1_w3_w2`` constructs SiTU with its three independent
            checkpoint keys.
        shared_expert: Let the enclosing MoE determine the shared SwiGLU computation layout.

    Returns:
        The selected MLP member with its family construction metadata.
    """
    return build_family(MLP, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, activation=activation, activation_dtype=activation_dtype,
                        swiglu_limit=swiglu_limit, state_layout=state_layout, shared_expert=shared_expert)


SwiGLUMLP = MLP


register_module_family(ModuleFamily(
    # Retain the registered name for existing family-name requests.
    name="swiglu_mlp",
    baseline=MLP,
    variants={
        "local": "hyper_parallel.components.modules.mlp.gated_mlp.SwiGLUMLPModule",
        "situ": "hyper_parallel.components.modules.mlp.gated_mlp.SiTUMLPModule",
        "shared": "hyper_parallel.components.modules.mlp.gated_mlp.SwiGLUMLPModule",
    },
    selector_specs={"activation": SelectorSpec(str, "swiglu"), "shared_expert": SelectorSpec(bool, False)},
    variant_rules=(
        VariantRule({"activation": "situ", "shared_expert": False, "parallel": False}, "situ"),
        VariantRule({"activation": "swiglu", "shared_expert": True, "parallel": False}, "shared"),
    ),
    default_variant="local",
    sharding={"local": _gated_mlp_sharding, "situ": _gated_mlp_sharding, "shared": inherit_parent_sharding},
    validate=_validate_mlp,
))

__all__ = ["MLP", "SwiGLUMLP"]
