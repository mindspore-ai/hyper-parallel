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
"""Unified routed-expert family registering local, EP, Mega, MoonEP, and low-precision members."""

from __future__ import annotations

import warnings
from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext,
    ModuleFamily,
    ResolvedFamily,
    SelectorSpec,
    VariantRule,
    build_family,
    register_module_family,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.expert_parallel.eplb_planner import validate_relocation_options
from hyper_parallel.models.replacement import module_replacement

_LOW_PRECISION_PACKAGE = "hyper_parallel.components.modules.moe.grouped_experts.low_precision_grouped_experts"
_DEFAULT_LOW_PRECISION_SELECTORS: dict[str, Any] = {
    "use_mxfp8": False,
    "fused": False,
    "weight_format": "",
    "act_format": "",
    "is_fake_quantize": False,
}


def _low_precision_rule(**overrides: Any) -> dict[str, Any]:
    """Build a complete low-precision selector dict by overriding baseline defaults."""
    return {**_DEFAULT_LOW_PRECISION_SELECTORS, **overrides}


_LOW_PRECISION_SELECTOR_MODES: tuple[tuple[dict[str, Any], str], ...] = (
    (_low_precision_rule(use_mxfp8=True), "w8a8"),
    (_low_precision_rule(use_mxfp8=True, fused=True), "fused_mxfp8"),
    (_low_precision_rule(weight_format="mxfp8", act_format="mxfp8"), "w8a8"),
    (_low_precision_rule(weight_format="mxfp8", act_format="mxfp8", fused=True), "fused_mxfp8"),
    (_low_precision_rule(weight_format="mxfp4", act_format="mxfp8"), "w4a8"),
    (_low_precision_rule(weight_format="mxfp4", act_format="mxfp8", is_fake_quantize=True), "fake_w4a8"),
    (_low_precision_rule(weight_format="hif8", act_format="hif8"), "hif8"),
)


def _validate_relocation_member(member: ResolvedFamily) -> None:
    """Validate relocation-specific arguments without changing ordinary member validation."""
    for name in ("enable_expert_relocation", "print_expert_load"):
        if not isinstance(member.arguments.get(name, False), bool):
            raise TypeError(f"{name} must be bool")
    if member.arguments.get("enable_expert_relocation") or member.arguments.get("print_expert_load"):
        if member.variant != "ep":
            raise ValueError("expert relocation and load observation require the ordinary EP member")
        validate_relocation_options(member.arguments.get("expert_relocation_initial_iteration", 20),
                                    member.arguments.get("expert_relocation_freq", 50))
        if member.arguments.get("moonep_replica_capacity") is not None:
            raise ValueError("moonep_replica_capacity requires the MoonEP member")


def validate_grouped_experts(
    *, config: GroupedExpertsConfig | None, module: nn.Module | None, context: Any, member: ResolvedFamily,
) -> None:
    """Validate expert ownership and backend-specific transport options."""
    del context
    if not isinstance(member.arguments.get("overlap_shared_expert", True), bool):
        raise ValueError("overlap_shared_expert must be bool")
    _validate_relocation_member(member)
    if module is not None and not isinstance(module, GroupedExpertsModule):
        gate_up = getattr(module, "gate_up_proj", None)
        if not isinstance(gate_up, nn.Parameter) or gate_up.ndim != 3:
            raise ValueError("staged experts require a canonical member or a packed expert source")
        num_experts = gate_up.shape[0]
    else:
        facts = config if module is None else module.config
        if not isinstance(facts, GroupedExpertsConfig):
            raise ValueError("staged experts require canonical GroupedExpertsConfig")
        num_experts = facts.num_experts
    if num_experts % member.axis_sizes["ep"]:
        raise ValueError("EP size must divide the global expert count")
    if member.axis_sizes["ep"] == 1 and any((member.selectors["megakernel"], member.selectors["moonep"])):
        warnings.warn(
            "megakernel=True or moonep=True requires EP>1; EP=1 falls back to ordinary GroupedExperts. "
            "Mega transport options are ignored.",
            UserWarning, stacklevel=3,
        )
    elif not member.selectors["megakernel"] and (
            member.arguments.get("dispatch_mode", "push") != "push"
            or member.arguments.get("initial_capacity_factor") is not None
            or member.arguments.get("capacity_growth_factor") is not None):
        raise ValueError("Mega transport options require megakernel=True")


def grouped_experts_sharding(
    *, module: nn.Module, module_fqn: str, member: ResolvedFamily, context: FamilyShardingContext,
) -> ModuleShardingSpec:
    """Use the same ownership rule as the PR #1523 expert example.

    Every canonical parameter starts with E, so EP uses Shard(0) for both projections.
    Local parameters and boundary I/O have explicit empty layout declarations;
    explicit stages own activation transport, and FSDP owns storage sharding.
    """
    del module_fqn, context
    placements = {"ep": Shard(0)} if member.selectors["parallel"] else {}
    return ModuleShardingSpec(
        params={name: dict(placements) for name, _ in module.named_parameters()},
        in_src={}, in_dst={}, is_boundary=False,
    )


@module_replacement
def GroupedExperts(  # pylint: disable=invalid-name
    *, config: GroupedExpertsConfig | None = None, module: nn.Module | None = None,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
    megakernel: bool = False, moonep: bool = False, overlap_shared_expert: bool = True,
    activation_dtype: str = "input", swiglu_limit: float | None = None,
    dispatch_mode: str = "push", initial_capacity_factor: float | None = None,
    capacity_growth_factor: float | None = None, moonep_replica_capacity: int | None = None,
    enable_expert_relocation: bool = False, print_expert_load: bool = False,
    expert_relocation_initial_iteration: int = 20, expert_relocation_freq: int = 50,
    use_mxfp8: bool = False, fused: bool = False,
    weight_format: str = "", act_format: str = "", is_fake_quantize: bool = False,
) -> nn.Module:
    """Construct the local/EP/MoonEP/Mega/low-precision member through the shared builder.

    Args:
        config: Global algorithm configuration, mutually exclusive with module.
        module: Existing canonical member or an unsharded packed SwiGLU expert module.
        module_fqn: Model-owned expert boundary.
        context: Framework construction facts.
        mesh: Existing job mesh, outside serialized family arguments.
        megakernel: Select fused Mega transport/compute for EP>1; EP=1 warns and uses local GMM.
        moonep: Select collective MoonEP with dynamic execution replicas.
        overlap_shared_expert: Let ordinary/Moon EP schedule a bound shared family member.
        activation_dtype: SwiGLU precision for packed source adoption by non-fused members.
        swiglu_limit: Clamp override for packed source adoption; None reads the source.
        dispatch_mode: Mega transport policy, push or pull.
        initial_capacity_factor: Mega push receive-capacity factor; None uses the backend default.
        capacity_growth_factor: Mega push growth factor; None uses the backend default.
        moonep_replica_capacity: Maximum remote expert rows per rank; None means E/EP.
        enable_expert_relocation: Enable periodic weight and optimizer-state relocation on ordinary EP.
        print_expert_load: Observe ordinary EP loads, with optional relocation.
        expert_relocation_initial_iteration: First completed optimizer step eligible for relocation.
        expert_relocation_freq: Optimizer steps between relocation attempts.
        use_mxfp8: Explicit MXFP8 selector when not using a named dtype scheme.
        fused: Select fused MXFP8 SwiGLU dual-axis quantization when paired with MXFP8.
        weight_format: Quantized weight format selector injected from a dtype scheme.
        act_format: Quantized activation format selector injected from a dtype scheme.
        is_fake_quantize: Fake-quantization selector injected from a dtype scheme.
    """
    return build_family(GroupedExperts, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, megakernel=megakernel, moonep=moonep,
                        overlap_shared_expert=overlap_shared_expert,
                        activation_dtype=activation_dtype, swiglu_limit=swiglu_limit,
                        dispatch_mode=dispatch_mode, initial_capacity_factor=initial_capacity_factor,
                        capacity_growth_factor=capacity_growth_factor, moonep_replica_capacity=moonep_replica_capacity,
                        enable_expert_relocation=enable_expert_relocation, print_expert_load=print_expert_load,
                        expert_relocation_initial_iteration=expert_relocation_initial_iteration,
                        expert_relocation_freq=expert_relocation_freq,
                        use_mxfp8=use_mxfp8, fused=fused, weight_format=weight_format,
                        act_format=act_format, is_fake_quantize=is_fake_quantize)


register_module_family(ModuleFamily(
    name="routed_grouped_experts", baseline=GroupedExperts,
    variants={
        "local": "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts.GroupedExpertsModule",
        "ep": "hyper_parallel.components.modules.moe.grouped_experts.ep.eplb_grouped_experts.build_ep_grouped_experts",
        "ep_mega": ("hyper_parallel.components.modules.moe.grouped_experts.ep."
                    "ep_mega_grouped_experts.EPMegaGroupedExperts"),
        "ep_moonep": ("hyper_parallel.components.modules.moe.grouped_experts.ep."
                      "moonep_grouped_experts.MoonEPGroupedExperts"),
        **{
            f"{prefix}_{mode}": f"{_LOW_PRECISION_PACKAGE}.build_{builder_prefix}_{mode}_experts"
            for prefix, builder_prefix in (("local", "local"), ("ep", "ep"), ("ep_moonep", "moonep"))
            for mode in ("w8a8", "fused_mxfp8", "w4a8", "fake_w4a8", "hif8")
        },
    },
    default_variant="local", parallel_axis="ep",
    selector_specs={
        "megakernel": SelectorSpec(bool, False),
        "moonep": SelectorSpec(bool, False),
        "use_mxfp8": SelectorSpec(bool, False),
        "fused": SelectorSpec(bool, False, aliases=("use_fused_mxfp8",)),
        "weight_format": SelectorSpec(str, ""),
        "act_format": SelectorSpec(str, ""),
        "is_fake_quantize": SelectorSpec(bool, False),
    },
    variant_rules=(
        VariantRule(
            {"megakernel": False, "moonep": False, **_DEFAULT_LOW_PRECISION_SELECTORS, "parallel": True}, "ep",
        ),
        VariantRule(
            {"megakernel": True, "moonep": False, **_DEFAULT_LOW_PRECISION_SELECTORS, "parallel": False}, "local",
        ),
        VariantRule(
            {"megakernel": True, "moonep": False, **_DEFAULT_LOW_PRECISION_SELECTORS, "parallel": True}, "ep_mega",
        ),
        VariantRule(
            {"megakernel": False, "moonep": True, **_DEFAULT_LOW_PRECISION_SELECTORS, "parallel": False}, "local",
        ),
        VariantRule(
            {"megakernel": False, "moonep": True, **_DEFAULT_LOW_PRECISION_SELECTORS, "parallel": True}, "ep_moonep",
        ),
        *(
            rule
            for selectors, mode in _LOW_PRECISION_SELECTOR_MODES
            for rule in (
                VariantRule({"megakernel": False, "moonep": False, **selectors, "parallel": False}, f"local_{mode}"),
                VariantRule({"megakernel": False, "moonep": True, **selectors, "parallel": False}, f"local_{mode}"),
                VariantRule({"megakernel": False, "moonep": False, **selectors, "parallel": True}, f"ep_{mode}"),
                VariantRule({"megakernel": False, "moonep": True, **selectors, "parallel": True}, f"ep_moonep_{mode}"),
            )
        ),
    ),
    sharding=grouped_experts_sharding, validate=validate_grouped_experts,
))
