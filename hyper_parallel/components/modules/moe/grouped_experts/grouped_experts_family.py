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
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import (
    FamilyRequest,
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
    _source_expert_config,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import (
    EPMegaGroupedExperts, _MegaExpertsRuntime,
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.quantization.config import GroupedExpertsPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement

_LOW_PRECISION_PACKAGE = "hyper_parallel.components.modules.moe.grouped_experts.quantized_grouped_experts"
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


def _map_grouped_experts_options(
    *, config: Any, module: nn.Module | None, context: Any, arguments: Mapping, optimized_modules: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve ordinary EP defaults while keeping low-precision requests on their existing path."""
    del config, module
    if any(arguments.get(name, default) != default for name, default in _DEFAULT_LOW_PRECISION_SELECTORS.items()):
        return {}
    policy = context.get("ep_config")
    defaults = {
        "megakernel": False,
        "moonep": False,
        "overlap_shared_expert": True,
        "dispatch_mode": "push",
        "initial_capacity_factor": None,
        "capacity_growth_factor": None,
        "moonep_replica_capacity": None,
    }
    result = {
        name: policy.get(name, default) if isinstance(policy, Mapping) else getattr(policy, name, default)
        for name, default in defaults.items()
    }
    if arguments.get("megakernel") is False and result["megakernel"]:
        # A member such as the DSpark drafter can opt out of the job's fused transport.
        for name in ("dispatch_mode", "initial_capacity_factor", "capacity_growth_factor"):
            result[name] = defaults[name]
    dtype = optimized_modules["grouped_experts"]["activation_dtype"]
    if dtype is not None:
        result["activation_dtype"] = dtype
    return result


def _build_grouped_experts(
    member: type[GroupedExpertsModule], *, config: Any, module: nn.Module | None, context: Mapping[str, Any],
    **options: Any,
) -> GroupedExpertsModule:
    """Construct ordinary experts and apply transport policy before runtime binding."""
    if module is not None:
        config = _source_expert_config(
            module, context.get("module_fqn", ""), context,
            activation_dtype=options.get("activation_dtype", GroupedExpertsConfig.activation_dtype),
            swiglu_limit=options.get("swiglu_limit"),
        )
        with torch.device("meta"):
            result = member(config)
        result._adopt_source(module)  # pylint: disable=protected-access
    else:
        result = member(config)
    if isinstance(result, (EPGroupedExperts, MoonEPGroupedExperts)):
        result.overlap_shared_expert = options["overlap_shared_expert"]
    if isinstance(result, MoonEPGroupedExperts):
        result.moonep_replica_capacity = options["moonep_replica_capacity"]
    if isinstance(result, EPMegaGroupedExperts):
        result._runtime = _MegaExpertsRuntime(  # pylint: disable=protected-access
            result.config, dispatch_mode=options["dispatch_mode"],
            initial_capacity_factor=options["initial_capacity_factor"],
            capacity_growth_factor=options["capacity_growth_factor"],
        )
    return result


def _configure_precision(
    *, request: FamilyRequest, rule: GroupedExpertsPrecisionConfig, module_fqn: str,
) -> tuple[FamilyRequest, LowPrecisionDtypeScheme]:
    """Translate expert precision without changing routing, activation or transport semantics."""
    if not isinstance(rule, GroupedExpertsPrecisionConfig):
        raise TypeError(f"{module_fqn}: grouped_experts requires GroupedExpertsPrecisionConfig")
    arguments = dict(request.kwargs)
    if arguments.get("megakernel", False):
        raise ValueError(
            f"{module_fqn}: grouped_experts low precision requires megakernel=False; "
            "disable MegaMoE for this expert group"
        )
    if any(arguments.get(name, default) != default for name, default in _DEFAULT_LOW_PRECISION_SELECTORS.items()):
        raise ValueError(
            f"{module_fqn}: precision is configured in both the module family and training.low_precision"
        )
    selectors = {"weight_format": rule.weight_format, "act_format": rule.act_format,
                 "is_fake_quantize": rule.is_fake_quantize, "fused": rule.fused}
    return FamilyRequest(request.target, {**arguments, **selectors}), rule.dtype_scheme()


def validate_grouped_experts(
    *, config: GroupedExpertsConfig | None, module: nn.Module | None, context: Any, member: ResolvedFamily,
) -> None:
    """Validate expert ownership and backend-specific transport options."""
    del context
    if not isinstance(member.arguments.get("overlap_shared_expert", True), bool):
        raise ValueError("overlap_shared_expert must be bool")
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
    config: Any = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Any = None, mesh: Any = None,
    megakernel: bool | None = None, moonep: bool | None = None, overlap_shared_expert: bool | None = None,
    activation_dtype: str | None = None, swiglu_limit: float | None = None,
    moonep_replica_capacity: int | None = None,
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
        moonep_replica_capacity: Maximum remote expert rows per rank; None means E/EP.
        use_mxfp8: Explicit MXFP8 selector when not using a named dtype scheme.
        fused: Select fused MXFP8 SwiGLU dual-axis quantization when paired with MXFP8.
        weight_format: Quantized weight format selector injected from a dtype scheme.
        act_format: Quantized activation format selector injected from a dtype scheme.
        is_fake_quantize: Fake-quantization selector injected from a dtype scheme.
    """
    options = {name: value for name, value in (
        ("megakernel", megakernel), ("moonep", moonep), ("overlap_shared_expert", overlap_shared_expert),
        ("activation_dtype", activation_dtype), ("swiglu_limit", swiglu_limit),
        ("moonep_replica_capacity", moonep_replica_capacity),
    ) if value is not None}
    return build_family(GroupedExperts, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, **options,
                        use_mxfp8=use_mxfp8, fused=fused, weight_format=weight_format,
                        act_format=act_format, is_fake_quantize=is_fake_quantize)


register_module_family(ModuleFamily(
    name="routed_grouped_experts", baseline=GroupedExperts,
    variants={
        "local": "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts.GroupedExpertsModule",
        "ep": "hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts.EPGroupedExperts",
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
    member_builder=_build_grouped_experts, option_mapper=_map_grouped_experts_options,
    construction_options=("activation_dtype",),
    precision_config="grouped_experts", configure_precision=_configure_precision,
))
