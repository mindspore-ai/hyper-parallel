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
"""Dense Linear Module Family registration and shared low-precision factories."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.linear.linear import Linear, LowPrecisionLinear, validate_groups
from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    get_family_build_info,
    register_module_family,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.linear_strategy_factory import build_linear_strategy
from hyper_parallel.components.quantization.functional.strategy_factory import build_low_precision_strategy
from hyper_parallel.models.replacement import module_replacement

_MXFP8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8")
_HIF8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="hif8", act_format="hif8")


def _build_local_linear(
    *, module: nn.Linear | None = None, in_features: int | None = None, out_features: int | None = None,
    bias: bool = True, device: torch.device | str | None = None, dtype: torch.dtype | None = None,
    num_groups: int | None = None, member_cls: type[Linear] = Linear,
) -> nn.Linear:
    """Keep native Dense behavior and the flat Linear shell for grouped or adopted weights."""
    if member_cls is Linear and module is None and num_groups is None:
        if in_features is None or out_features is None:
            raise ValueError("Linear direct construction requires in_features and out_features")
        return nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
    return member_cls(module=module, in_features=in_features, out_features=out_features, bias=bias,
                      device=device, dtype=dtype, num_groups=num_groups)


def _build_strategy(scheme, in_features, out_features, bias, num_groups, context, module_fqn):
    """Select the kernel using per-group tile sizes for flat grouped weights."""
    validate_groups(num_groups, out_features, bias)
    if context.get("pp"):
        raise NotImplementedError("Low-precision Linear training is not yet supported with pipeline parallelism.")
    try:
        if num_groups is None:
            return build_linear_strategy(scheme, in_features=in_features, out_features=out_features)
        shape = (num_groups, out_features // num_groups, in_features)
        return build_low_precision_strategy(scheme, tile_shapes=(shape, shape))
    except ValueError as error:
        raise ValueError(f"Low-precision Linear target {module_fqn!r} is invalid: {error}") from error


def replace_linear_with_policy(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
    scheme: LowPrecisionDtypeScheme | LowPrecisionConfig | None,
    num_groups: int | None = None, member_cls: type[Linear] = Linear,
) -> Linear:
    """Bind a compute strategy to a supported Linear while retaining its layout owner.

    Args:
        module: Exact nn.Linear or public Linear whose loaded parameters are retained.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.
        scheme: Explicit or policy-resolved low-precision dtype scheme.
        member_cls: Internal projection subclass requested by the caller.
        num_groups: Group count for an adopted flat weight, inherited for grouped sources.

    Returns:
        A strategy-bound projection sharing the source parameters and family provenance.

    Raises:
        TypeError: The source is not one of the supported exact Linear types.
        ValueError: The source has already entered distributed execution.
    """
    if type(module) not in (nn.Linear, Linear):  # pylint: disable=unidiomatic-typecheck
        raise TypeError(f"{module_fqn!r} must be exact nn.Linear or Linear, got {type(module).__name__}")
    info = get_family_build_info(module)
    if ((info is not None and info.layout is not None)
            or getattr(module, "_hp_parallel_binding", None) is not None
            or getattr(module, "hsdp_scheduler", None) is not None):
        raise ValueError(
            f"Low-precision Linear target {module_fqn!r} must be replaced before sharding, "
            "communication binding and FSDP"
        )
    source_groups = getattr(module, "num_groups", None)
    if source_groups is not None and num_groups not in (None, source_groups):
        raise ValueError("Cannot change the group count of an existing grouped Linear")
    num_groups = source_groups if num_groups is None else num_groups
    strategy = _build_strategy(scheme, module.in_features, module.out_features, module.bias is not None,
                               num_groups, context, module_fqn)
    projection = LowPrecisionLinear if member_cls is Linear else member_cls
    converted = projection(module=module, strategy=strategy, num_groups=num_groups)
    if info is not None:
        # Numerical replacement must not discard the owning family's layout contract.
        converted._hp_family_build_info = info  # pylint: disable=protected-access
    return converted


def _build_linear_member(
    *, module: nn.Module | None, module_fqn: str, context: Mapping[str, Any],
    scheme: LowPrecisionDtypeScheme, in_features: int | None, out_features: int | None,
    bias: bool, device: torch.device | str | None, dtype: torch.dtype | None, num_groups: int | None,
    member_cls: type[Linear],
) -> Linear:
    """Allocate once for a direct build or retain source parameters during conversion."""
    if not isinstance(member_cls, type) or not issubclass(member_cls, Linear):
        raise TypeError("member_cls must be a Linear subclass")
    if module is not None:
        if in_features is not None or out_features is not None:
            raise ValueError("Linear accepts either a source module or feature dimensions")
        return replace_linear_with_policy(
            module=module, module_fqn=module_fqn, context=context, scheme=scheme, num_groups=num_groups,
            member_cls=member_cls,
        )
    if in_features is None or out_features is None:
        raise ValueError("Linear direct construction requires in_features and out_features")
    strategy = _build_strategy(scheme, in_features, out_features, bias, num_groups, context, module_fqn)
    projection = LowPrecisionLinear if member_cls is Linear else member_cls
    return projection(in_features=in_features, out_features=out_features, bias=bias, strategy=strategy,
                      num_groups=num_groups, device=device, dtype=dtype)


@module_replacement
def replace_mxfp8_linear(
    *, module: nn.Module | None = None, module_fqn: str = "", context: Mapping[str, Any] | None = None,
    in_features: int | None = None, out_features: int | None = None, bias: bool = True,
    device: torch.device | str | None = None, dtype: torch.dtype | None = None, num_groups: int | None = None,
    member_cls: type[Linear] = Linear,
) -> Linear:
    """Bind the MXFP8 strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear with feature dimensions divisible by 32.
        module_fqn: Module path for diagnostics.
        context: Construction context containing parallel topology.
        in_features: Input width when directly creating parameters.
        out_features: Output width when directly creating parameters.
        bias: Whether a directly created projection owns a bias.
        device: Allocation device, including meta.
        dtype: Floating-point parameter dtype.
        num_groups: Independent output groups for a bias-free projection.
        member_cls: Internal projection subclass requested by the caller.

    Returns:
        A low-precision Linear with new or reused parameters.
    """
    context = context or {}
    scheme = context.get("linear_scheme", context.get("low_precision"))
    if not isinstance(scheme, LowPrecisionDtypeScheme):
        scheme = _MXFP8_DENSE_SCHEME
    return _build_linear_member(
        module=module, module_fqn=module_fqn, context=context, scheme=scheme,
        in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype,
        num_groups=num_groups, member_cls=member_cls,
    )


@module_replacement
def replace_hif8_linear(
    *, module: nn.Module | None = None, module_fqn: str = "", context: Mapping[str, Any] | None = None,
    in_features: int | None = None, out_features: int | None = None, bias: bool = True,
    device: torch.device | str | None = None, dtype: torch.dtype | None = None, num_groups: int | None = None,
    member_cls: type[Linear] = Linear,
) -> Linear:
    """Bind the HiFloat8 strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear; MX block alignment is not required.
        module_fqn: Module path for diagnostics.
        context: Construction context containing parallel topology.
        in_features: Input width when directly creating parameters.
        out_features: Output width when directly creating parameters.
        bias: Whether a directly created projection owns a bias.
        device: Allocation device, including meta.
        dtype: Floating-point parameter dtype.
        num_groups: Independent output groups for a bias-free projection.
        member_cls: Internal projection subclass requested by the caller.

    Returns:
        A low-precision Linear with new or reused parameters.
    """
    return _build_linear_member(
        module=module, module_fqn=module_fqn, context=context or {}, scheme=_HIF8_DENSE_SCHEME,
        in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype,
        num_groups=num_groups, member_cls=member_cls,
    )


replace_mxfp8_linear.uses_quantization = True
replace_hif8_linear.uses_quantization = True

register_module_family(ModuleFamily(
    name="linear",
    baseline=Linear,
    default_variant="local",
    parent_managed_wrapper=True,
    variants={
        "local": "hyper_parallel.components.modules.linear.linear_family._build_local_linear",
        "mxfp8": "hyper_parallel.components.modules.linear.linear_family.replace_mxfp8_linear",
        "hif8": "hyper_parallel.components.modules.linear.linear_family.replace_hif8_linear",
    },
    selector_specs={
        "weight_format": SelectorSpec(str, ""),
        "act_format": SelectorSpec(str, ""),
        "is_fake_quantize": SelectorSpec(bool, False),
        "fused": SelectorSpec(bool, False),
    },
    variant_rules=(
        VariantRule(
            {"weight_format": "mxfp8", "act_format": "mxfp8", "is_fake_quantize": False,
             "fused": False, "parallel": False},
            "mxfp8",
        ),
        VariantRule(
            {"weight_format": "hif8", "act_format": "hif8", "is_fake_quantize": False,
             "fused": False, "parallel": False},
            "hif8",
        ),
    ),
))

__all__ = [
    "replace_hif8_linear",
    "replace_linear_with_policy",
    "replace_mxfp8_linear",
]
