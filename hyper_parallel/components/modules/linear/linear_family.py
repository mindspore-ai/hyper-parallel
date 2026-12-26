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

from torch import nn

from hyper_parallel.components.modules.linear.linear import Linear, LowPrecisionLinear
from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    get_family_build_info,
    register_module_family,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.linear_strategy_factory import build_linear_strategy
from hyper_parallel.models.replacement import module_replacement

_MXFP8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8")
_HIF8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="hif8", act_format="hif8")


def replace_linear_with_policy(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
    scheme: LowPrecisionDtypeScheme | LowPrecisionConfig | None,
) -> LowPrecisionLinear:
    """Bind a compute strategy to a supported Linear while retaining its layout owner.

    Args:
        module: Exact nn.Linear or public Linear whose loaded parameters are retained.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.
        scheme: Explicit or policy-resolved low-precision dtype scheme.

    Returns:
        A ``LowPrecisionLinear`` sharing the source parameters and family provenance.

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
    if context.get("pp"):
        raise NotImplementedError(
            "Low-precision Linear training is not yet supported with pipeline parallelism."
        )
    try:
        strategy = build_linear_strategy(
            scheme,
            in_features=module.in_features,
            out_features=module.out_features,
        )
    except ValueError as error:
        raise ValueError(
            f"Low-precision Linear target {module_fqn!r} is invalid: {error}"
        ) from error
    converted = LowPrecisionLinear.from_linear(module, strategy=strategy)
    if info is not None:
        # Numerical replacement must not discard the owning family's layout contract.
        converted._hp_family_build_info = info  # pylint: disable=protected-access
    return converted


@module_replacement
def replace_mxfp8_linear(
    *, module: nn.Module, module_fqn: str, context: Mapping[str, Any],
) -> LowPrecisionLinear:
    """Bind the MXFP8 Dense strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear with feature dimensions divisible by 32.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.

    Returns:
        A low-precision Linear sharing the source parameters and training mode.
    """
    return replace_linear_with_policy(
        module=module,
        module_fqn=module_fqn,
        context=context,
        scheme=context.get("low_precision", _MXFP8_DENSE_SCHEME),
    )


@module_replacement
def replace_hif8_linear(
    *, module: nn.Module, module_fqn: str, context: Mapping[str, Any],
) -> LowPrecisionLinear:
    """Bind the HiFloat8 Dense strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear; MX block alignment is not required.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.

    Returns:
        A low-precision Linear sharing the source parameters and training mode.
    """
    return replace_linear_with_policy(
        module=module,
        module_fqn=module_fqn,
        context=context,
        scheme=_HIF8_DENSE_SCHEME,
    )


replace_mxfp8_linear.uses_quantization = True
replace_hif8_linear.uses_quantization = True

register_module_family(ModuleFamily(
    name="linear",
    baseline=Linear,
    variants={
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
            {"weight_format": "mxfp8", "act_format": "mxfp8", "is_fake_quantize": False, "fused": False},
            "mxfp8",
        ),
        VariantRule(
            {"weight_format": "hif8", "act_format": "hif8", "is_fake_quantize": False, "fused": False},
            "hif8",
        ),
    ),
))

__all__ = [
    "replace_hif8_linear",
    "replace_linear_with_policy",
    "replace_mxfp8_linear",
]
