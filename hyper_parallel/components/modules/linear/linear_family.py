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
import logging
from typing import Any

from torch import nn

from hyper_parallel.components.modules.linear.linear import (
    Linear,
    LowPrecisionLinear,
    _resolve_weight_quantizer,
    _validate_tp_options,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    SelectorSpec,
    VariantRule,
    get_family_build_info,
    register_module_family,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.linear_strategy_factory import build_linear_strategy
from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole, ParameterClassifier
from hyper_parallel.models.replacement import module_replacement

logger = logging.getLogger(__name__)

_MXFP8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="mxfp8", act_format="mxfp8")
_HIF8_DENSE_SCHEME = LowPrecisionDtypeScheme(weight_format="hif8", act_format="hif8")
_COLWISE_ROLES = (
    ParamRole.COLWISE,
    ParamRole.LM_HEAD,
    ParamRole.FUSED_QKV,
    ParamRole.FUSED_GATE_UP,
)
_ROWWISE_SHARED_EXPERT_MARKERS = ("w2", "down_proj", "down.")


def _positive_parallel_degree(value: Any, name: str) -> int:
    """Normalize an optional parallel degree from build context."""
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _infer_tp_shard_dim(
    module_fqn: str,
    context: Mapping[str, Any],
    *,
    has_family_owner: bool,
) -> int | None:
    """Infer generic ShardingPlanner TP weight shard axis when not explicitly supplied."""
    if has_family_owner or not module_fqn:
        return None
    model_spec = context.get("model_spec")
    rules_provider = getattr(model_spec, "sharding_rules", None)
    overrides = rules_provider() if callable(rules_provider) else None
    param_fqn = f"{module_fqn}.weight"
    role = ParameterClassifier().classify_param(param_fqn, overrides)
    if role in _COLWISE_ROLES:
        return 0
    if role == ParamRole.ROWWISE:
        return 1
    if role == ParamRole.SHARED_EXPERT:
        lowered = param_fqn.lower()
        return 1 if any(marker in lowered for marker in _ROWWISE_SHARED_EXPERT_MARKERS) else 0
    return None


def _resolve_tp_local_features(
    module: nn.Linear,
    *,
    module_fqn: str,
    context: Mapping[str, Any],
    tp_shard_dim: int | None,
    has_family_owner: bool,
) -> tuple[int, int]:
    """Compute post-TP local (in_features, out_features) for pre-sharding tile validation."""
    tp_size = _positive_parallel_degree(context.get("tp_size", 1), "tp_size")
    if tp_size == 1:
        return module.in_features, module.out_features
    effective_dim = (
        _infer_tp_shard_dim(module_fqn, context, has_family_owner=has_family_owner)
        if tp_shard_dim is None
        else tp_shard_dim
    )
    if effective_dim == 0:
        if module.out_features % tp_size != 0:
            raise ValueError(
                f"out_features={module.out_features} is not divisible by tp_size={tp_size}"
            )
        return module.in_features, module.out_features // tp_size
    if effective_dim == 1:
        if module.in_features % tp_size != 0:
            raise ValueError(
                f"in_features={module.in_features} is not divisible by tp_size={tp_size}"
            )
        return module.in_features // tp_size, module.out_features
    return module.in_features, module.out_features


def _resolve_dp_shard_size(context: Mapping[str, Any]) -> int:
    """Resolve active FSDP shard degree from context or attached MeshContext."""
    if "dp_shard_size" in context and context["dp_shard_size"] is not None:
        return _positive_parallel_degree(context["dp_shard_size"], "dp_shard_size")
    mesh_context = context.get("mesh")
    return _positive_parallel_degree(getattr(mesh_context, "dp_shard_size", 1), "dp_shard_size")


def _validate_fsdp_row_alignment(strategy: Any, local_out_features: int, context: Mapping[str, Any]) -> None:
    """Check FSDP persistent-weight row-tile alignment (e.g. MX_SCALE_TILE=64) when FSDP is active."""
    dp_shard_size = _resolve_dp_shard_size(context)
    if dp_shard_size <= 1:
        return
    quantizer = _resolve_weight_quantizer(strategy)
    block_size = getattr(quantizer, "parameter_shard_block_size", 1)
    if block_size > 1 and local_out_features % block_size != 0:
        raise ValueError(
            f"local out_features={local_out_features} must be divisible by FSDP block_size={block_size} "
            f"when dp_shard_size={dp_shard_size} > 1."
        )


def replace_linear_with_policy(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
    scheme: LowPrecisionDtypeScheme | LowPrecisionConfig | None,
    fallback: bool = False,
    tp_shard_dim: int | None = None,
) -> nn.Module:
    """Bind a compute strategy to a supported Linear while retaining its layout owner.

    Args:
        module: Exact nn.Linear or public Linear whose loaded parameters are retained.
        module_fqn: Module path for diagnostics and TP role inference.
        context: Replacement context containing parallel topology.
        scheme: Explicit or policy-resolved low-precision dtype scheme.
        fallback: Retain the unquantized Linear when post-sharding dimensions miss MX alignment.
        tp_shard_dim: Explicit TP weight shard dimension (0 for Colwise, 1 for Rowwise, None to infer).

    Returns:
        A ``LowPrecisionLinear`` sharing the source parameters, or ``module`` on alignment fallback.

    Raises:
        TypeError: The source or options do not match the supported contract.
        ValueError: The source has already entered distributed execution or misses required alignment.
    """
    _validate_tp_options(fallback=fallback, tp_shard_dim=tp_shard_dim)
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
        local_in_features, local_out_features = _resolve_tp_local_features(
            module,
            module_fqn=module_fqn,
            context=context,
            tp_shard_dim=tp_shard_dim,
            has_family_owner=info is not None,
        )
        strategy = build_linear_strategy(
            scheme,
            in_features=local_in_features,
            out_features=local_out_features,
        )
        _validate_fsdp_row_alignment(strategy, local_out_features, context)
    except ValueError as error:
        if fallback:
            logger.info(
                "Skipping low-precision replacement for Linear %r and falling back to high precision: %s",
                module_fqn,
                error,
            )
            return module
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
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
    fallback: bool = False,
    tp_shard_dim: int | None = None,
) -> nn.Module:
    """Bind the MXFP8 Dense strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear with post-TP dimensions divisible by 32.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.
        fallback: Retain the unquantized Linear when post-sharding dimensions miss MX alignment.
        tp_shard_dim: Optional explicit TP weight shard dimension (0 or 1).

    Returns:
        A low-precision Linear sharing the source parameters, or ``module`` when fallback triggers.
    """
    return replace_linear_with_policy(
        module=module,
        module_fqn=module_fqn,
        context=context,
        scheme=_MXFP8_DENSE_SCHEME,
        fallback=fallback,
        tp_shard_dim=tp_shard_dim,
    )


@module_replacement
def replace_hif8_linear(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
    fallback: bool = False,
    tp_shard_dim: int | None = None,
) -> nn.Module:
    """Bind the HiFloat8 Dense strategy selected by the Linear Family rule.

    Args:
        module: Exact nn.Linear or public Linear; MX block alignment is not required.
        module_fqn: Module path for diagnostics.
        context: Replacement context containing parallel topology.
        fallback: Accepted for family uniformity when TP divisibility fails.
        tp_shard_dim: Optional explicit TP weight shard dimension (0 or 1).

    Returns:
        A low-precision Linear sharing the source parameters, or ``module`` when fallback triggers.
    """
    return replace_linear_with_policy(
        module=module,
        module_fqn=module_fqn,
        context=context,
        scheme=_HIF8_DENSE_SCHEME,
        fallback=fallback,
        tp_shard_dim=tp_shard_dim,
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
