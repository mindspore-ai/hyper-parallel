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
"""Root mean square normalization module."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

import torch

from hyper_parallel.components.checkpoint.conversion_ops import AddScalar
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.modules.family import SelectorSpec
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.models.replacement import module_replacement


def _validate_rms_settings(hidden_size: int, eps: float) -> None:
    """Validate normalization dimensions and epsilon at construction."""
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("RMSNorm hidden_size must be a positive integer")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("RMSNorm eps must be a real scalar")
    if not isfinite(eps) or eps <= 0:
<<<<<<< HEAD
        raise ValueError("RMSNormModule eps must be finite and positive")


def _hf_scale_kind(source: Any) -> str | None:
    """Recognize audited HF parameter representations in the source conversion owner."""
    source_type = type(source)
    if not source_type.__module__.startswith("transformers.models."):
        return None
    if source_type.__name__ in ("Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"):
        return "offset"
    if source_type.__name__ in ("Qwen3RMSNorm", "Qwen3MoeRMSNorm", "Qwen2MoeRMSNorm",
                                "Qwen3VLMoeTextRMSNorm", "DeepseekV2RMSNorm", "DeepseekV3RMSNorm", "DeepseekV32RMSNorm",
                                "KimiLinearRMSNorm",
                                "DeepseekV4RMSNorm"):
        return "direct"
    return None


class _RMSNormPolicy(torch.nn.Module):
    """Declare rounding order and optional FP32 scale ownership at construction."""

    @property

    def variance_epsilon(self) -> float:
        """Expose the source normalization epsilon to fused residual computations."""
        return self.eps

    def _set_policy(self, source: Any, cast_order: str | None, fp32_weight: bool | None) -> None:
        """Resolve source rounding order and FP32 scale ownership."""
        if cast_order is None:
            cast_order = getattr(source, "rms_norm_cast_order", None)
        if cast_order is None:
            # Native models can declare FP32 multiplication explicitly; adopted HF scales retain source rounding.
            cast_order = "before_weight" if _hf_scale_kind(source) == "direct" else "after_weight"
        if cast_order not in ("before_weight", "after_weight"):
            raise ValueError("cast_order must be before_weight or after_weight")
        if fp32_weight is None:
            fp32_weight = getattr(source, "fp32_weight", False)
        if not isinstance(fp32_weight, bool):
            raise TypeError("fp32_weight must be bool")
        self.rms_norm_cast_order = cast_order
        self.fp32_weight = fp32_weight
        self.fp32_parameter_names = ("weight",) if fp32_weight else ()

    def _apply(self, fn: Any, recurse: bool = True) -> _RMSNormPolicy:
        """Preserve declared FP32 parameters and gradients during conversion."""
        if not self.fp32_weight:
            return super()._apply(fn, recurse=recurse)
        protected = {id(self.weight)}
        if self.weight.grad is not None:
            protected.add(id(self.weight.grad))

        def preserve_scale(tensor: torch.Tensor) -> torch.Tensor:
            """Retain the declared scale and gradient precision during module conversion."""
            converted = fn(tensor)
            if id(tensor) not in protected or converted.dtype == torch.float32:
                return converted
            return (converted.float() if tensor.is_meta
                    else tensor.to(device=converted.device, dtype=torch.float32))

        return super()._apply(preserve_scale, recurse=recurse)


class RMSNormModule(_RMSNormPolicy):
    """NPU-fused direct-scale RMSNorm with source-compatible precision and state."""
=======
        raise ValueError("RMSNorm eps must be finite and positive")


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Load the optional NPU functional only when executing normalization."""
    # CPU/meta family construction must not require the optional NPU extension.
    from hyper_parallel.components.functional.rms_norm import rms_norm  # pylint: disable=C0415

    return rms_norm(x, weight, eps)


class RMSNormModule(torch.nn.Module):
    """NPU-accelerated replacement for direct-scale RMSNorm."""
>>>>>>> e50a3210 (rms_norm module refactoring)

    def __init__(
        self,
        *,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        config: Any = None,
    ) -> None:
        """Build a direct-scale RMSNorm or replace an existing module.

        Args:
            module: Optional source module whose parameter layout is preserved.
            module_fqn: Fully qualified source-module name supplied by replacement.
            context: Replacement context supplied by Trainer.
            config: Model-owned configuration with hidden_size and eps.

        Raises:
            TypeError: If the source module does not expose a supported RMSNorm contract.
            ValueError: If exactly one of config or module is not supplied.
        """
        super().__init__()
        del module_fqn, context
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        if module is not None:
            if not isinstance(getattr(module, "weight", None), torch.nn.Parameter):
                raise TypeError("RMSNorm source module must expose an nn.Parameter weight")
            source_eps = getattr(module, "eps", None)
            if source_eps is None:
                source_eps = getattr(module, "variance_epsilon", None)
            if source_eps is None:
                raise TypeError(
                    "RMSNorm source module must expose eps or variance_epsilon"
                )
            self.eps = float(source_eps)
            if module.weight.ndim != 1:
                raise ValueError("RMSNorm source weight must be one-dimensional")
            _validate_rms_settings(module.weight.numel(), self.eps)
            self.weight = module.weight
            self.train(module.training)
            return
        _validate_rms_settings(config.hidden_size, config.eps)
        self.eps = config.eps
        self.weight = torch.nn.Parameter(torch.ones(config.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply NPU-accelerated RMS normalization.

        Args:
            hidden_states: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by the module weight.
        """
        return _rms_norm(hidden_states, self.weight, self.eps)

    def reset_parameters(self) -> None:
        """Restore the direct scale after meta materialization."""
        torch.nn.init.ones_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Keep the direct-scale checkpoint representation unchanged."""
        return []


class OffsetRMSNormModule(torch.nn.Module):
    """High-performance replacement for RMSNorm using ``1 + weight``."""

    def __init__(
        self,
        *,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        config: Any = None,
    ) -> None:
        """Build a direct-scale RMSNorm from a unit-offset source module."""
        super().__init__()
        del module_fqn, context
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        if config is not None:
            _validate_rms_settings(config.hidden_size, config.eps)
            self.eps = config.eps
<<<<<<< HEAD
            _validate_rms_settings(config.hidden_size, self.eps)
            self.weight = torch.nn.Parameter(torch.zeros(
                config.hidden_size, dtype=torch.float32 if self.fp32_weight else None))
        else:
            self._adopt_source(module)

    def _adopt_source(self, module: torch.nn.Module) -> None:
        """Validate offset ownership and convert only an explicitly declared direct scale."""
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 1:
            raise TypeError("offset source must expose a one-dimensional Parameter weight")
        self.eps = module.eps
        _validate_rms_settings(weight.numel(), self.eps)
        if self.fp32_weight and weight.dtype != torch.float32:
            raise ValueError("fp32_weight source must already own an FP32 offset")
        if self.source_representation == "scale":
            if isinstance(module, OffsetRMSNormModule) or _hf_scale_kind(module) == "offset":
                raise ValueError("offset source must not be declared as a direct scale")
            weight = torch.nn.Parameter(weight.detach() - 1.0, requires_grad=weight.requires_grad)
        self.weight = weight
=======
            self.weight = torch.nn.Parameter(torch.ones(config.hidden_size))
            return
        if not isinstance(getattr(module, "weight", None), torch.nn.Parameter) or not hasattr(module, "eps"):
            raise TypeError(
                "OffsetRMSNorm source module must expose weight and eps"
            )
        self.eps = module.eps
        if module.weight.ndim != 1:
            raise ValueError("OffsetRMSNorm source weight must be one-dimensional")
        _validate_rms_settings(module.weight.numel(), self.eps)
        if isinstance(module, OffsetRMSNormModule):
            self.weight = module.weight
            self.train(module.training)
            return
        weight = (
            torch.empty_like(module.weight)
            if module.weight.is_meta
            else module.weight.detach() + 1.0
        )
        self.weight = torch.nn.Parameter(
            weight,
            requires_grad=module.weight.requires_grad,
        )
>>>>>>> e50a3210 (rms_norm module refactoring)
        self.train(module.training)

    def reset_parameters(self) -> None:
        """Initialize the direct scale used by randomly initialized models."""
        torch.nn.init.ones_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Convert the unit-offset weight to the NPU operator's direct scale."""
        return [
            WeightConverter(
                source_patterns=["weight"],
                target_patterns="weight",
                operations=[AddScalar(1.0)],
            )
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply unit-offset RMSNorm with the NPU operator.

        Args:
            x: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by the converted direct scale.
        """
        return _rms_norm(x, self.weight, self.eps)


@module_replacement
def RMSNorm(  # pylint: disable=invalid-name
    *, config: Any = None, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
    use_fused_ops: bool = True,
) -> torch.nn.Module:
    """Build the fused direct-scale RMSNorm family from config or a source module."""
    return build_family(RMSNorm, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, use_fused_ops=use_fused_ops)


register_module_family(ModuleFamily(
    name="rms_norm", baseline=RMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.RMSNormModule"},
    selector_specs={"use_fused_ops": SelectorSpec(bool, True)},
    default_variant="base",
))


@module_replacement
def OffsetRMSNorm(  # pylint: disable=invalid-name
    *, config: Any = None, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
    use_fused_ops: bool = True,
) -> torch.nn.Module:
    """Build the fused RMSNorm family, converting source offsets to direct scales."""
    return build_family(OffsetRMSNorm, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, use_fused_ops=use_fused_ops)


register_module_family(ModuleFamily(
    name="offset_rms_norm", baseline=OffsetRMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.OffsetRMSNormModule"},
    selector_specs={"use_fused_ops": SelectorSpec(bool, True)},
    default_variant="base",
))
