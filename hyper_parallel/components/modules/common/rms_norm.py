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

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.models.replacement import module_replacement
from hyper_parallel.components.ops import rms_norm as _rms_norm, rms_norm_fp32_affine


class RMSNormModule(torch.nn.Module):
    """Selectable replacement for direct-scale RMSNorm."""

    @staticmethod
    def validate_settings(hidden_size: int, eps: float) -> None:
        """Validate normalization dimensions and epsilon at construction."""
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("RMSNorm hidden_size must be a positive integer")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise TypeError("RMSNorm eps must be a real scalar")
        if not isfinite(eps) or eps <= 0:
            raise ValueError("RMSNorm eps must be finite and positive")

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        """Initialize a direct-scale RMSNorm with the Transformers call signature.

        Args:
            hidden_size: Normalized width for direct construction.
            eps: Normalization epsilon for direct construction.
        """
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.validate_settings(self.hidden_size, self.eps)
        self.weight = torch.nn.Parameter(torch.ones(self.hidden_size))

    @property
    def variance_epsilon(self) -> float:
        """Expose the source-compatible, read-only alias for epsilon."""
        return self.eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply configured RMS normalization.

        Args:
            hidden_states: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by the module weight.
        """
        return _rms_norm(hidden_states, self.weight, self.eps)

    @staticmethod
    def initialization_rules() -> dict[str, init_rules.InitializationRule]:
        """The stored parameter is the direct scale."""
        return {"weight": init_rules.ones()}

    def reset_parameters(self) -> None:
        """Restore the direct scale after meta materialization."""
        torch.nn.init.ones_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Keep the direct-scale checkpoint representation unchanged."""
        return []


class OffsetRMSNormModule(torch.nn.Module):
    """Selectable RMSNorm retaining offset parameters and using ``1 + weight`` in FP32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize zero offsets with the Transformers call signature.

        Args:
            dim: Width of the normalized dimension.
            eps: Normalization epsilon.
        """
        super().__init__()
        self.eps = eps
        self.hidden_size = dim
        RMSNormModule.validate_settings(self.hidden_size, self.eps)
        self.weight = torch.nn.Parameter(torch.zeros(self.hidden_size))

    @staticmethod
    def initialization_rules() -> dict[str, init_rules.InitializationRule]:
        """Store zero so the effective scale starts at one."""
        return {"weight": init_rules.zeros()}

    def reset_parameters(self) -> None:
        """Restore zero offsets after meta materialization."""
        torch.nn.init.zeros_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Keep the source checkpoint's offset representation unchanged."""
        return []

    @property
    def variance_epsilon(self) -> float:
        """Expose the source-compatible, read-only alias for epsilon."""
        return self.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize and apply the effective scale in FP32 before restoring input dtype.

        Args:
            x: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by one plus the stored offset.
        """
        # Adding one in the parameter dtype would discard small BF16/FP16 offsets.
        scale = 1.0 + self.weight.float()
        return rms_norm_fp32_affine(x, scale, self.eps)


def _build_rms_norm(
    member: type[RMSNormModule], *, config: Any, module: torch.nn.Module | None,
    context: Mapping[str, Any], hidden_size: int | None = None, eps: float = 1e-6,
) -> RMSNormModule:
    """Construct the selected member or adopt a source layer's parameters."""
    del config, context
    if module is None:
        if hidden_size is None:
            raise ValueError("RMSNorm hidden_size must be a positive integer")
        return member(hidden_size, eps)
    if hidden_size is not None or eps != 1e-6:
        raise TypeError("RMSNorm hidden_size and eps are only used to construct a new layer")

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.nn.Parameter):
        raise TypeError("RMSNorm source module must expose an nn.Parameter weight")
    source_eps = getattr(module, "eps", None)
    if source_eps is None:
        source_eps = getattr(module, "variance_epsilon", None)
    if source_eps is None:
        raise TypeError("RMSNorm source module must expose eps or variance_epsilon")
    eps = float(source_eps)
    hidden_size = getattr(module, "hidden_size", weight.numel())
    if weight.ndim != 1:
        raise ValueError("RMSNorm source weight must be one-dimensional")
    member.validate_settings(hidden_size, eps)
    if hidden_size != weight.numel():
        raise ValueError("RMSNorm source hidden_size must match its weight size")

    result = member(hidden_size, eps)
    result.weight = weight
    result.train(module.training)
    return result


@module_replacement
def RMSNorm(  # pylint: disable=invalid-name
    hidden_size: int | None = None, eps: float = 1e-6, *, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> torch.nn.Module:
    """Build selectable RMSNorm from a width and epsilon or from a source layer."""
    return build_family(RMSNorm, hidden_size=hidden_size, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="rms_norm", baseline=RMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.RMSNormModule"},
    default_variant="base", member_builder=_build_rms_norm,
))


def _build_offset_rms_norm(
    member: type[OffsetRMSNormModule], *, config: Any, module: torch.nn.Module | None,
    context: Mapping[str, Any], dim: int | None = None, eps: float = 1e-6,
) -> OffsetRMSNormModule:
    """Construct the selected class and reuse the original offset weight on replacement."""
    del config, context
    if module is None:
        if dim is None:
            raise ValueError("OffsetRMSNorm dim must be a positive integer")
        return member(dim, eps)
    if dim is not None or eps != 1e-6:
        raise TypeError("OffsetRMSNorm dim and eps are only used to construct a new layer")

    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.nn.Parameter) or not hasattr(module, "eps"):
        raise TypeError("OffsetRMSNorm source module must expose weight and eps")
    eps = module.eps
    hidden_size = getattr(module, "hidden_size", weight.numel())
    if weight.ndim != 1:
        raise ValueError("OffsetRMSNorm source weight must be one-dimensional")
    RMSNormModule.validate_settings(hidden_size, eps)
    if hidden_size != weight.numel():
        raise ValueError("OffsetRMSNorm source hidden_size must match its weight size")

    result = member(hidden_size, eps)
    result.weight = weight
    result.train(module.training)
    return result


@module_replacement
def OffsetRMSNorm(  # pylint: disable=invalid-name
    dim: int | None = None, eps: float = 1e-6, *, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> torch.nn.Module:
    """Build selectable RMSNorm while retaining the source's offset parameters and state."""
    return build_family(OffsetRMSNorm, dim=dim, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="offset_rms_norm", baseline=OffsetRMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.OffsetRMSNormModule"},
    default_variant="base", member_builder=_build_offset_rms_norm,
))
