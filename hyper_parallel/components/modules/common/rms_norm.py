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
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.models.replacement import module_replacement


def _validate_rms_settings(hidden_size: int, eps: float) -> None:
    """Validate normalization dimensions and epsilon at construction."""
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("RMSNorm hidden_size must be a positive integer")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError("RMSNorm eps must be a real scalar")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm eps must be finite and positive")


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Load the optional NPU functional only when executing normalization."""
    # CPU/meta family construction must not require the optional NPU extension.
    from hyper_parallel.components.functional.rms_norm import rms_norm  # pylint: disable=C0415

    return rms_norm(x, weight, eps)


class RMSNormModule(torch.nn.Module):
    """NPU-accelerated replacement for direct-scale RMSNorm."""

    def __init__(
        self,
        *,
        hidden_size: int | None = None,
        eps: float = 1e-6,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Build a direct-scale RMSNorm or replace an existing module.

        Args:
            hidden_size: Normalized width for direct construction.
            eps: Normalization epsilon for direct construction.
            module: Optional source module whose parameter layout is preserved.
            module_fqn: Fully qualified source-module name supplied by replacement.
            context: Replacement context supplied by Trainer.

        Raises:
            TypeError: If the source module does not expose a supported RMSNorm contract.
            ValueError: If the resolved width or epsilon is invalid.
        """
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        del module_fqn, context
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
            self.hidden_size = getattr(module, "hidden_size", module.weight.numel())
            if module.weight.ndim != 1:
                raise ValueError("RMSNorm source weight must be one-dimensional")
            _validate_rms_settings(self.hidden_size, self.eps)
            if self.hidden_size != module.weight.numel():
                raise ValueError("RMSNorm source hidden_size must match its weight size")
            self.weight = module.weight
            self.train(module.training)
            return
        _validate_rms_settings(self.hidden_size, self.eps)
        self.weight = torch.nn.Parameter(torch.ones(self.hidden_size))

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
        hidden_size: int | None = None,
        eps: float = 1e-6,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Build a direct-scale RMSNorm from a unit-offset source module."""
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        del module_fqn, context
        if module is None:
            _validate_rms_settings(self.hidden_size, self.eps)
            self.weight = torch.nn.Parameter(torch.ones(self.hidden_size))
            return
        if not isinstance(getattr(module, "weight", None), torch.nn.Parameter) or not hasattr(module, "eps"):
            raise TypeError(
                "OffsetRMSNorm source module must expose weight and eps"
            )
        self.eps = module.eps
        self.hidden_size = getattr(module, "hidden_size", module.weight.numel())
        if module.weight.ndim != 1:
            raise ValueError("OffsetRMSNorm source weight must be one-dimensional")
        _validate_rms_settings(self.hidden_size, self.eps)
        if self.hidden_size != module.weight.numel():
            raise ValueError("OffsetRMSNorm source hidden_size must match its weight size")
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
    *, hidden_size: int | None = None, eps: float = 1e-6, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> torch.nn.Module:
    """Build fused RMSNorm from explicit dimensions or a source module."""
    return build_family(RMSNorm, hidden_size=hidden_size, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="rms_norm", baseline=RMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.RMSNormModule"},
    default_variant="base",
))


@module_replacement
def OffsetRMSNorm(  # pylint: disable=invalid-name
    *, hidden_size: int | None = None, eps: float = 1e-6, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> torch.nn.Module:
    """Build the fused RMSNorm family, converting source offsets to direct scales."""
    return build_family(OffsetRMSNorm, hidden_size=hidden_size, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="offset_rms_norm", baseline=OffsetRMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.OffsetRMSNormModule"},
    default_variant="base",
))
