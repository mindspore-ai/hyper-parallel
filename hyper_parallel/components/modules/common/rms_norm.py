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
from hyper_parallel.components.modules._sharding import replicated_parameter_sharding
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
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
    if x.device.type != "npu":
        values = x.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
        return (normalized * weight.float()).to(x.dtype)
    # CPU/meta family construction must not require the optional NPU extension.
    from hyper_parallel.components.functional.rms_norm import rms_norm  # pylint: disable=C0415

    return rms_norm(x, weight, eps)


def _apply_rms_norm(x, weight, eps, cast_order, use_fused_ops):
    """Apply the source rounding boundary while sharing the upstream fused operator."""
    if use_fused_ops:
        if cast_order == "before_weight":
            return _rms_norm(x, torch.ones_like(weight, dtype=x.dtype), eps) * weight
        return _rms_norm(x.float(), weight.float(), eps).to(x.dtype)
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    if cast_order == "before_weight":
        return weight * normalized.to(x.dtype)
    return (normalized * weight.float()).to(x.dtype)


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
            cast_order = "after_weight"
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
    """NPU-accelerated replacement for direct-scale RMSNorm."""

    def __init__(
        self,
        *,
        hidden_size: int | None = None,
        eps: float = 1e-6,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        cast_order: str | None = None,
        use_fused_ops: bool = True,
        fp32_weight: bool | None = None,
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
        self._set_policy(module, cast_order, fp32_weight)
        if not isinstance(use_fused_ops, bool):
            raise TypeError("use_fused_ops must be bool")
        self.use_fused_ops = use_fused_ops
        del module_fqn, context
        if module is not None:
            if isinstance(module, OffsetRMSNormModule):
                raise ValueError("Direct RMSNorm cannot adopt a unit-offset scale")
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
            if self.fp32_weight and module.weight.dtype != torch.float32:
                raise ValueError("fp32_weight source must already own an FP32 scale")
            self.weight = module.weight
            self.train(module.training)
            return
        _validate_rms_settings(self.hidden_size, self.eps)
        dtype = torch.float32 if self.fp32_weight else None
        self.weight = torch.nn.Parameter(torch.ones(self.hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply NPU-accelerated RMS normalization.

        Args:
            hidden_states: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by the module weight.
        """
        return _apply_rms_norm(hidden_states, self.weight, self.eps, self.rms_norm_cast_order, self.use_fused_ops)

    def reset_parameters(self) -> None:
        """Restore the direct scale after meta materialization."""
        torch.nn.init.ones_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Keep the direct-scale checkpoint representation unchanged."""
        return []


class OffsetRMSNormModule(_RMSNormPolicy):
    """NPU RMSNorm retaining offset parameters and using ``1 + weight`` in FP32."""

    def __init__(
        self,
        *,
        hidden_size: int | None = None,
        eps: float = 1e-6,
        module: torch.nn.Module | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        cast_order: str | None = None,
        use_fused_ops: bool = True,
        fp32_weight: bool | None = None,
    ) -> None:
        """Initialize zero offsets or reuse a unit-offset source module's parameter."""
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self._set_policy(module, cast_order, fp32_weight)
        if not isinstance(use_fused_ops, bool):
            raise TypeError("use_fused_ops must be bool")
        self.use_fused_ops = use_fused_ops
        del module_fqn, context
        if module is None:
            _validate_rms_settings(self.hidden_size, self.eps)
            dtype = torch.float32 if self.fp32_weight else None
            self.weight = torch.nn.Parameter(torch.zeros(self.hidden_size, dtype=dtype))
            return
        if isinstance(module, RMSNormModule):
            raise ValueError("Unit-offset RMSNorm cannot adopt a direct scale")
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
        if self.fp32_weight and module.weight.dtype != torch.float32:
            raise ValueError("fp32_weight source must already own an FP32 scale")
        self.weight = module.weight
        self.train(module.training)

    def reset_parameters(self) -> None:
        """Restore zero offsets after meta materialization."""
        torch.nn.init.zeros_(self.weight)

    def make_transforms(self) -> list[WeightConverter]:
        """Keep the source checkpoint's offset representation unchanged."""
        return []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize and apply the effective scale in FP32 before restoring input dtype.

        Args:
            x: Input activations normalized over their final dimension.

        Returns:
            Normalized activations scaled by one plus the stored offset.
        """
        # Adding one in the parameter dtype would discard small BF16/FP16 offsets.
        scale = 1.0 + self.weight.float()
        return _apply_rms_norm(x, scale, self.eps, self.rms_norm_cast_order, self.use_fused_ops)


def _rms_norm_sharding(*, module: torch.nn.Module, module_fqn: str, member: Any,
                       context: Any) -> ModuleShardingSpec:
    """Replicate the scale and forward the caller's token layout without communication."""
    layout = replicated_parameter_sharding(module=module, module_fqn=module_fqn, member=member, context=context)
    tokens = dict(layout.params["weight"])
    if "cp" in tokens:
        tokens["cp"] = Shard(1)
    if "tp" in tokens and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    input_name = "x" if isinstance(module, OffsetRMSNormModule) else "hidden_states"
    layout.in_src, layout.in_dst = {input_name: dict(tokens)}, {input_name: dict(tokens)}
    layout.out_src, layout.out_dst = {"output": dict(tokens)}, {"output": dict(tokens)}
    layout.is_boundary = True
    return layout


def _norm_options(cast_order, use_fused_ops, fp32_weight):
    """Keep optional policies out of requests that use the upstream defaults."""
    options = {"cast_order": cast_order, "fp32_weight": fp32_weight}
    if use_fused_ops is not True:
        options["use_fused_ops"] = use_fused_ops
    return {name: value for name, value in options.items() if value is not None}


@module_replacement
def RMSNorm(  # pylint: disable=invalid-name
    *, hidden_size: int | None = None, eps: float = 1e-6, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
    cast_order: str | None = None, use_fused_ops: bool = True, fp32_weight: bool | None = None,
) -> torch.nn.Module:
    """Build fused RMSNorm from explicit dimensions or a source module."""
    options = _norm_options(cast_order, use_fused_ops, fp32_weight)
    return build_family(RMSNorm, hidden_size=hidden_size, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh, **options)


register_module_family(ModuleFamily(
    name="rms_norm", baseline=RMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.RMSNormModule"},
    default_variant="base",
    sharding=_rms_norm_sharding,
    dispatch_through=True,
    allow_parent_sharding=True,
))


@module_replacement
def OffsetRMSNorm(  # pylint: disable=invalid-name
    *, hidden_size: int | None = None, eps: float = 1e-6, module: torch.nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
    cast_order: str | None = None, use_fused_ops: bool = True, fp32_weight: bool | None = None,
) -> torch.nn.Module:
    """Build fused RMSNorm while retaining the source's offset parameters and state."""
    options = _norm_options(cast_order, use_fused_ops, fp32_weight)
    return build_family(OffsetRMSNorm, hidden_size=hidden_size, eps=eps, module=module,
                        module_fqn=module_fqn, context=context, mesh=mesh, **options)


register_module_family(ModuleFamily(
    name="offset_rms_norm", baseline=OffsetRMSNorm,
    variants={"base": "hyper_parallel.components.modules.common.rms_norm.OffsetRMSNormModule"},
    default_variant="base",
    sharding=_rms_norm_sharding,
    dispatch_through=True,
    allow_parent_sharding=True,
))
