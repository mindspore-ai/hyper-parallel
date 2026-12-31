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
"""Dense and grouped projections with optional low-precision strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules.module_family import (
    FamilyRequest, build_family, get_family_build_info, get_family_construction_context,
)
from hyper_parallel.components.quantization.functional.base_gmm_func import GroupedLinear
from hyper_parallel.components.quantization.functional.base_linear_func import (
    LinearStrategy,
    _LinearFunction,
)
from hyper_parallel.components.quantization.quantizers.base import Quantizer
from hyper_parallel.models.replacement import module_replacement


def _adopt_linear_parameters(target: nn.Linear, source: nn.Linear) -> None:
    """Reuse source Linear parameters without temporary allocation."""
    nn.Module.__init__(target)  # pylint: disable=non-parent-init-called,unnecessary-dunder-call
    target.in_features = source.in_features
    target.out_features = source.out_features
    target.register_parameter("weight", source.weight)
    target.register_parameter("bias", source.bias)


def validate_groups(num_groups: int | None, out_features: int, bias: bool) -> None:
    """Check the flat output layout before allocating weights or initializing a strategy.

    Args:
        num_groups: Number of complete groups, or None for dense computation.
        out_features: Total output width.
        bias: Whether the projection has a bias.
    """
    if num_groups is None:
        return
    if (not isinstance(num_groups, int) or isinstance(num_groups, bool) or num_groups <= 0
            or out_features <= 0 or out_features % num_groups):
        raise ValueError("num_groups must be a positive integer dividing the total output width")
    if bias:
        raise ValueError("Grouped Linear requires bias=False")


@module_replacement
class Linear(nn.Linear):
    """Baseline dense or grouped projection with a flat checkpoint weight."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Only explicitly decorated constructors are public replacement targets."""
        super().__init_subclass__(**kwargs)
        cls._hp_module_replacement = False

    def __init__(
        self,
        module: nn.Linear | None = None,
        *,
        strategy: LinearStrategy | GroupedLinear | None = None,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        in_features: int | None = None,
        out_features: int | None = None,
        bias: bool = True,
        num_groups: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Create parameters from dimensions or reuse an existing Linear's parameters.

        Args:
            module: Optional source Linear whose Parameters and mode are retained.
            strategy: Optional dense or grouped low-precision strategy.
            module_fqn: Projection path used by family construction.
            context: Family construction context.
            in_features: Input width for direct construction.
            out_features: Output width for direct construction.
            bias: Whether to allocate a bias during direct construction.
            num_groups: Independent output groups, or None for dense computation.
            device: Parameter allocation device, including meta.
            dtype: Floating-point parameter allocation dtype.
        """
        del module_fqn, context
        if module is not None:
            if in_features is not None or out_features is not None:
                raise ValueError("Linear accepts either a source module or feature dimensions")
            if num_groups is None:
                num_groups = getattr(module, "num_groups", None)
            validate_groups(num_groups, module.out_features, module.bias is not None)
            _adopt_linear_parameters(self, module)
            self.train(module.training)
            if strategy is None and isinstance(module, Linear):
                strategy = module.strategy
            if hasattr(module, "_hp_linear_rule"):
                self._hp_linear_rule = module._hp_linear_rule
        else:
            if in_features is None or out_features is None:
                raise ValueError("Linear direct construction requires in_features and out_features")
            validate_groups(num_groups, out_features, bias)
            super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.num_groups = num_groups
        if strategy is not None:
            self._validate_strategy(strategy, num_groups)
            self._hp_linear_compute_kind = "npu_quant"
        self.strategy = strategy

    @staticmethod
    def _validate_strategy(strategy: LinearStrategy | GroupedLinear, num_groups: int | None) -> None:
        """Require a plain strategy so module registration stays unchanged."""
        expected = LinearStrategy if num_groups is None else GroupedLinear
        if isinstance(strategy, nn.Module) or not isinstance(strategy, expected):
            raise TypeError(f"strategy must be a non-Module {expected.__name__} instance")

    def quantized_parameter_specs(self) -> tuple[tuple[str, Quantizer, str], ...]:
        """Declare persistent row-wise weights only for a selected low-precision strategy."""
        if self.strategy is None:
            return ()
        quantizer = getattr(self.strategy, "weight_quantizer", None)
        if quantizer is None:
            quantizer = self.strategy.quantizer
        return (("weight", quantizer, "row"),)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Apply the selected computation to the current managed parameters."""
        return self.project(input, self.weight, self.bias)

    def project(
        self, inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run a projection with explicit operands, including local or detached weight views.

        Args:
            inputs: Activations with the input feature dimension last.
            weight: Materialized projection weight.
            bias: Optional additive bias for dense projections.
        """
        if self.num_groups is None:
            if self.strategy is None:
                return F.linear(inputs, weight, bias)  # pylint: disable=not-callable
            output = _LinearFunction.apply(inputs, weight, self.strategy)
            return output if bias is None else output + bias
        if bias is not None:
            raise ValueError("Grouped Linear requires bias=False")
        rows = self.out_features // self.num_groups
        if self.strategy is not None:
            return self.strategy.project_groups(inputs, weight, rows)
        groups, remainder = divmod(weight.shape[0], rows)
        width = weight.shape[1]
        if not groups or remainder or inputs.shape[-2:] != (groups, width):
            raise ValueError("Grouped projection requires [..., local_groups, in_features] inputs")
        weight = weight.reshape(groups, rows, width).to(inputs.dtype)
        grouped = inputs.reshape(-1, groups, width).transpose(0, 1)
        projected = torch.bmm(grouped, weight.transpose(1, 2))
        return projected.transpose(0, 1).reshape(*inputs.shape[:-1], rows)

    @classmethod
    def from_shape(
        cls, in_features: int, out_features: int, bias: bool = True, *,
        name: str = "", module_fqn: str | None = None,
        context: Mapping[str, Any] | None = None,
        device: torch.device | str | None = None, dtype: torch.dtype | None = None,
        low_precision_supported: bool = True, num_groups: int | None = None,
    ) -> nn.Linear:
        """Construct the dense or grouped family member selected by a context path rule.

        Args:
            in_features: Input feature count.
            out_features: Output feature count.
            bias: Whether the projection owns a bias.
            name: Relative projection path inside the enclosing family.
            module_fqn: Explicit full path; otherwise inherited from the enclosing family.
            context: Explicit context; otherwise inherited from the enclosing family.
            device: Parameter allocation device, including meta.
            dtype: Parameter allocation dtype.
            low_precision_supported: Whether this call site supports low precision.
            num_groups: With bias=False, project [..., G, K] to [..., G, out_features / G].

        Returns:
            A newly allocated plain or strategy-bound Linear.
        """
        return cls._build(name, module_fqn, context, low_precision_supported, num_groups,
                          in_features=in_features, out_features=out_features, bias=bias, device=device, dtype=dtype)

    @classmethod
    def from_linear(
        cls, module: nn.Linear, *, num_groups: int | None = None, name: str = "", module_fqn: str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> nn.Linear:
        """Adopt a dense or grouped source without allocating or initializing its parameters.

        Args:
            module: Source Linear whose parameters are shared.
            num_groups: Groups stored in the flat output dimension.
            name: Relative projection name inside the enclosing family.
            module_fqn: Explicit full projection path.
            context: Optional precision policy and topology.
        """
        if num_groups is None:
            num_groups = getattr(module, "num_groups", None)
        validate_groups(num_groups, module.out_features, module.bias is not None)
        if getattr(module, "num_groups", None) not in (None, num_groups):
            raise ValueError("Cannot change the group count of an existing grouped Linear")
        return cls._build(name, module_fqn, context, True, num_groups, module=module)

    @classmethod
    def _build(cls, name, module_fqn, context, low_precision_supported, num_groups, **options):
        """Resolve a single family policy for both allocation and source adoption."""
        parent_fqn, inherited = get_family_construction_context()
        context = inherited if context is None else context
        if module_fqn is None:
            module_fqn = ".".join(part for part in (parent_fqn, name) if part)
        policy = context.get("low_precision")
        resolver = getattr(policy, "resolve_linear_scheme", None)
        scheme = resolver(module_fqn) if resolver is not None else None
        model_policy = context.get("model_low_precision")
        if model_policy is not None and model_policy is not policy:
            global_scheme = model_policy.resolve_linear_scheme(module_fqn)
            if scheme is not None and global_scheme is not None:
                raise ValueError(f"Conflicting low-precision policies for Linear {module_fqn!r}")
            scheme = scheme or global_scheme
        source = options.pop("module", None)
        if (isinstance(source, Linear) and source.num_groups == num_groups
                and (scheme is None or getattr(source, "_hp_linear_rule", None) == scheme)):
            if isinstance(source, cls):
                return source
            if source.strategy is not None:
                # Retain the exact quantizers already attached to a selected source.
                result = cls(module=source)
                info = get_family_build_info(source)
                if info is not None and info.request.target is Linear:
                    result._hp_family_build_info = replace(info, request=replace(info.request, member_cls=cls))
                return result
        selectors = {}
        if scheme is not None:
            if not low_precision_supported:
                raise ValueError(f"Linear {module_fqn!r} has a specialized computation or communication contract")
            if context.get("pp"):
                raise NotImplementedError(
                    "Low-precision Linear training is not yet supported with pipeline parallelism."
                )
            context = {**context, "linear_scheme": scheme}
            selectors = {"weight_format": scheme.weight_format, "act_format": scheme.act_format,
                         "is_fake_quantize": scheme.is_fake_quantize}
        request = FamilyRequest(Linear, {**options, "num_groups": num_groups, **selectors}, member_cls=cls)
        result = build_family(request, module=source, module_fqn=module_fqn, context=context)
        if scheme is not None:
            result._hp_linear_rule = scheme  # pylint: disable=protected-access
        return result


class LowPrecisionLinear(Linear):
    """Compatibility type for callers that explicitly construct a strategy-bound projection."""

    def __init__(
        self, in_features: int | None = None, out_features: int | None = None, bias: bool = True, *,
        strategy: LinearStrategy | GroupedLinear, num_groups: int | None = None, module: nn.Linear | None = None,
        device: torch.device | str | None = None, dtype: torch.dtype | None = None,
    ) -> None:
        """Retain the positional constructor used by existing low-precision callers."""
        if strategy is None:
            raise TypeError("LowPrecisionLinear requires a strategy")
        super().__init__(module=module, in_features=in_features, out_features=out_features, bias=bias,
                         strategy=strategy, num_groups=num_groups, device=device, dtype=dtype)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, *, strategy: LinearStrategy | GroupedLinear, num_groups: int | None = None,
    ) -> "LowPrecisionLinear":
        """Bind an explicit strategy without initializing new parameters.

        Args:
            linear: Source projection.
            strategy: Selected low-precision computation.
            num_groups: Optional flat weight group count.
        """
        return cls(module=linear, strategy=strategy, num_groups=num_groups)


__all__ = ["Linear", "LowPrecisionLinear"]
