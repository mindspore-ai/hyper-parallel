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
"""Dense Linear replacement baseline and strategy-bound low-precision Linear."""

from __future__ import annotations

import weakref
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch._C import _are_functorch_transforms_active
from torch._C._functorch import is_legacy_batchedtensor
from torch.nn import functional as F

from hyper_parallel.components.quantization.functional.base_linear_func import (
    LinearStrategy,
    _LinearFunction,
)
from hyper_parallel.components.quantization.quantizers.base import Quantizer
from hyper_parallel.core.fully_shard.extension import PaddedGradient
from hyper_parallel.models.replacement import module_replacement


def _adopt_linear_parameters(target: nn.Linear, source: nn.Linear) -> None:
    """Reuse source Linear parameters without temporary allocation."""
    nn.Module.__init__(target)  # pylint: disable=non-parent-init-called,unnecessary-dunder-call
    target.in_features = source.in_features
    target.out_features = source.out_features
    target.register_parameter("weight", source.weight)
    target.register_parameter("bias", source.bias)


def _supports_direct_backward(inputs: torch.Tensor, weight: torch.Tensor) -> bool:
    """Keep transforms and layouts that need native autograd on the standard path."""
    if _are_functorch_transforms_active() or torch.autograd.forward_ad._current_level >= 0:  # pylint: disable=W0212
        return False
    if type(inputs) is not torch.Tensor or inputs.layout != torch.strided:  # pylint: disable=unidiomatic-typecheck
        return False
    return (inputs.is_contiguous() and inputs.dtype == weight.dtype and not inputs.is_complex()
            and inputs.numel() > 0 and weight.numel() > 0 and not torch.is_autocast_enabled(inputs.device.type))


class _LinearWithGradOutput(torch.autograd.Function):
    """Let a dense weight-gradient GEMM fill an FSDP communication slot."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, weight: torch.Tensor,
                bias: torch.Tensor | None, buffer: PaddedGradient) -> torch.Tensor:
        """Preserve the native forward and remember the optional gradient destination.

        Args:
            ctx: Autograd context for this invocation.
            inputs: Activations with the input features on the last axis.
            weight: Unsharded dense weight.
            bias: Optional output bias.
            buffer: Storage provider for the weight gradient.
        """
        ctx.save_for_backward(inputs, weight if ctx.needs_input_grad[0] else None)
        # Saved tensor hooks may unpack a different tensor. Check hooks on the original leaf.
        ctx.weight_ref = weakref.ref(weight)
        ctx.buffer = buffer
        return F.linear(inputs, weight, bias)  # pylint: disable=not-callable

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Compute the input, weight and optional bias derivatives.

        Args:
            ctx: Context saved by the forward pass.
            grad_output: Incoming derivative of the linear output.
        """
        inputs, weight = ctx.saved_tensors
        grad_input = grad_output.matmul(weight) if ctx.needs_input_grad[0] else None
        rows = grad_output.reshape(-1, grad_output.size(-1))
        features = inputs.reshape(-1, inputs.size(-1))
        # Batched VJPs and differentiable backward require a functional matmul.
        leaf = ctx.weight_ref()
        destination = None
        if (leaf is not None and not torch.is_grad_enabled()
                and not _are_functorch_transforms_active() and not is_legacy_batchedtensor(grad_output)):
            destination = ctx.buffer.request_output(leaf)
        if destination is None:
            grad_weight = rows.t().mm(features)
        else:
            torch.mm(rows.t(), features, out=destination)
            grad_weight = destination.detach()
        grad_bias = rows.sum(0) if ctx.needs_input_grad[2] else None
        return grad_input, grad_weight, grad_bias, None


@module_replacement
class Linear(nn.Linear):
    """Baseline Dense replacement using ordinary torch linear computation."""

    def __init__(
        self,
        *,
        module: nn.Linear,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Reuse parameters without allocating or initializing a second weight set.

        Args:
            module: Source Linear with loaded weight and optional bias.
            module_fqn: Replacement path; unused by baseline computation.
            context: Replacement context; unused by baseline computation.
        """
        del module_fqn, context
        _adopt_linear_parameters(self, module)
        self.train(module.training)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Use direct gradient output only for eligible ordinary dense tensors.

        Args:
            input: Activations with the input features on the last axis.
        """
        if torch.jit.is_scripting():
            return F.linear(input, self.weight, self.bias)  # pylint: disable=not-callable
        weight = self.weight
        buffer = getattr(weight, "_hp_gradient_buffer", None)
        if (isinstance(buffer, PaddedGradient) and torch.is_grad_enabled() and weight.requires_grad
                and not torch.compiler.is_compiling() and _supports_direct_backward(input, weight)):
            return _LinearWithGradOutput.apply(input, weight, self.bias, buffer)
        return F.linear(input, weight, self.bias)  # pylint: disable=not-callable


class LowPrecisionLinear(nn.Linear):
    """Preserve Linear state while delegating compute to one bound strategy."""

    _hp_linear_compute_kind = "npu_quant"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        strategy: LinearStrategy,
    ) -> None:
        """Create a low-precision Linear with newly allocated Parameters."""
        self._validate_strategy(strategy)
        super().__init__(in_features, out_features, bias=bias)
        self.strategy = strategy

    @staticmethod
    def _validate_strategy(strategy: LinearStrategy) -> None:
        """Require a plain strategy so module registration stays unchanged."""
        if isinstance(strategy, nn.Module) or not isinstance(strategy, LinearStrategy):
            raise TypeError("strategy must be a non-Module LinearStrategy instance")

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        strategy: LinearStrategy,
    ) -> "LowPrecisionLinear":
        """Create a shell retaining the source Parameters and training mode.

        Args:
            linear: Source Linear whose weight and optional bias are reused.
            strategy: Low-precision compute strategy bound to the replacement.

        Returns:
            A new module sharing the source Parameters without reinitializing them.
        """
        cls._validate_strategy(strategy)
        # object.__new__ is a static method; passing cls explicitly avoids the
        # allocation and initialization performed by nn.Linear.__init__.
        converted = cls.__new__(cls)  # pylint: disable=no-value-for-parameter
        _adopt_linear_parameters(converted, linear)
        converted.strategy = strategy
        converted.training = linear.training
        return converted

    def quantized_parameter_specs(self) -> tuple[tuple[str, Quantizer, str], ...]:
        """Declare the weight recipe and forward direction in stored [O, K] orientation."""
        quantizer = getattr(self.strategy, "weight_quantizer", None)
        if quantizer is None:
            quantizer = self.strategy.quantizer
        return (("weight", quantizer, "row"),)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Apply the selected low-precision compute and high-precision bias."""
        output = _LinearFunction.apply(input, self.weight, self.strategy)
        if self.bias is not None:
            output = output + self.bias
        return output


__all__ = ["Linear", "LowPrecisionLinear"]
