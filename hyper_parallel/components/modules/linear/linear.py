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

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.quantization.config import MATRIX_NDIM, MX_BLOCK_SIZE_32
from hyper_parallel.components.quantization.functional.base_linear_func import (
    LinearStrategy,
    _LinearFunction,
)
from hyper_parallel.components.quantization.quantizers.base import Quantizer
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Partial, Placement, Replicate, Shard
from hyper_parallel.models.replacement import module_replacement


def _adopt_linear_parameters(target: nn.Linear, source: nn.Linear) -> None:
    """Reuse source Linear parameters without temporary allocation."""
    nn.Module.__init__(target)  # pylint: disable=non-parent-init-called,unnecessary-dunder-call
    target.in_features = source.in_features
    target.out_features = source.out_features
    target.register_parameter("weight", source.weight)
    target.register_parameter("bias", source.bias)


def _validate_tp_options(*, fallback: bool, tp_shard_dim: int | None) -> None:
    """Validate optional TP replacement controls shared by Linear entry points."""
    if not isinstance(fallback, bool):
        raise TypeError("Linear fallback must be a bool")
    if tp_shard_dim is not None and (isinstance(tp_shard_dim, bool) or tp_shard_dim not in (0, 1)):
        raise ValueError(f"Linear tp_shard_dim must be 0, 1 or None, got {tp_shard_dim!r}")


def _resolve_weight_quantizer(strategy: LinearStrategy) -> Quantizer | None:
    """Return the bound weight quantizer when the strategy uses a Quantizer."""
    quantizer = getattr(strategy, "weight_quantizer", None)
    if quantizer is None:
        quantizer = getattr(strategy, "quantizer", None)
    return quantizer if isinstance(quantizer, Quantizer) else None


def _validate_local_weight_alignment(local_weight: torch.Tensor, quantizer: Quantizer | None) -> None:
    """Reject post-sharding local weight matrices that split an MX 32-element block."""
    if quantizer is None or quantizer.parameter_shard_block_size <= 1:
        return
    if local_weight.ndim != MATRIX_NDIM or any(size % MX_BLOCK_SIZE_32 for size in local_weight.shape):
        raise ValueError(
            "MXFP8 Linear local weight shape after sharding is not tile aligned: "
            f"shape={tuple(local_weight.shape)} requires multiples of {MX_BLOCK_SIZE_32}."
        )


class _DynamicQuantizedWeight(torch.autograd.Function):  # pylint: disable=abstract-method
    """Quantize floating weights on the fly when FSDP persistent weight storage is inactive."""

    @staticmethod
    def forward(  # pylint: disable=arguments-differ
        ctx: Any,
        weight: torch.Tensor,
        quantizer: Quantizer,
        needs_colwise: bool,
    ) -> torch.Tensor:
        """Build a temporary QuantizedTensor for non-FSDP execution."""
        del ctx
        return quantizer.quantize(weight, rowwise=True, colwise=needs_colwise)

    @staticmethod
    def backward(  # pylint: disable=arguments-differ
        ctx: Any,
        grad_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        """Pass the floating weight gradient directly back to the parameter."""
        del ctx
        return grad_weight, None, None


def _prepare_compute_weight(
    local_weight: torch.Tensor,
    strategy: LinearStrategy,
    *,
    needs_colwise: bool,
) -> torch.Tensor:
    """Select persistent QuantizedTensor storage or quantize floating weights dynamically."""
    quantizer = _resolve_weight_quantizer(strategy)
    _validate_local_weight_alignment(local_weight, quantizer)
    if (
        not isinstance(local_weight, QuantizedTensor)
        and quantizer is not None
        and type(quantizer).quantize_weight is Quantizer.quantize_weight
    ):
        return _DynamicQuantizedWeight.apply(local_weight, quantizer, needs_colwise)
    return local_weight


def _axis_linear_placement(
    in_place: Placement,
    weight_place: Placement,
    input_ndim: int,
) -> Placement:
    """Infer one mesh dimension's output placement for Y = X @ W.T."""
    in_dim = (in_place.dim % input_ndim) if isinstance(in_place, Shard) else None
    w_dim = (weight_place.dim % MATRIX_NDIM) if isinstance(weight_place, Shard) else None
    if isinstance(in_place, Replicate) and isinstance(weight_place, Replicate):
        return Replicate()
    if isinstance(in_place, Replicate) and w_dim == 0:
        return Shard(input_ndim - 1)
    if in_dim is not None and in_dim < input_ndim - 1 and isinstance(weight_place, Replicate):
        return Shard(in_dim)
    if in_dim == input_ndim - 1 and w_dim == 1:
        return Partial()
    raise ValueError(
        "Unsupported LowPrecisionLinear DTensor placement pair: "
        f"input={in_place!r}, weight={weight_place!r}."
    )


def _validate_bias_dtensor(
    bias: torch.Tensor,
    mesh: Any,
    out_placements: tuple[Placement, ...],
    input_ndim: int,
) -> None:
    """Validate DTensor or implicitly-replicated bias compatibility before local bias addition."""
    if any(isinstance(place, Partial) for place in out_placements):
        raise ValueError(
            "Rowwise LowPrecisionLinear Partial output requires deferred bias addition after TP reduction."
        )
    if isinstance(bias, DTensor):
        if bias.device_mesh.to_hash() != mesh.to_hash():
            raise TypeError("DTensor LowPrecisionLinear execution requires bias on the same DeviceMesh.")
        bias_placements: tuple[Placement, ...] = tuple(bias.placements)
    else:
        bias_placements = (Replicate(),) * len(out_placements)
    for out_place, bias_place in zip(out_placements, bias_placements):
        expected = (
            Shard(0)
            if isinstance(out_place, Shard) and (out_place.dim % input_ndim) == input_ndim - 1
            else Replicate()
        )
        actual = Shard(bias_place.dim % 1) if isinstance(bias_place, Shard) else bias_place
        if actual != expected:
            raise ValueError(
                f"LowPrecisionLinear DTensor bias placement {bias_place!r} is incompatible "
                f"with output placement {out_place!r}."
            )


def _infer_linear_dtensor_placements(
    input_dt: DTensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[Placement, ...]:
    """Validate DTensor operands and derive output placements for validate_mode."""
    if input_dt.ndim < MATRIX_NDIM:
        raise ValueError(f"LowPrecisionLinear expects at least 2D input, got {input_dt.ndim}D.")
    if isinstance(weight, DTensor):
        if input_dt.device_mesh.to_hash() != weight.device_mesh.to_hash():
            raise TypeError("DTensor LowPrecisionLinear execution requires weight on the same DeviceMesh.")
        weight_placements: tuple[Placement, ...] = tuple(weight.placements)
    else:
        weight_placements = (Replicate(),) * len(input_dt.placements)
    out_placements = tuple(
        _axis_linear_placement(in_place, w_place, input_dt.ndim)
        for in_place, w_place in zip(input_dt.placements, weight_placements)
    )
    if bias is not None:
        _validate_bias_dtensor(bias, input_dt.device_mesh, out_placements, input_dt.ndim)
    return out_placements


@module_replacement
class Linear(nn.Linear):
    """Baseline Dense replacement using ordinary torch linear computation."""

    def __init__(
        self,
        *,
        module: nn.Linear,
        module_fqn: str = "",
        context: Mapping[str, Any] | None = None,
        fallback: bool = False,
        tp_shard_dim: int | None = None,
    ) -> None:
        """Reuse parameters without allocating or initializing a second weight set.

        Args:
            module: Source Linear with loaded weight and optional bias.
            module_fqn: Replacement path; unused by baseline computation.
            context: Replacement context; unused by baseline computation.
            fallback: Optional TP alignment fallback flag; accepted for family uniformity.
            tp_shard_dim: Optional TP weight shard axis; accepted for family uniformity.
        """
        del module_fqn, context
        _validate_tp_options(fallback=fallback, tp_shard_dim=tp_shard_dim)
        _adopt_linear_parameters(self, module)
        self.train(module.training)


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
        """Apply low-precision compute across single-card, TP/SP, FSDP2 and validate modes."""
        out_placements: tuple[Placement, ...] | None = None
        if isinstance(input, DTensor):
            out_placements = _infer_linear_dtensor_placements(input, self.weight, self.bias)
            local_input = input.to_local()
        else:
            local_input = input

        local_weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        compute_weight = _prepare_compute_weight(
            local_weight,
            self.strategy,
            needs_colwise=local_input.requires_grad,
        )
        output = _LinearFunction.apply(local_input, compute_weight, self.strategy)
        if self.bias is not None:
            local_bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias
            output = output + local_bias
        if out_placements is not None:
            return DTensor.from_local(output, input.device_mesh, out_placements)
        return output


__all__ = ["Linear", "LowPrecisionLinear"]
