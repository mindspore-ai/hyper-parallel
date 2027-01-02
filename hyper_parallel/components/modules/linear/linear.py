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
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.core.shard._op_dispatch import get_dtensor_dispatch
from hyper_parallel.core.shard.ops.parallel_ops_register import get_distributed_op
from hyper_parallel.models.replacement import module_replacement


def _adopt_linear_parameters(target: nn.Linear, source: nn.Linear) -> None:
    """Reuse source Linear parameters without temporary allocation."""
    nn.Module.__init__(target)  # pylint: disable=non-parent-init-called,unnecessary-dunder-call
    target.in_features = source.in_features
    target.out_features = source.out_features
    target.register_parameter("weight", source.weight)
    target.register_parameter("bias", source.bias)


def _to_local(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Return the local tensor shard when ``tensor`` is a DTensor."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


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

    def _validate_local_weight(self, local_weight: torch.Tensor) -> None:
        """Reject post-sharding local weight matrices that split an MX 32-element block."""
        _, quantizer, _ = self.quantized_parameter_specs()[0]
        if quantizer.parameter_shard_block_size > 1 and (
            local_weight.ndim != MATRIX_NDIM or any(size % MX_BLOCK_SIZE_32 for size in local_weight.shape)
        ):
            raise ValueError(
                "MXFP8 Linear local weight shape after sharding is not tile aligned: "
                f"shape={tuple(local_weight.shape)} requires multiples of {MX_BLOCK_SIZE_32}."
            )

    def _local_linear(
        self,
        input_tensor: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run local low-precision matmul and high-precision bias addition."""
        self._validate_local_weight(weight)
        output = _LinearFunction.apply(input_tensor, weight, self.strategy)
        if bias is not None:
            output = output + bias
        return output

    def _dispatch_dtensor_linear(self, input_dt: DTensor) -> DTensor:
        """Run DTensor layout inference and Rowwise bias scaling via core LinearDistributedOp."""
        mesh = input_dt.device_mesh
        replicated = (Replicate(),) * mesh.ndim
        weight = (
            self.weight
            if isinstance(self.weight, DTensor)
            else DTensor.from_local(self.weight, mesh, replicated)
        )
        bias = (
            self.bias
            if self.bias is None or isinstance(self.bias, DTensor)
            else DTensor.from_local(self.bias, mesh, replicated)
        )
        linear_op = get_distributed_op("linear")
        local_args, local_kwargs, cache_values = linear_op.preprocess((input_dt, weight, bias), {})
        infer_result = linear_op.infer_layout(cache_values)
        op_impl = linear_op.get_expand_impl(self._local_linear, infer_result, cache_values) or self._local_linear
        return linear_op.wrap_output(op_impl(*local_args, **local_kwargs), infer_result[0])

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Apply the selected low-precision compute and high-precision bias."""
        if isinstance(input, DTensor) and get_dtensor_dispatch():
            return self._dispatch_dtensor_linear(input)
        return self._local_linear(_to_local(input), _to_local(self.weight), _to_local(self.bias))


__all__ = ["Linear", "LowPrecisionLinear"]
