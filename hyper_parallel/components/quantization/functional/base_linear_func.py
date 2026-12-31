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
"""Shared Dense low-precision autograd flow and format strategy interface."""

from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.components.quantization.config import MATRIX_NDIM
from hyper_parallel.components.quantization.tensor import QuantizedTensorStorage
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.components.quantization.functional._saved_quantized import (
    restore_quantized_operands,
    save_quantized_operands,
)


def _as_matrix(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten leading dimensions while preserving the contracting axis."""

    if tensor.ndim == MATRIX_NDIM:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


class LinearStrategy(ABC):
    """Own the common Dense forward/backward flow and expose format hooks."""

    @abstractmethod
    def quantize_input(
        self,
        inputs: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Create the format-specific input representation."""

    @abstractmethod
    def quantize_weight(
        self,
        weight: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Select the persistent format-specific weight representation.

        Args:
            weight: Persistent computation weight in model parameter orientation.
            rowwise: Include the row-wise computation representation.
            colwise: Include the column-wise computation representation.
        """

    @abstractmethod
    def quantize_grad_output(
        self,
        grad_output: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensorStorage:
        """Create the format-specific gradient-output representation."""

    @abstractmethod
    def matmul(
        self,
        left: QuantizedTensorStorage,
        right: QuantizedTensorStorage,
        *,
        layout: str,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute one format-specific Dense matrix multiplication."""

    def forward(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        inputs: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        """Run the complete bias-free Dense forward lifecycle."""

        input_matrix = _as_matrix(inputs)
        # A CP collective inside Function.forward can detach the local activation.
        needs_grad_input = ctx.needs_input_grad[0]
        needs_grad_weight = weight.requires_grad
        input_quant = self.quantize_input(
            input_matrix,
            rowwise=True,
            colwise=needs_grad_weight,
        )
        weight_quant = self.quantize_weight(
            weight,
            rowwise=True,
            colwise=needs_grad_input and not isinstance(weight, QuantizedTensor),
        )
        output = self.matmul(
            input_quant,
            weight_quant,
            layout="NT",
            output_dtype=inputs.dtype,
        )

        ctx.input_shape = inputs.shape
        ctx.input_dtype = inputs.dtype
        ctx.weight_dtype = weight.dtype
        ctx.strategy = self
        input_quant.update_usage(rowwise=False, colwise=needs_grad_weight)
        if not isinstance(weight, QuantizedTensor):
            weight_quant.update_usage(rowwise=False, colwise=needs_grad_input)
        operands = (
            input_quant if needs_grad_weight else None,
            weight if isinstance(weight, QuantizedTensor) else weight_quant if needs_grad_input else None,
        )
        # Keep physical payloads under PyTorch's saved-tensor lifecycle when
        # the production quantizer returned a wrapper Tensor.  CPU contract
        # strategies may use a light-weight storage double; retain those
        # objects directly so the shared seam remains testable without NPU.
        ctx.quantized_operands_saved = all(
            operand is None or isinstance(operand, QuantizedTensor)
            for operand in operands
        )
        if ctx.quantized_operands_saved:
            save_quantized_operands(ctx, *operands)
            ctx.input_quant = None
            ctx.weight_quant = None
        else:
            ctx.input_quant, ctx.weight_quant = operands
        if inputs.ndim != MATRIX_NDIM:
            output = output.reshape(*inputs.shape[:-1], output.shape[-1])
        return output

    def prepare_backward(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[QuantizedTensorStorage, Optional[QuantizedTensorStorage], Optional[QuantizedTensorStorage]]:
        """Restore operands and quantize the output gradient once for both products.

        Returns:
            Output gradient, saved activation and current weight, in that order.
        """
        needs_grad_input, needs_grad_weight = ctx.needs_input_grad[:2]
        if ctx.quantized_operands_saved:
            _, input_quant, weight_quant = restore_quantized_operands(ctx)
        else:
            input_quant = ctx.input_quant
            weight_quant = ctx.weight_quant
        if needs_grad_input and isinstance(weight_quant, QuantizedTensor):
            weight_quant = self.quantize_weight(weight_quant, rowwise=False, colwise=True)
        grad_quant = self.quantize_grad_output(
            _as_matrix(grad_output),
            rowwise=needs_grad_input,
            colwise=needs_grad_weight,
        )

        ctx.input_quant = None
        ctx.weight_quant = None
        return grad_quant, input_quant, weight_quant

    def dgrad(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        grad_quant: QuantizedTensorStorage,
        weight_quant: QuantizedTensorStorage,
    ) -> torch.Tensor:
        """Compute the input gradient in the original activation layout."""
        gradient = self.matmul(grad_quant, weight_quant, layout="NN", output_dtype=ctx.input_dtype)
        return gradient.reshape(ctx.input_shape)

    def wgrad(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        grad_quant: QuantizedTensorStorage,
        input_quant: QuantizedTensorStorage,
    ) -> torch.Tensor:
        """Compute the weight gradient in parameter orientation."""
        return self.matmul(grad_quant, input_quant, layout="TN", output_dtype=ctx.weight_dtype)

    def backward(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run both Dense products consecutively for an ordinary Linear."""
        grad_quant, input_quant, weight_quant = self.prepare_backward(ctx, grad_output)
        grad_input = self.dgrad(ctx, grad_quant, weight_quant) if ctx.needs_input_grad[0] else None
        grad_weight = self.wgrad(ctx, grad_quant, input_quant) if ctx.needs_input_grad[1] else None
        grad_quant.update_usage(rowwise=False, colwise=False)
        return grad_input, grad_weight


# PyTorch's Function base exposes variadic callbacks; this bridge intentionally
# specializes them for the dense-linear ``apply`` contract.
class _LinearFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Bridge PyTorch autograd callbacks to one bound Dense strategy."""

    @staticmethod
    def forward(  # pylint: disable=arguments-differ
        ctx: torch.autograd.function.FunctionCtx,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        strategy: LinearStrategy,
    ) -> torch.Tensor:
        """Delegate the complete forward lifecycle to the strategy."""

        return strategy.forward(ctx, inputs, weight)

    @staticmethod
    @once_differentiable
    def backward(  # pylint: disable=arguments-differ
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], None]:
        """Delegate the complete backward lifecycle to the strategy."""

        grad_input, grad_weight = ctx.strategy.backward(ctx, grad_output)
        return grad_input, grad_weight, None


__all__ = ["LinearStrategy", "_LinearFunction"]
