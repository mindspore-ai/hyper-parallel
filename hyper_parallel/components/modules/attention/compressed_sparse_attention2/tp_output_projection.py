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
"""Keep the local output projection accumulator until the TP boundary."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules.linear.linear import Linear


def _uses_wide_output(tensor: torch.Tensor) -> bool:
    """Keep external autocast policies in charge of mixed-dtype projections."""
    return (tensor.dtype in (torch.bfloat16, torch.float16)
            and not torch.is_autocast_enabled(tensor.device.type))


class _LinearAccumulator(torch.autograd.Function):
    """Use the native mixed-precision GEMM output without widening saved operands."""

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Return the FP32 GEMM result of low-precision operands."""
        ctx.save_for_backward(inputs, weight)
        return torch.mm(inputs, weight.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute the standard Linear gradients in the operand dtype."""
        inputs, weight = ctx.saved_tensors
        grad_output = grad_output.to(inputs.dtype)
        grad_inputs = grad_output.mm(weight) if ctx.needs_input_grad[0] else None
        grad_weight = grad_output.t().mm(inputs) if ctx.needs_input_grad[1] else None
        return grad_inputs, grad_weight


class _TPOutputProjection(Linear):
    """Produce a wide partial sum while sharing the original Linear parameters."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # pylint: disable=redefined-builtin
        """Keep local dot products wide until the TP reduction.

        Args:
            input: Activations owned by this tensor-parallel shard.
        """
        if not _uses_wide_output(input):
            return super().forward(input)
        if input.device.type not in ("cuda", "npu"):
            bias = self.bias
            return F.linear(  # pylint: disable=not-callable
                input.float(), self.weight.float(), None if bias is None else bias.float(),
            )
        output = _LinearAccumulator.apply(input.reshape(-1, input.shape[-1]), self.weight)
        output = output.reshape(*input.shape[:-1], self.weight.shape[0])
        return output if self.bias is None else output + self.bias


def _restore_attention_output_dtype(
        _module: nn.Module,
        args: tuple,
        kwargs: dict,
        output: tuple[torch.Tensor, None],
) -> tuple[torch.Tensor, None]:
    """Round the completed projection after the framework's TP exit collective."""
    hidden_states = args[0] if args else kwargs["hidden_states"]
    if _uses_wide_output(hidden_states):
        return output[0].to(hidden_states.dtype), output[1]
    return output
