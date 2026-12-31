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
"""Shared grouped-linear autograd flow for native and fake-QAT strategies.

The lifecycle prepares forward operands, executes GMM, retains only the views
required by backward, prepares ``grad_output``, and executes dgrad/wgrad.
Format-specific strategies provide quantization, their forward weight
direction, group normalization, and backend calls. The shared template derives
the dgrad direction and owns weight-view cleanup.
"""

from abc import ABC, abstractmethod
from typing import Optional

import torch

from hyper_parallel.components.quantization.tensor import QuantizedTensor
from hyper_parallel.components.quantization.config import (
    GMM_GROUP_K,
    GMM_GROUP_M,
    GROUPED_NDIM,
    GROUP_LIST_COUNTS,
    GROUP_LIST_OFFSETS,
    MATRIX_NDIM,
)
from hyper_parallel.components.quantization.functional._saved_quantized import (
    restore_quantized_operands,
    save_quantized_operands,
    save_weight_references,
)


class GroupedLinear(ABC):
    """Own the common grouped-linear flow and expose format-specific hooks.

    Native projections may store full groups as a flat ``[E * O, K]`` parameter.
    Computation uses the HuggingFace live layout ``[E, O, K]``
    (contracting ``K`` at ``-1``): strategies select persistent ``[E, O, K]``
    weights, ``forward`` runs ``layout="NT"``, ``dgrad`` runs ``layout="NN"``,
    and ``wgrad`` runs ``grad_output^T @ inputs`` (``layout="TN"``) to emit
    contiguous ``[E, O, K]`` gradients directly without physical transpose copies.
    """

    FORMAT_NAME: str

    def project_groups(self, inputs: torch.Tensor, weight: torch.Tensor, rows: int) -> torch.Tensor:
        """Project equal-sized token groups with a flat output weight.

        Args:
            inputs: Activations ending in local group and input dimensions.
            weight: Flat persistent weight containing complete local groups.
            rows: Output features per group.
        """
        if rows <= 0 or weight.ndim != MATRIX_NDIM or weight.shape[0] % rows:
            raise ValueError("Expected a flat weight containing complete local groups")
        groups, width = weight.shape[0] // rows, weight.shape[1]
        if not groups or inputs.shape[-2:] != (groups, width):
            raise ValueError("Expected complete local groups and a matching input width")
        grouped = inputs.reshape(-1, groups, width).transpose(0, 1)
        tokens = grouped.shape[1]
        counts = torch.full((groups,), tokens, dtype=torch.int64, device=inputs.device)
        output = _GroupedLinearFunction.apply(
            grouped.reshape(groups * tokens, width), weight, counts, self, GROUP_LIST_COUNTS,
        )
        return output.view(groups, tokens, rows).transpose(0, 1).reshape(*inputs.shape[:-1], rows)

    def _validate_inputs(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> None:
        """Validate the common live-weight and group metadata contract."""

        validate_grouped_linear_inputs(
            inputs,
            weight,
            group_list,
            group_list_type,
            weight_input_dim=-1,
            name=self.FORMAT_NAME,
        )

    @abstractmethod
    def normalize_group_list(
        self,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> tuple[torch.Tensor, int]:
        """Adapt grouped metadata to this backend's fixed contract.

        ``group_list_type=1`` means ``group_list`` contains per-expert token
        counts; ``group_list_type=0`` means it contains cumulative expert
        offsets. The returned tensor and type must describe the same
        representation. MXFP8 and HiFloat8 preserve either representation,
        while W4A8 strategies convert counts to cumulative offsets and return
        type 0 because their grouped-matmul path uses the offsets contract.
        The shared lifecycle passes this pair through forward and saves it for
        backward, so callers must not assume the returned type is always 0.
        """

    @abstractmethod
    def output_features(self, weight: torch.Tensor) -> int:
        """Return the output width ``O`` in the live ``[E, O, K]`` layout."""

    @property
    @abstractmethod
    def weight_forward_is_rowwise(self) -> bool:
        """Declare the weight view required by this strategy's forward NT GMM.

        Return ``True`` when the forward kernel consumes the row-wise ``[E, O, K]``
        weight view, or ``False`` when it consumes the column-wise view. The shared
        lifecycle builds the forward view and, when an input gradient is needed,
        the opposite view for the dgrad NN GMM, then releases the forward view
        immediately after the forward call.

        Returns:
            Whether the forward NT GMM consumes the row-wise weight view.
        """

    @abstractmethod
    def quantize_input(
        self,
        inputs: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> QuantizedTensor:
        """Create the format-specific activation representation."""

    @abstractmethod
    def quantize_weight(
        self,
        weight: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensor:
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
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> QuantizedTensor:
        """Create the format-specific gradient-output representation."""

    @abstractmethod
    def grouped_matmul(
        self,
        left: QuantizedTensor,
        right: QuantizedTensor,
        *,
        layout: str,
        group_list: torch.Tensor,
        group_type: int,
        group_list_type: int,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute one format-specific grouped matrix multiplication."""

    def forward(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> torch.Tensor:
        """Run the complete forward lifecycle using this strategy's hooks.

        Args:
            ctx: Autograd context used to save operands for backward.
            inputs: Current input activations.
            weight: Persistent computation weight in model parameter orientation.
            group_list: Per-expert token counts or cumulative boundaries.
            group_list_type: Encoding used by group_list.
        """

        owner = weight
        if weight.ndim == MATRIX_NDIM:
            if not isinstance(group_list, torch.Tensor) or group_list.ndim != 1 or not group_list.numel():
                raise ValueError("Flat weights require a nonempty one-dimensional group list")
            if not isinstance(weight, QuantizedTensor):
                raise TypeError("Quantized weights must be prepared by prepare_quantized_parameters before forward")
            weight = owner.grouped_view(group_list.numel(), rowwise=self.weight_forward_is_rowwise)

        # Shared validation gate for live [E, O, K] geometry and group
        # invariants. Errors use FORMAT_NAME as their prefix.
        self._validate_inputs(
            inputs,
            weight,
            group_list,
            group_list_type,
        )
        # Prepare the strategy-specific representation once. Keep the tensor
        # and its type paired: W4A8 converts counts to offsets/type 0, whereas
        # MXFP8 and HiFloat8 can preserve counts/type 1.
        effective_group_list, effective_group_list_type = self.normalize_group_list(
            group_list,
            group_list_type,
        )
        ctx.input_shape = inputs.shape
        ctx.input_dtype = inputs.dtype
        ctx.input_device = inputs.device
        ctx.weight_shape = owner.shape
        ctx.weight_dtype = weight.dtype
        ctx.weight_device = weight.device
        # Backward must interpret the saved group list exactly as forward did.
        ctx.group_list_type = effective_group_list_type
        ctx.strategy = self
        ctx.empty_input = inputs.shape[0] == 0
        if ctx.empty_input:
            if isinstance(weight, QuantizedTensor):
                save_weight_references(ctx, owner)
            # Return the output width O even when the input is empty.
            ctx.save_for_backward(effective_group_list)
            return inputs.new_empty((0, self.output_features(weight)))

        needs_grad_input = inputs.requires_grad
        needs_grad_weight = weight.requires_grad
        # Quantize activations: rowwise for forward and colwise for wgrad.
        input_quant = self.quantize_input(
            inputs,
            rowwise=True,
            colwise=needs_grad_weight,
            group_list=effective_group_list,
            group_list_type=effective_group_list_type,
        )
        # The forward NT and dgrad NN kernels consume opposite weight views.
        forward_rowwise = self.weight_forward_is_rowwise
        backward_view = needs_grad_input and not isinstance(weight, QuantizedTensor)
        if forward_rowwise:
            weight_rowwise, weight_colwise = True, backward_view
        else:
            weight_rowwise, weight_colwise = backward_view, True
        # Recipes select persistent compute buffers; floating weights are rejected.
        weight_quant = self.quantize_weight(
            weight,
            rowwise=weight_rowwise,
            colwise=weight_colwise,
        )
        # Run the forward NT GMM (inputs [R, K] @ weight^T [E, K, O] -> [R, O]).
        output = self.grouped_matmul(
            input_quant,
            weight_quant,
            layout="NT",
            group_list=effective_group_list,
            group_type=GMM_GROUP_M,
            group_list_type=effective_group_list_type,
            output_dtype=inputs.dtype,
        )
        # Some CANN grouped-matmul kernels promote their result to float32
        # even when ``output_dtype`` is supplied.  The routed expert contract
        # is the input activation dtype; enforce it here so the next model
        # operator (for example BF16 RMSNorm) receives a supported pair.
        if output.dtype != inputs.dtype:
            output = output.to(dtype=inputs.dtype)

        # The forward view is spent; keep only the direction backward needs.
        input_quant.update_usage(rowwise=False, colwise=needs_grad_weight)
        # Dgrad consumes the opposite view. Release both views when it is unused.
        if not isinstance(weight, QuantizedTensor):
            if not needs_grad_input:
                weight_quant.update_usage(rowwise=False, colwise=False)
            elif forward_rowwise:
                weight_quant.update_usage(rowwise=False, colwise=True)
            else:
                weight_quant.update_usage(rowwise=True, colwise=False)
        operands = (
            input_quant if needs_grad_weight else None,
            owner if isinstance(weight, QuantizedTensor) else weight_quant if needs_grad_input else None,
        )
        ctx.quantized_operands_saved = all(
            operand is None or isinstance(operand, QuantizedTensor)
            for operand in operands
        )
        if ctx.quantized_operands_saved:
            save_quantized_operands(ctx, *operands, effective_group_list)
            ctx.input_quant = None
            ctx.weight_quant = None
        else:
            ctx.save_for_backward(effective_group_list)
            ctx.input_quant, ctx.weight_quant = operands
        return output

    def backward(
        self,
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run the complete dgrad/wgrad lifecycle using this strategy's hooks."""

        needs_grad_input = ctx.needs_input_grad[0]
        needs_grad_weight = ctx.needs_input_grad[1]
        if ctx.empty_input:
            (group_list,) = ctx.saved_tensors
            grad_input = (
                torch.zeros(
                    ctx.input_shape,
                    dtype=ctx.input_dtype,
                    device=ctx.input_device,
                )
                if needs_grad_input
                else None
            )
            grad_weight = (
                torch.zeros(
                    ctx.weight_shape,
                    dtype=ctx.weight_dtype,
                    device=ctx.weight_device,
                )
                if needs_grad_weight
                else None
            )
            return grad_input, grad_weight

        if ctx.quantized_operands_saved:
            group_list, input_quant, weight_quant = restore_quantized_operands(ctx)
        else:
            (group_list,) = ctx.saved_tensors
            input_quant = ctx.input_quant
            weight_quant = ctx.weight_quant
        if len(ctx.weight_shape) == MATRIX_NDIM:
            grad_output = grad_output.contiguous()
            if needs_grad_input:
                # Rebuild from the current FSDP owner after the backward gather.
                weight_quant = weight_quant.grouped_view(group_list.numel(), rowwise=not self.weight_forward_is_rowwise)
        if needs_grad_input and isinstance(weight_quant, QuantizedTensor):
            weight_quant = self.quantize_weight(
                weight_quant, rowwise=not self.weight_forward_is_rowwise, colwise=self.weight_forward_is_rowwise,
            )
        # Quantize grad_output with the views required by backward.
        grad_quant = self.quantize_grad_output(
            grad_output,
            rowwise=needs_grad_input,
            colwise=needs_grad_weight,
            group_list=group_list,
            group_list_type=ctx.group_list_type,
        )
        grad_input = None
        grad_weight = None
        if needs_grad_input:
            # dgrad: grad_output [R, O] @ retained weight [E, O, K] (NN) -> [R, K].
            grad_input = self.grouped_matmul(
                grad_quant,
                weight_quant,
                layout="NN",
                group_list=group_list,
                group_type=GMM_GROUP_M,
                group_list_type=ctx.group_list_type,
                output_dtype=ctx.input_dtype,
            )
        if needs_grad_weight:
            # wgrad: grad_output^T [O, M_e] @ retained input [M_e, K] (TN) -> [E, O, K].
            grad_weight = self.grouped_matmul(
                grad_quant,
                input_quant,
                layout="TN",
                group_list=group_list,
                group_type=GMM_GROUP_K,
                group_list_type=ctx.group_list_type,
                output_dtype=ctx.weight_dtype,
            )

        grad_quant.update_usage(rowwise=False, colwise=False)
        ctx.input_quant = None
        ctx.weight_quant = None
        if grad_weight is not None and len(ctx.weight_shape) == MATRIX_NDIM:
            grad_weight = grad_weight.reshape(ctx.weight_shape)
        return grad_input, grad_weight


def validate_grouped_linear_inputs(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    *,
    weight_input_dim: int,
    name: str,
) -> None:
    """Validate shape and grouping invariants shared by native formats."""

    if inputs.ndim != MATRIX_NDIM:
        raise ValueError(
            f"{name} grouped linear inputs must be two-dimensional, "
            f"got shape {tuple(inputs.shape)}."
        )
    if weight.ndim != GROUPED_NDIM:
        raise ValueError(
            f"{name} grouped linear weight must be three-dimensional, "
            f"got shape {tuple(weight.shape)}."
        )
    if inputs.shape[-1] != weight.shape[weight_input_dim]:
        raise ValueError(
            f"{name} grouped linear contracting dimensions differ: "
            f"inputs={inputs.shape[-1]}, weight={weight.shape[weight_input_dim]}."
        )
    if not isinstance(group_list, torch.Tensor) or group_list.ndim != 1:
        raise ValueError(f"{name} grouped linear group_list must be one-dimensional.")
    if group_list.shape[0] != weight.shape[0]:
        raise ValueError(
            f"{name} grouped linear requires one group per expert: "
            f"groups={group_list.shape[0]}, experts={weight.shape[0]}."
        )
    if group_list_type not in (GROUP_LIST_OFFSETS, GROUP_LIST_COUNTS):
        raise ValueError(
            f"{name} grouped linear group_list_type must be "
            f"{GROUP_LIST_OFFSETS} or {GROUP_LIST_COUNTS}, "
            f"but got {group_list_type}."
        )


# PyTorch's Function base exposes variadic callbacks; this bridge intentionally
# specializes them for the grouped-linear ``apply`` contract.
class _GroupedLinearFunction(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Bridge PyTorch autograd callbacks to the strategy selected for the call.

    Model adapters pass the strategy instance into ``apply`` as an argument;
    inside the bridge the strategy's own forward/backward lifecycle runs.
    Because ``Function`` forward/backward are static methods, instance state
    (quantizer, tile size, ...) can only reach the flow through the ``apply``
    arguments, so the strategy is carried on ``ctx`` for backward.
    """

    @staticmethod
    def forward(  # pylint: disable=arguments-differ
        ctx: torch.autograd.function.FunctionCtx,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        group_list: torch.Tensor,
        strategy: GroupedLinear,
        group_list_type: int,
    ) -> torch.Tensor:
        """Delegate the complete forward lifecycle to the strategy."""

        return strategy.forward(
            ctx,
            inputs,
            weight,
            group_list,
            group_list_type,
        )

    @staticmethod
    def backward(  # pylint: disable=arguments-differ
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        None,
        None,
        None,
    ]:
        """Delegate the complete backward lifecycle to the strategy."""

        grad_input, grad_weight = ctx.strategy.backward(ctx, grad_output)
        return grad_input, grad_weight, None, None, None


__all__ = [
    "GroupedLinear",
    "_GroupedLinearFunction",
    "validate_grouped_linear_inputs",
]
