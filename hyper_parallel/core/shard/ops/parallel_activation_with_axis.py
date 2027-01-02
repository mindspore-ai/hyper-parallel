# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
"""
Activation with axis distributed operator implementation.
"""

import copy
from typing import Tuple, Union

from .parallel_ops import DistributedOp


# Preserve Torch keyword names for calls forwarded by __torch_function__.
# pylint: disable-next=redefined-builtin
def _normalize_activation_with_axis_args(input, dim=-1, dtype=None, *, _stacklevel=None):
    """Preserve dtype and the stack level forwarded by functional.softmax."""
    kwargs = {}
    if dtype is not None:
        kwargs['dtype'] = dtype
    if _stacklevel is not None:
        kwargs['_stacklevel'] = _stacklevel
    return (input, dim), kwargs


class ActivationWithAxisDistributedOp(DistributedOp):
    """
    Distributed implementation for activation-with-axis operators (e.g., softmax).

    Inherits from DistributedOp and provides activation-with-axis specific implementations.
    """

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for activation-with-axis operators.

        Args:
            args (tuple): Input arguments, first element is the input tensor.
            kwargs (dict): Keyword arguments, including dim and dtype.

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, local_kwargs = _normalize_activation_with_axis_args(*args, **kwargs)
        input_tensor = args[0]
        axis = args[1]

        local_args = (input_tensor.to_local(), axis)
        # Functional softmax chooses its implicit dimension from the global rank.
        if axis is None:
            ndim = len(input_tensor.shape)
            axis = 0 if ndim in (0, 1, 3) else 1
        cache_values = [input_tensor.layout, axis]
        return local_args, local_kwargs, cache_values

    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:  # pylint: disable=W0221
        """
        Infer output layouts for activation-with-axis operations.

        Rules:
            1. Input must not have Partial status.
            2. axis must be an int or tuple.
            3. Activation axes must not be sharded.
            4. If multiple input layouts are provided, all tensor inputs must share the same layout.
            5. Output layout is identical to the input layout.

        Args:
            cache_values (list): [input_layout, axis], or [input_layouts..., axis]

        Returns:
            tuple: ((output_layout,), None)

        Raises:
            ValueError: If input has Partial status, axis is invalid, or an activation
                axis is sharded.
        """
        axis = cache_values[-1]
        layouts = cache_values[:-1]
        if not layouts:
            return None

        if not self._allow_partial_inputs:
            self._check_partial_inputs(layouts)

        self.check_layout(layouts, axis)

        first_layout = None
        for layout in layouts:
            if first_layout is None and layout is not None:
                first_layout = layout
            if layout is not None and first_layout is not None and layout != first_layout:
                raise ValueError(
                    f"For {self.op_name}, requires all tensor inputs to have the same layout. "
                    f"Input a: {first_layout}, Input b: {layout}"
                )

        return (copy.deepcopy(first_layout),), None

    def check_layout(self, layouts: list, axis: Union[int, tuple]) -> None:
        """Check that each activation axis is local.

        Args:
            layouts: Input layouts in argument order.
            axis: One axis or a tuple of axes.
        """
        min_slice_num = 1
        x_dict = layouts[0].to_dict()
        x_dev = x_dict["tensor_map"]

        if not isinstance(axis, (int, tuple)):
            raise ValueError(
                f"For {self.op_name}, axis should be int or tuple, but got {type(axis)}"
            )

        axes = (axis,) if isinstance(axis, int) else axis
        for axis_index in axes:
            tensor_map = x_dev[axis_index]
            if tensor_map == -1:
                continue
            axis_strategy = x_dict["mesh_shape"][len(x_dict["mesh_shape"]) - tensor_map - 1]
            if axis_strategy != min_slice_num:
                raise ValueError(
                    f"For {self.op_name}, the axis dimension (in dim {axis_index}) is sharded "
                    f"(strategy is {axis_strategy}). This operation requires the reduction axis to be un-sharded."
                )


# pylint: disable-next=redefined-builtin
def _normalize_npu_swiglu_args(input, dim=-1):
    """Preserve the public torch_npu input keyword and the default packed axis."""
    return (input, dim), {}


class NpuSwigluDistributedOp(ActivationWithAxisDistributedOp):
    """Keep complete gate/up pairs local and preserve the other placements."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """Unwrap the input and key layout inference by its layout and packed axis.

        Args:
            args: Positional operator arguments.
            kwargs: Named input and dimension arguments.

        Returns:
            Local arguments, local keyword arguments and layout cache values.
        """
        (value, dim), options = _normalize_npu_swiglu_args(*args, **kwargs)
        return (value.to_local(), dim), options, [value.layout, dim]

    def check_layout(self, layouts: list, axis: Union[int, tuple]) -> None:
        """Validate a single packed axis before invoking the local SwiGLU kernel.

        The kernel checks evenness on every call, including layout cache hits.

        Args:
            layouts: Layout of the packed gate and up projections.
            axis: Packed dimension. SwiGLU accepts only a single integer.

        Raises:
            ValueError: The axis is invalid or separates paired gate and up values.
        """
        mapping = layouts[0].alias_tensor_map
        ndim = len(mapping)
        if isinstance(axis, bool) or not isinstance(axis, int) or not -ndim <= axis < ndim:
            raise ValueError(
                f"For {self.op_name}, dim should be an integer in [{-ndim}, {ndim}), but got {axis!r}."
            )
        if mapping[axis] != "None":
            raise ValueError(
                f"For {self.op_name}, gate dimension {axis} should be unsharded, but got {mapping[axis]!r}."
            )
