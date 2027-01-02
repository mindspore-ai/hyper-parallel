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
Distributed implementation for Split operator.
"""

import copy
import math
from operator import index
from typing import Callable, NamedTuple, Optional, Tuple

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor import _utils
from hyper_parallel.core.dtensor.dtensor import DTensor, _build_layout
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import RaggedShard, Replicate, Shard, StridedShard

from .parallel_ops import DistributedOp


def _normalize_split_with_size_args(x, split_sections, dim):
    return (x, split_sections, dim), {}


def _normalize_split_args(tensor, split_size_or_sections, dim=0):
    return (tensor, split_size_or_sections, dim), {}


# Preserve the keyword names accepted by torch.chunk.
def _normalize_chunk_args(input, chunks, dim=0):  # pylint: disable=redefined-builtin
    return (input, index(chunks), index(dim)), {}


def _normalize_split_tensor_args(x, split_size, dim):
    return (x, split_size, dim), {}


# Preserve Torch keyword names for calls forwarded by __torch_function__.
# pylint: disable-next=redefined-builtin
def _normalize_tensor_split_args(input, indices_or_sections=None, dim=0, *,
                                 sections=None, indices=None, tensor_indices_or_sections=None):
    """Accept the keyword names of torch.tensor_split's three overloads."""
    split_args = [value for value in (indices_or_sections, sections, indices, tensor_indices_or_sections)
                  if value is not None]
    if len(split_args) != 1:
        raise TypeError("tensor_split requires exactly one indices or sections argument.")
    indices_or_sections = split_args[0]
    return (input, indices_or_sections, dim), {}


class SplitWithSizeDistributedOp(DistributedOp):
    """Distributed implementation for SplitWithSize operator."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for SplitWithSize operator.

        Args:
            args (tuple): Input arguments (input, split_sections, dim).
            kwargs (dict): Keyword arguments (empty for this operator).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_split_with_size_args(*args, **kwargs)
        input_tensor, split_sections, dim = args
        output_num = len(split_sections)
        local_args = (input_tensor.to_local(), split_sections, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for SplitWithSize operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)


class SplitWithSizeViewDistributedOp(DistributedOp):
    """Distributed implementation for SplitWithSizeView operator."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for SplitWithSizeView operator.

        Args:
            args (tuple): Input arguments (input, split_sections, dim).
            kwargs (dict): Keyword arguments (empty for this operator).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_split_with_size_args(*args, **kwargs)
        input_tensor, split_sections, dim = args
        output_num = len(split_sections)
        local_args = (input_tensor.to_local(), split_sections, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for SplitWithSizeView operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)


class SplitDistributedOp(DistributedOp):
    """Distributed implementation for the Split operator (torch.split)."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for Split operator.

        Args:
            args (tuple): Input arguments (input, split_size_or_sections[, dim]).
            kwargs (dict): Keyword arguments (may contain dim).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_split_args(*args, **kwargs)
        input_tensor, split_size_or_sections, dim = args

        if isinstance(split_size_or_sections, int):
            output_num = math.ceil(input_tensor.shape[dim] / split_size_or_sections)
        else:
            output_num = len(split_size_or_sections)

        local_args = (input_tensor.to_local(), split_size_or_sections, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for Split operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.
            3. dim must be within the valid range of input dimensions.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)


class _ChunkOutput(NamedTuple):
    """A shape-only DTensor stores its global shape separately from its layout."""

    layout: Layout
    shape: tuple


def _gather_chunk_axis(local_tensor, mesh, axis, dim):
    """Gather equal-width blocks within one mesh group, retaining uneven shards on other axes."""
    ranks = mesh.get_devices_for_axis(axis, mesh.rank)
    group = _utils.create_group(ranks)
    # The variable gather supports subgroup backward on Gloo and HCCL along dimension zero.
    widths = [local_tensor.size(dim)] * len(ranks)
    gathered = _utils.differentiable_variable_all_gather(local_tensor.movedim(dim, 0), widths, group)
    order = dist.get_process_group_ranks(group)
    if tuple(order) != tuple(ranks):
        blocks = gathered.chunk(len(ranks), 0)
        gathered = torch.cat([blocks[order.index(rank)] for rank in ranks], 0)
    return gathered.movedim(0, dim).contiguous()


class ChunkDistributedOp(SplitDistributedOp):
    """Split a global tensor into at most the requested number of chunks."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """Cache the full logical shape, including dimensions sharded unevenly."""
        args, kwargs = _normalize_chunk_args(*args, **kwargs)
        tensor, chunks, dim = args
        return (tensor.to_local(), chunks, dim), kwargs, [tensor.layout, dim, chunks, tuple(tensor.shape)]

    @staticmethod
    def _validate_input_layouts(op_name, ndim, dim, chunks):
        if not -ndim <= dim < ndim:
            raise ValueError(f"For {op_name}, dimension should be in range [{-ndim}, {ndim}), but got {dim}.")
        if chunks <= 0:
            raise ValueError(f"For {op_name}, chunks should be positive, but got {chunks}.")

    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """Infer one layout for each returned chunk.

        Rules:
            Reject partial inputs. Replicate only mesh axes that shard the chunk
            dimension, preserving all independent sharding.
        """
        source, dim, chunks, shape = cache_values
        ndim = len(shape)
        self._check_partial_inputs([source])
        self._validate_input_layouts(self.op_name, ndim, dim, chunks)
        dim %= ndim
        placements = tuple(
            Replicate() if p.is_shard() and p.dim % ndim == dim else p for p in source.placements
        )
        layout = source if placements == tuple(source.placements) else _build_layout(source.mesh, placements, ndim)

        # E.g. 4 elements in 3 chunks gives two chunks of width 2. An empty
        # axis is special: torch.chunk returns the requested number of empties.
        length = shape[dim]
        width = (length + chunks - 1) // chunks
        count = (length + width - 1) // width if width else chunks
        layouts, _ = super().infer_layout([layout, dim, count])
        outputs = []
        for i, out in enumerate(layouts):
            size = min(width, length - i * width)
            chunk_shape = shape[:dim] + (size,) + shape[dim + 1:]
            if source.tensor_stride is not None:
                # A chunk is a view. Preserve the logical stride on each independent layout.
                out.set_tensor_meta(chunk_shape, source.tensor_stride, source.tensor_dtype)
            outputs.append(_ChunkOutput(out, chunk_shape))
        return tuple(outputs), None

    @staticmethod
    def wrap_output(py_output: tuple, output_layouts: tuple) -> tuple:
        """Use the logical shape even when local shard sizes differ across ranks."""
        if len(py_output) != len(output_layouts):
            raise RuntimeError(f"Expected {len(output_layouts)} chunks, got {len(py_output)}.")
        return tuple(
            DTensor.from_local_with_layout(item, out.layout, shape=out.shape)
            for item, out in zip(py_output, output_layouts)
        )

    @staticmethod
    def get_expand_impl(func: Callable, infer_result: tuple, cache_values: list) -> Optional[Callable]:
        """Gather a partitioned chunk axis before applying the native local operation."""
        source, _, _, shape = cache_values
        target = infer_result[0][0].layout
        if tuple(source.placements) == tuple(target.placements):
            return None

        # General uneven redistribution is export-only. Keep independent uneven shards local.
        axes = [i for i, (src, dst) in enumerate(zip(source.placements, target.placements)) if src != dst]
        if source.has_uneven_shard and len(axes) == 1:
            axis = axes[0]
            shard = source.placements[axis]
            plain = isinstance(shard, Shard) and not isinstance(shard, (StridedShard, RaggedShard))
            if plain and not shard.uneven_shard and shape[shard.dim] % source.mesh_shape[axis] == 0:
                def _chunk_mixed(local_tensor, chunks, dim):
                    gathered = _gather_chunk_axis(local_tensor, source.mesh, axis, dim)
                    return gathered.chunk(chunks, dim)

                return _chunk_mixed

        def _chunk_sharded(local_tensor, chunks, dim):
            tensor = DTensor.from_local_with_layout(local_tensor, source, shape=shape)
            gathered = tensor.redistribute(target.mesh, target.placements)
            # The cached closure must not retain a per-call dispatch proxy and its inputs.
            return gathered.to_local().chunk(chunks, dim)

        return _chunk_sharded


class SplitTensorDistributedOp(DistributedOp):
    """Distributed implementation for SplitTensor operator."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for SplitTensor operator.

        Args:
            args (tuple): Input arguments (input, split_size, dim).
            kwargs (dict): Keyword arguments (empty for this operator).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_split_tensor_args(*args, **kwargs)
        input_tensor, split_size, dim = args
        output_num = math.ceil(input_tensor.shape[dim] / split_size)
        local_args = (input_tensor.to_local(), split_size, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for SplitTensor operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)


class SplitTensorViewDistributedOp(DistributedOp):
    """Distributed implementation for SplitTensorView operator."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for SplitTensorView operator.

        Args:
            args (tuple): Input arguments (input, split_size, dim).
            kwargs (dict): Keyword arguments (empty for this operator).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_split_tensor_args(*args, **kwargs)
        input_tensor, split_size, dim = args
        output_num = math.ceil(input_tensor.shape[dim] / split_size)
        local_args = (input_tensor.to_local(), split_size, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for SplitTensorView operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)


class TensorSplitDistributedOp(DistributedOp):
    """Distributed implementation for tensor_split operator."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """
        Preprocess arguments for tensor_split operator.

        Args:
            args (tuple): Input arguments (input, indices_or_sections[, dim]).
            kwargs (dict): Keyword arguments (may contain dim).

        Returns:
            tuple: (local_args, local_kwargs, cache_values)
        """
        args, kwargs = _normalize_tensor_split_args(*args, **kwargs)
        input_tensor, indices_or_sections, dim = args

        if isinstance(indices_or_sections, int):
            output_num = indices_or_sections
        elif isinstance(indices_or_sections, (list, tuple)):
            output_num = len(indices_or_sections) + 1
        elif hasattr(indices_or_sections, "shape") and len(indices_or_sections.shape) == 0:
            # Torch accepts a CPU scalar tensor for the sections overload.
            output_num = int(indices_or_sections.item())
        elif hasattr(indices_or_sections, "shape") and len(indices_or_sections.shape) == 1:
            output_num = indices_or_sections.shape[0] + 1
        else:
            raise TypeError(
                f"For {self.op_name}, indices_or_sections must be an integer, "
                f"list, tuple, or 1D tensor."
            )

        local_indices = indices_or_sections
        if hasattr(indices_or_sections, "_layout"):
            local_indices = indices_or_sections.to_local()

        local_args = (input_tensor.to_local(), local_indices, dim)
        local_kwargs = {}
        cache_values = [input_tensor.layout, dim, output_num]
        return local_args, local_kwargs, cache_values

    # pylint: disable=W0237
    def infer_layout(self, cache_values: list) -> Tuple[tuple, None]:
        """
        Infer output layouts for tensor_split operator.

        Rules:
            1. Input must not have Partial status.
            2. The split dimension must not be sharded.
            3. dim must be within the valid range of input dimensions.

        Args:
            cache_values (list): [input_layout, dim, output_num]

        Returns:
            tuple: ((output_layouts,), None)

        Raises:
            ValueError: If any rule above is violated.
        """
        layout = cache_values[0]
        dim = cache_values[1]
        output_num = cache_values[2]

        if not self._allow_partial_inputs:
            self._check_partial_inputs([layout])

        in_tensor_map = layout.alias_tensor_map
        ndim = len(in_tensor_map)

        if dim < 0:
            dim = ndim + dim
        if not 0 <= dim < ndim:
            raise ValueError(
                f"For {self.op_name}, dimension should be in range [0, {ndim}), "
                f"but got {dim}."
            )

        if in_tensor_map[dim] != "None":
            raise ValueError(
                f"For {self.op_name}, can not split tensor at sharded axis[{dim}], "
                f"but got layout: {layout}."
            )

        return (tuple(copy.deepcopy(layout) for _ in range(output_num)), None)
