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
"""Layout propagation for torch.unflatten and Tensor.unflatten."""
from math import prod
from typing import Callable, Optional

import torch

from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard, StridedShard
from hyper_parallel.core.shard.ops.parallel_reshape import ReshapeDistributedOp


# Keep the keyword name used by torch.unflatten.
# pylint: disable-next=redefined-builtin
def _normalize_unflatten_args(input, dim, sizes):
    return (input, dim, tuple(sizes)), {}


def _is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _split_counts(layout):
    """Use mesh positions so unnamed meshes and negative Shard dimensions work too."""
    counts = [1] * len(layout.alias_tensor_map)
    for size, placement in zip(layout.mesh_shape, layout.placements):
        if placement.is_shard():
            counts[placement.dim] *= size
    return counts


def _view_stride(shape, stride, dim, sizes):
    """Split the logical stride and follow view's empty and singleton dimension rules."""
    target = shape[:dim] + sizes + shape[dim + 1:]
    if 0 in shape and target == shape:
        return stride
    result = list(stride)
    split_stride = [stride[dim]] * len(sizes)
    for i in reversed(range(len(sizes) - 1)):
        split_stride[i] = split_stride[i + 1] * sizes[i + 1]
    result[dim:dim + 1] = split_stride
    empty = 0 in shape
    if empty:
        result[-1] = 1
    for axis in reversed(range(len(target) - 1)):
        if empty or target[axis] == 1:
            result[axis] = result[axis + 1] * max(target[axis + 1], 1)
    return tuple(result)


class UnflattenDistributedOp(ReshapeDistributedOp):
    """Split one global dimension without moving data between ranks."""

    def preprocess(self, args: tuple, kwargs: dict) -> tuple:
        """Normalize both call forms and include the global shape for inferred sizes."""
        (tensor, dim, sizes), _ = _normalize_unflatten_args(*args, **kwargs)
        return (tensor.to_local(), dim, sizes), {}, [tensor.layout, dim, sizes, tuple(tensor.shape)]

    @staticmethod
    def _validate_input_layouts(op_name, layout, shape):
        if layout is None or layout.alias_tensor_map is None or len(layout.alias_tensor_map) != len(shape):
            raise ValueError(f"For {op_name}, layout rank should match input shape {shape}, but got {layout}.")
        if layout.ragged_shard or layout.has_uneven_shard or any(
                isinstance(p, StridedShard) for p in layout.placements):
            raise ValueError(f"For {op_name}, shards should be uniform and contiguous, but got {layout.placements}.")
        if any(length % parts for length, parts in zip(shape, _split_counts(layout))):
            raise ValueError(f"For {op_name}, shape {shape} should split evenly, but got {layout.placements}.")

    def _resolve_sizes(self, length, sizes):
        """Validate the factors and infer a missing size from the global axis length."""
        if not sizes or any(not _is_integer(size) or size < -1 for size in sizes) or sizes.count(-1) > 1:
            raise ValueError(
                f"For {self.op_name}, sizes should be nonempty nonnegative integers with at most one -1, "
                f"but got {sizes} for length {length}."
            )
        known = prod(size for size in sizes if size != -1)
        if -1 not in sizes and known == length:
            return sizes
        if -1 in sizes and known and length % known == 0:
            return tuple(length // known if size == -1 else size for size in sizes)
        raise ValueError(f"For {self.op_name}, sizes should uniquely factor length {length}, but got {sizes}.")

    def _shard_axis(self, layout, dim, sizes, shape):
        """Find the output factor that can preserve the input shard boundaries."""
        # A contiguous shard starts at a boundary of the first non-unit factor.
        # An empty shard instead needs a unique zero factor to keep its length zero.
        if 0 in sizes:
            if sizes.count(0) != 1:
                raise ValueError(
                    f"For {self.op_name}, a sharded empty axis should have one zero size, but got {sizes}."
                )
            return sizes.index(0)
        axis = next((i for i, size in enumerate(sizes) if size != 1), 0)
        parts = _split_counts(layout)[dim]
        if sizes[axis] % parts:
            raise ValueError(
                f"For {self.op_name}, the first non-unit size should be divisible by {parts}, "
                f"but got {sizes} for shape {shape} with {layout.placements}."
            )
        return axis

    def infer_layout(self, cache_values: list) -> tuple[tuple, None]:
        """Infer the mapping by replacing only the expanded dimension.

        Rules:
            Partial reductions and all unrelated shard mappings are preserved.
            Sizes refer to the global dimension and must respect local boundaries.
            No redistribution is performed.
        """
        layout, dim, sizes, shape = cache_values
        self._validate_input_layouts(self.op_name, layout, shape)
        if not _is_integer(dim) or not -len(shape) <= dim < len(shape):
            raise ValueError(
                f"For {self.op_name}, dim should be an integer in [{-len(shape)}, {len(shape)}), but got {dim}."
            )
        dim %= len(shape)
        sizes = self._resolve_sizes(shape[dim], sizes)
        # Map each old axis to its new index, retaining the original mesh and reductions.
        target = shape[:dim] + sizes + shape[dim + 1:]
        axes = list(range(dim)) + [dim] + list(range(dim + len(sizes), len(target)))
        if layout.alias_tensor_map[dim] != "None":
            axes[dim] += self._shard_axis(layout, dim, sizes, shape)
        output = Layout.from_device_mesh(layout.mesh)
        output.set_placements(tuple(Shard(axes[p.dim]) if p.is_shard() else p for p in layout.placements))
        output.placement_to_tensor_map(len(target))
        if layout.tensor_stride is not None:
            stride = _view_stride(shape, layout.tensor_stride, dim, sizes)
            output.set_tensor_meta(target, stride, layout.tensor_dtype)
        return ((output,), None)

    def get_expand_impl(  # pylint: disable=W0237
        self, func: Optional[Callable], infer_result: tuple, cache_values: list
    ) -> Optional[Callable]:
        """Use the native view on each local shard with adjusted factor sizes."""
        layout, dim, sizes, shape = cache_values
        dim %= len(shape)
        if _split_counts(layout)[dim] == 1:
            return None
        counts = _split_counts(infer_result[0][0])
        resolved = self._resolve_sizes(shape[dim], sizes)
        local_sizes = tuple(size // counts[dim + i] for i, size in enumerate(resolved))

        def _unflatten(local_tensor, input_dim, input_sizes):
            del input_dim, input_sizes
            return torch.unflatten(local_tensor, dim, local_sizes)

        return _unflatten
