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
"""Selective symbolic inputs and runtime guards for make_fx joint graphs."""

from __future__ import annotations

import struct
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from torch._dynamo.source import LocalSource
from torch._subclasses import FakeTensorMode
from torch.fx.experimental import _config as symbolic_config
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext
from torch.utils import _pytree as pytree


def normalize_dynamic_arg_dims(dynamic_arg_dims: dict[str, int | list[int]] | None) -> dict[str, list[int]] | None:
    """Validate and copy the public path-to-dimensions mapping."""
    if dynamic_arg_dims is None:
        return None
    if not isinstance(dynamic_arg_dims, dict):
        raise ValueError("dynamic_arg_dims must be a mapping of input paths to dimensions")
    normalized = {}
    for path, dims in dynamic_arg_dims.items():
        if not isinstance(path, str) or not path or any(not part for part in path.split(".")):
            raise ValueError("dynamic_arg_dims keys must be non-empty dotted input paths")
        dims = [dims] if isinstance(dims, int) else dims
        if not isinstance(dims, (list, tuple)) or any(
            isinstance(dim, bool) or not isinstance(dim, int) for dim in dims
        ):
            raise ValueError(f"dynamic_arg_dims[{path!r}] must be an int or a list of ints")
        normalized[path] = list(dims)
    return normalized


def _resolve_input(inputs: dict[str, Any], path: str) -> torch.Tensor:
    """Follow a dotted path through dicts, sequences and attributes to a tensor."""
    value = inputs
    try:
        for part in path.split("."):
            if isinstance(value, dict):
                value = value[part]
            elif isinstance(value, (list, tuple)):
                index = int(part)
                if index < 0:
                    raise IndexError(index)
                value = value[index]
            else:
                value = getattr(value, part)
    except (KeyError, IndexError, ValueError, AttributeError) as exc:
        raise ValueError(f"dynamic_arg_dims input path {path!r} does not exist") from exc
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"dynamic_arg_dims input {path!r} must be a tensor, got {type(value).__name__}")
    return value


def _resolve_dynamic_dims(
    user_flat: list[Any],
    inputs: dict[str, Any],
    mapping: dict[str, list[int]] | None,
) -> dict[int, set[int]]:
    """Map registered user tensor ids to the dimensions that stay symbolic."""
    if mapping is None:
        return {id(value): set(range(value.ndim)) for value in user_flat if isinstance(value, torch.Tensor)}
    tensor_ids = {id(value) for value in user_flat if isinstance(value, torch.Tensor)}
    dynamic_dims: dict[int, set[int]] = {}
    for path, dims in mapping.items():
        tensor = _resolve_input(inputs, path)
        if id(tensor) not in tensor_ids:
            raise ValueError(f"dynamic_arg_dims input {path!r} must be a registered pytree tensor leaf")
        selected = dynamic_dims.setdefault(id(tensor), set())
        for dim in dims:
            if not -tensor.ndim <= dim < tensor.ndim:
                raise ValueError(f"dynamic_arg_dims[{path!r}] dimension {dim} is invalid for rank {tensor.ndim}")
            selected.add(dim % tensor.ndim)
    return dynamic_dims


def _marked_dynamic_dims(tensor: torch.Tensor) -> set[int]:
    """Read dimensions marked by the input producer with torch._dynamo.mark_dynamic."""
    return {dim % tensor.ndim for dim in getattr(tensor, "_dynamo_dynamic_indices", ())
            if -tensor.ndim <= dim < tensor.ndim}


def has_dynamic_marks(inputs: list[Any]) -> bool:
    """Check flattened user inputs for explicitly marked dimensions."""
    return any(isinstance(value, torch.Tensor) and _marked_dynamic_dims(value) for value in inputs)


def marked_input_context() -> AbstractContextManager:
    """Allow derived extents such as length minus one to cross the singleton case."""
    patch_config = getattr(symbolic_config, "patch", None)
    if callable(patch_config) and hasattr(symbolic_config, "backed_size_oblivious"):
        # Scope this to joint capture: backward broadcasting can also specialize on one.
        return patch_config(backed_size_oblivious=True)
    return nullcontext()


def build_symbolic_inputs(
    state_flat: list[Any],
    inputs: dict[str, Any],
    dynamic_arg_dims: dict[str, int | list[int]] | None,
) -> tuple[FakeTensorMode, tuple[Any, ...]]:
    """Fakeify state statically and selected user dimensions symbolically.

    Args:
        state_flat: Flat model parameters and buffers.
        inputs: Keyword inputs, including registered pytree containers.
        dynamic_arg_dims: Explicit paths/dimensions; None symbolizes all user tensor dimensions.

    Returns:
        Fake mode and flattened state/user inputs sharing its ShapeEnv.
    """
    mapping = normalize_dynamic_arg_dims(dynamic_arg_dims)
    user_flat, _ = pytree.tree_flatten(inputs)
    dynamic_dims = _resolve_dynamic_dims(user_flat, inputs, mapping)

    # Equal sample sizes do not imply equality across future batches.
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv(duck_shape=False))
    fake_args = [fake_mode.from_tensor(value, static_shapes=True) for value in state_flat]
    for index, value in enumerate(user_flat):
        if not isinstance(value, torch.Tensor):
            fake_args.append(value)
            continue
        if value.layout != torch.strided:
            raise ValueError("Dynamic graph inputs must use torch.strided layout")
        dims = dynamic_dims.get(id(value), set()) | _marked_dynamic_dims(value)
        context = StatelessSymbolicContext(
            dynamic_sizes=[DimDynamic.DYNAMIC if dim in dims else DimDynamic.STATIC for dim in range(value.ndim)]
        )
        fake_args.append(fake_mode.from_tensor(value, source=LocalSource(f"input_{index}"), symbolic_context=context))
    return fake_mode, tuple(fake_args)


class InputGuards:
    """Check input metadata, constants and traced shape branches before execution.

    The graph is called directly, so Dynamo will not check its guards for us.
    Only user tensors participate: FSDP may legitimately shard live model state.
    No real input tensors or storage are retained here.
    """

    def __init__(
        self, inputs: list[Any], fake_inputs: tuple[Any, ...], shape_env: ShapeEnv | None,
    ) -> None:
        """Capture trace-time input metadata, constants, aliases and shape guards."""
        self.shape_env = shape_env
        self.fake_tensors = [value for value in fake_inputs if isinstance(value, torch.Tensor)]
        self.leaves = [self._metadata(value) for value in inputs]
        self.aliases = self._aliases(inputs)
        self.dynamic_ranges = [
            (index, bound.dim, bound.min, bound.max)
            for index, value in enumerate(inputs) if isinstance(value, torch.Tensor)
            for bound in getattr(value, "_dynamo_dynamic_range", ())
            if bound.min is not None or bound.max is not None
        ]
        self._check_ranges(inputs)
        self.expression = None
        self.refresh()

    def _check_ranges(self, inputs: list[Any]) -> None:
        """Enforce the original producer's bounds even when replay tensors are unmarked."""
        for index, dim, minimum, maximum in self.dynamic_ranges:
            size = inputs[index].shape[dim]
            if (minimum is not None and size < minimum) or (maximum is not None and size > maximum):
                raise ValueError(
                    f"Graph input {index} dimension {dim} size {size} violates mark_dynamic "
                    f"bounds (min={minimum}, max={maximum})"
                )

    def _metadata(self, value: Any) -> tuple:
        """Describe one trace-time leaf for equality checks at replay."""
        if isinstance(value, torch.Tensor):
            metadata = (
                type(value), value.ndim, value.dtype, value.device, value.layout, value.requires_grad,
                value.is_conj(), value.is_neg(), value.is_inference(),
            )
            if self.shape_env is None:
                return (*metadata, tuple(value.shape), value.stride() if value.layout == torch.strided else None)
            return metadata
        if isinstance(value, float):
            # Python equality ignores the sign of zero, which traced branches may observe.
            return (type(value), struct.pack(">d", value))
        return (type(value), value)

    @staticmethod
    def _aliases(inputs: list[Any]) -> list[tuple[int, int]]:
        """Record first-occurrence object and storage-sharing indices."""
        # Keep only first-occurrence indices so fresh allocations with the same
        # sharing pattern are valid and no input storage survives in the guard.
        objects = {}
        storages = {}
        aliases = []
        for index, value in enumerate(inputs):
            if not isinstance(value, torch.Tensor):
                continue
            owner = objects.setdefault(id(value), index)
            storage = storages.setdefault(value.untyped_storage(), index) if value.layout == torch.strided else owner
            aliases.append((owner, storage))
        return aliases

    def refresh(self) -> None:
        """Include constraints introduced by tracing and graph passes."""
        if self.shape_env is None:
            return
        self.expression = self.shape_env.produce_guards_expression(self.fake_tensors, ignore_static=False)

    def validate(self, inputs: list[Any]) -> None:
        """Reject incompatible inputs before any graph or collective is executed."""
        if [self._metadata(value) for value in inputs] != self.leaves:
            raise ValueError(
                "Graph input rank, dtype, device, layout, requires_grad, tensor type, tensor flags, shape/stride "
                "or Python constant changed"
            )
        if self._aliases(inputs) != self.aliases:
            raise ValueError("Graph input tensor aliasing changed since compilation")
        self._check_ranges(inputs)
        tensors = [value for value in inputs if isinstance(value, torch.Tensor)]
        if self.expression and not self.shape_env.evaluate_guards_expression(self.expression, tensors):
            raise ValueError(
                "Graph input shape/stride violates the traced shape guards. Check unmarked static dimensions, "
                "related input sizes and shape-dependent branches. Compile with representative dynamic sizes > 1; "
                "sizes 0/1 and Python shape branches may specialize the graph."
            )
