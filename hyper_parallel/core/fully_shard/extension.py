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
"""Parameter extensions for FSDP communication buffers."""

from dataclasses import dataclass
from typing import Any, Literal, Optional

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.core.fully_shard.hsdp_utils import apply_gradient_scaling_factor


class PaddedGradient:
    """Allocate logical gradients backed by equal-size dim-zero communication slots.

    Only the gradient or the in-flight collective owns the allocation. A weak
    storage identity survives autograd detaching a producer output, without
    keeping unused gradients alive when a hook replaces them.
    """

    def __init__(self, shape: torch.Size, capacity: int) -> None:
        """Record the logical gradient shape and the padded element count across ranks."""
        self.shape = shape
        self.capacity = capacity
        self._storage: Optional[StorageWeakRef] = None

    def _allocate(self, like: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        flat = like.new_empty(self.capacity, dtype=dtype)
        flat[self.shape.numel():].zero_()
        return flat, flat[:self.shape.numel()].view(self.shape)

    def request_output(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """Offer a fresh logical view to a kernel that overwrites the entire gradient.

        Args:
            weight: Unsharded weight defining the output device and dtype.
        """
        # A hook can retain a detached alias. Keep it separate from in-place accumulation and scaling.
        if weight._backward_hooks or weight._post_accumulate_grad_hooks:  # pylint: disable=protected-access
            return None
        if weight.grad is not None or (self._storage is not None and not self._storage.expired()):
            return None
        flat, output = self._allocate(weight, weight.dtype)
        self._storage = StorageWeakRef(flat.untyped_storage())
        return output

    def _owns(self, grad: torch.Tensor, dtype: torch.dtype) -> bool:
        return (self._storage is not None and grad.dtype == dtype and grad.shape == self.shape
                and grad.is_contiguous() and grad.storage_offset() == 0
                and not grad.is_neg() and not grad.is_conj()
                and self._storage == StorageWeakRef(grad.untyped_storage())
                and grad.untyped_storage().nbytes() == self.capacity * grad.element_size())

    def prepare(self, grad: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Keep a valid logical view across accumulation steps.

        Args:
            grad: First local gradient in the accumulation window.
            dtype: Precision for accumulation and reduction.
        """
        if self._owns(grad, dtype):
            return grad
        flat, logical = self._allocate(grad, dtype)
        self._storage = StorageWeakRef(flat.untyped_storage())
        return logical.copy_(grad)

    def reduce_input(self, grad: torch.Tensor, dtype: torch.dtype, factor: Any) -> torch.Tensor:
        """Scale valid elements once and expose the entire allocation to reduce-scatter.

        Args:
            grad: Logical gradient after local accumulation.
            dtype: Reduction dtype.
            factor: Optional scaling factor applied before reduction.
        """
        if self._owns(grad, dtype):
            logical = grad
            flat = logical.as_strided((self.capacity,), (1,))
        else:
            # A one-shot conversion does not need to register storage with autograd.
            flat, logical = self._allocate(grad, dtype)
            logical.copy_(grad)
        apply_gradient_scaling_factor(logical, factor)
        return flat


@dataclass(frozen=True)
class FSDPGatherContext:
    """Geometry and target computation passed to a parameter's pre-gather hook.

    Args:
        shape: Full parameter shape in the source TP/EP domain.
        padded_shard_shape: Equal-sized logical communication shard.
        phase: Forward or backward.
        reshard_after_forward: Whether forward storage is released before backward.
        world_size: Number of shards participating in the gather.
    """

    shape: tuple[int, ...]
    padded_shard_shape: tuple[int, ...]
    phase: Literal["forward", "backward"] = "forward"
    reshard_after_forward: bool = True
    world_size: int = 1


def is_fsdp_local_tensor_extension(tensor: torch.Tensor) -> bool:
    """Return whether a local tensor declares the generic FSDP extension protocol."""
    return getattr(tensor, "_hp_fsdp_extension", False) is True


def validate_fsdp_local_tensor_extension(tensor: torch.Tensor) -> bool:
    """Identify an extension and require both parameter-gather hooks."""
    if not is_fsdp_local_tensor_extension(tensor):
        return False
    if any(not callable(getattr(tensor, name, None))
           for name in ("fsdp_pre_all_gather", "fsdp_post_all_gather")):
        raise ValueError("An FSDP local tensor extension must implement both pre/post all-gather hooks")
    return True


def fsdp_pre_all_gather(
    local_tensor: torch.Tensor, context: FSDPGatherContext,
) -> tuple[torch.Tensor, Any]:
    """Call the parameter hook and validate its single communication buffer.

    Args:
        local_tensor: Parameter representation implementing the pre hook.
        context: Geometry and target computation supplied by FSDP.

    Returns:
        A contiguous one-dimensional tensor and opaque metadata. When FSDP skips
        all-gather, it uses this tensor directly and may resize its storage to zero
        during resharding. The tensor must not share storage with the local weight
        shard or any other data that must survive resharding.
    """
    result = local_tensor.fsdp_pre_all_gather(context)
    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError("fsdp_pre_all_gather() must return (tensor, metadata)")
    tensor, metadata = result
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1 or not tensor.is_contiguous():
        raise ValueError("fsdp_pre_all_gather() must return a contiguous one-dimensional Tensor")
    return tensor, metadata


def fsdp_post_all_gather(
    local_tensor: torch.Tensor, gathered: torch.Tensor, metadata: Any, *, out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Call the parameter hook to rebuild or refresh the complete parameter.

    Args:
        local_tensor: Parameter representation implementing the post hook.
        gathered: Completed communication buffer.
        metadata: Opaque information returned by the pre hook.
        out: Existing full parameter whose identity must be preserved.
    """
    result = local_tensor.fsdp_post_all_gather(gathered, metadata, out=out)
    if not isinstance(result, torch.Tensor):
        raise ValueError("fsdp_post_all_gather() must return a Tensor")
    if not validate_fsdp_local_tensor_extension(result):
        raise ValueError("fsdp_post_all_gather() must return an FSDP local tensor extension")
    if out is not None and result is not out:
        raise ValueError("fsdp_post_all_gather(..., out=...) must return the exact out object")
    return result
