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
"""PyTorch device primitives used by the activation-swap implementation."""

from __future__ import annotations

__all__ = [
    "Tensor",
    "get_device_handle",
    "new_stream",
    "get_stream_context",
    "get_current_stream",
    "new_event",
    "record_stream",
    "no_grad",
    "preserve_version_counter",
    "cat",
    "empty_like",
    "tree_map",
    "get_element_size",
    "alloc_tensor_buffer",
    "register_forward_pre_hook",
    "register_full_backward_hook",
    "register_full_backward_pre_hook",
]

from typing import Any

import torch
from torch import Tensor

from hyper_parallel.core.host_affinity.host_memory_allocator import allocate_host_memory, allocate_host_memory_like
from hyper_parallel.core.utils.communication import get_device_handle
from hyper_parallel.tools.dryrun.simulation import (
    hold_for_simulated_stream,
    is_device_runtime_simulated,
    simulated_device_handle,
)


def _stream_owner():
    """Return the namespace owning streams and events for this process.

    Under logical simulation the process never binds an accelerator, so stream
    and event primitives come from the simulated handle: every transfer then
    completes in host program order, which preserves the storage lifecycle the
    swap state machine expresses while dropping only device-side overlap.
    """
    if is_device_runtime_simulated():
        return simulated_device_handle()
    return get_device_handle()


def new_stream():
    """Create a new device stream on the current accelerator."""
    return _stream_owner().Stream()


def get_stream_context():
    """Return the device stream context manager (``npu.stream`` / ``cuda.stream``)."""
    return _stream_owner().stream


def get_current_stream():
    """Return the current device stream."""
    return _stream_owner().current_stream()


def new_event():
    """Create a new device event on the current accelerator."""
    return _stream_owner().Event()


def record_stream(tensor: Tensor, stream: Any) -> None:
    """Reserve ``tensor``'s storage for ``stream`` until its pending work ends.

    Under simulation the reference is held until the next simulated wait —
    the same point a real caching allocator could first reclaim it — so the
    logical lifetime of staging buffers is conservative, never shorter than
    the real one.

    Args:
        tensor: Tensor whose storage the stream will read.
        stream: Stream that reads the storage asynchronously.
    """
    if is_device_runtime_simulated():
        hold_for_simulated_stream(tensor)
        return
    tensor.record_stream(stream)


def no_grad():
    """Return ``torch.no_grad()``."""
    return torch.no_grad()


def preserve_version_counter(tensor):
    """Temporarily keep the tensor version counter unchanged across an in-place write."""
    return torch.autograd._unsafe_preserve_version_counter(tensor)  # pylint: disable=W0212


def cat(tensors, dim=0):
    """Concatenate tensors along *dim*."""
    return torch.cat(tensors, dim=dim)


def empty_like(
    tensor: Tensor, *, dtype: torch.dtype | None = None,
    device: str | torch.device | None = None, pin_memory: bool = False,
) -> Tensor:
    """Allocate an uninitialized tensor shaped like *tensor*.

    Args:
        tensor: Tensor whose shape, dtype and layout are matched.
        dtype: Optional override of the result dtype.
        device: Optional override of the result device.
        pin_memory: Request pinned host memory.
    """
    target = tensor.device if device is None else torch.device(device)
    if target.type == "cpu":
        return allocate_host_memory_like(tensor, dtype=dtype, pin_memory=pin_memory)
    return torch.empty_like(tensor, dtype=dtype, device=device, pin_memory=pin_memory)


def tree_map(fn, tree):
    """Apply *fn* to every leaf of *tree* and rebuild the same structure.

    Args:
        fn: Callable applied to each leaf.
        tree: Nested structure of tensors and containers.
    """
    return torch.utils._pytree.tree_map(fn, tree)  # pylint: disable=W0212


def get_element_size(tensor) -> int:
    """Return the size in bytes of one element of *tensor*."""
    return tensor.element_size()


def alloc_tensor_buffer(
    numel: int, dtype: torch.dtype, device: str | torch.device | None = "cpu", pin_memory: bool = False,
) -> Tensor:
    """Allocate an uninitialized 1-D tensor buffer.

    Args:
        numel: Number of elements to allocate.
        dtype: Element type of the buffer.
        device: Device to allocate on.
        pin_memory: Request pinned host memory.
    """
    target = torch.get_default_device() if device is None else torch.device(device)
    if target.type == "cpu":
        return allocate_host_memory(numel, dtype, pin_memory=pin_memory)
    return torch.empty(numel, dtype=dtype, device=device, pin_memory=pin_memory)


def register_forward_pre_hook(module, hook, prepend=False, with_kwargs=False):
    """Register a forward pre-hook on *module*, ignoring *prepend*."""
    del prepend
    return module.register_forward_pre_hook(hook, with_kwargs=with_kwargs)


def register_full_backward_hook(module, hook, prepend=False):
    """Register a full backward hook on *module*, ignoring *prepend*."""
    del prepend
    return module.register_full_backward_hook(hook)


def register_full_backward_pre_hook(module, hook, prepend=False):
    """Register a full backward pre-hook on *module*, ignoring *prepend*."""
    del prepend
    return module.register_full_backward_pre_hook(hook)
