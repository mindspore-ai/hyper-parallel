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
"""Bounded CPU tensor transport for native metadata windows."""

from __future__ import annotations

import mmap
import os
import tempfile
import weakref
from collections import Counter, deque
from dataclasses import dataclass
from multiprocessing.reduction import DupFd
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten


@dataclass(frozen=True)
class _TensorSlice:
    offset: int
    shape: torch.Size
    dtype: torch.dtype


class _WindowWriter:
    """Map the two slots once in the spawned producer."""

    def __init__(self, handle: Any, capacity: int, threshold: int) -> None:
        fd = handle.detach()
        try:
            self._mapping = mmap.mmap(fd, 0)
        finally:
            os.close(fd)
        self._capacity = capacity
        self._threshold = threshold

    def pack(self, batches: deque, slot: int) -> deque:
        """Copy eligible leaves into the requested slot without changing dataset objects.

        Args:
            batches: Ordered micro-batches from a single host window.
            slot: Free slot offered by the parent for this request.
        """
        offset = 0
        start = slot * self._capacity
        leaves, spec = tree_flatten(list(batches), is_leaf=_is_size)
        # The regular reducers preserve storage aliasing. Copy only independent tensors.
        pointers = [_storage_pointer(leaf) for leaf in leaves]
        counts = Counter(pointers)
        for index, (value, pointer) in enumerate(zip(leaves, pointers)):
            if pointer is None or counts[pointer] != 1 or not _can_copy(value):
                continue
            if value.nbytes < self._threshold or offset + value.nbytes > self._capacity:
                continue
            target = torch.frombuffer(self._mapping, dtype=value.dtype, count=value.numel(), offset=start + offset)
            target.view(value.shape).copy_(value)
            leaves[index] = _TensorSlice(offset, value.shape, value.dtype)
            offset = (offset + value.nbytes + 63) // 64 * 64
        return deque(tree_unflatten(leaves, spec))


def _is_size(value: Any) -> bool:
    """Keep torch.Size metadata intact when flattening nested batches."""
    return isinstance(value, torch.Size)


def _storage_pointer(value: Any) -> int | None:
    """Only inspect ordinary dense CPU tensors, leaving subclass dispatch to PyTorch."""
    if (value.__class__ is torch.Tensor and value.device.type == "cpu" and value.layout == torch.strided
            and not value.is_nested and value.numel()):
        return value.untyped_storage().data_ptr()
    return None


def _can_copy(value: torch.Tensor) -> bool:
    return (not value.requires_grad and not value.is_quantized and value.is_contiguous()
            and not value.is_conj() and not value.is_neg() and not any(getattr(value, "names", ())))


class SharedWindowBuffer:
    """Parent-owned pair of slots for a producer with one outstanding request.

    Each request grants the child one free slot or falls back to ordinary IPC.
    Tensor storage owns the received memoryview until all its aliases are gone,
    even if a CPU consumer retains a batch across loader shutdown or epoch reset.
    """

    def __init__(self, slot_mib: int, threshold: int) -> None:
        """Reserve the complete file before exposing any writable tensor views."""
        self._capacity = slot_mib * 1024**2
        self._threshold = threshold
        self._file = tempfile.TemporaryFile(dir="/dev/shm")
        try:
            # A sparse mapping could SIGBUS during a later copy on a full tmpfs.
            os.posix_fallocate(self._file.fileno(), 0, 2 * self._capacity)
            self._mapping = mmap.mmap(self._file.fileno(), 0)
        except BaseException:
            self._file.close()
            raise
        self._views: list[weakref.ReferenceType | None] = [None, None]
        self._next = 0

    def __reduce__(self) -> tuple:
        """Pass an anonymous file descriptor to the producer during spawn."""
        return _WindowWriter, (DupFd(self._file.fileno()), self._capacity, self._threshold)

    def available_slot(self) -> int | None:
        """Offer an unused slot; never block the reader on a retained CPU batch."""
        for slot in (self._next, 1 - self._next):
            view = self._views[slot]
            if view is None or view() is None:
                self._next = 1 - slot
                return slot
        return None

    def unpack(self, batches: deque, slot: int) -> deque:
        """Restore CPU views and track the lifetime of the complete window.

        Args:
            batches: Window containing descriptors and regular IPC payloads.
            slot: Index granted to the child for this window.
        """
        start = slot * self._capacity
        view = memoryview(self._mapping)[start:start + self._capacity]
        self._views[slot] = weakref.ref(view)

        def _restore(value: Any) -> Any:
            if not isinstance(value, _TensorSlice):
                return value
            tensor = torch.frombuffer(view, dtype=value.dtype, count=value.shape.numel(), offset=value.offset)
            return tensor.view(value.shape)

        return deque(tree_map(_restore, batch, is_leaf=_is_size) for batch in batches)

    def close(self) -> None:
        """Drop ownership without invalidating tensors still held by the caller."""
        self._file.close()
        self._mapping = None
