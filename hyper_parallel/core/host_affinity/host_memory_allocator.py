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
"""Allocate CPU tensors with independent NUMA affinity and page locking."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .host_memory_affinity import host_memory_affinity_scope


def allocate_host_memory(numel: int, dtype: torch.dtype, *, pin_memory: bool = False) -> torch.Tensor:
    """Allocate an uninitialized flat CPU buffer, optionally page-locked."""
    with host_memory_affinity_scope():
        return torch.empty(numel, dtype=dtype, device="cpu", pin_memory=pin_memory)


def allocate_host_memory_like(
    source: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    pin_memory: bool = False,
    allow_unpinned_fallback: bool = False,
    initialize: Callable[[torch.Tensor], object] | None = None,
) -> torch.Tensor:
    """Allocate a CPU mirror and optionally perform its first write under the same affinity.

    Args:
        source: Tensor whose shape and layout to preserve.
        dtype: Optional element type override.
        pin_memory: Request page-locked memory.
        allow_unpinned_fallback: Retry a failed pinned allocation with ordinary CPU memory.
        initialize: Optional in-place initializer. Its errors propagate without retry.
    """
    with host_memory_affinity_scope():
        try:
            result = torch.empty_like(source, dtype=dtype, device="cpu", pin_memory=pin_memory)
        except RuntimeError:
            if not pin_memory or not allow_unpinned_fallback:
                raise
            result = torch.empty_like(source, dtype=dtype, device="cpu", pin_memory=False)
        if initialize is not None:
            initialize(result)
        return result
