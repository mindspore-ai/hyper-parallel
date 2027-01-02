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
"""Shared chunk-loss validation and context-local projection memory policy."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import re

_PROJECTION: ContextVar[tuple[int, bool] | None] = ContextVar("projection_cache", default=None)


@dataclass(frozen=True)
class CCEConfig:
    """Optional Ascend C projection retention per forward invocation.

    Attributes:
        cache: Use "recompute" (default), a byte limit such as "256MiB",
            or "full" to retain the entire padded BF16 projection.
    """

    cache: str = "recompute"

    def __post_init__(self) -> None:
        """Fail during configuration resolution, before allocating any tensors."""
        self.projection()

    def validate_backend(self, selections: Mapping[str, str]) -> None:
        """Prevent non-default CCE settings from being silently ignored.

        Args:
            selections: Configured backends keyed by operator family.
        """
        if self != CCEConfig() and selections.get("chunked_cross_entropy") != "ascendc":
            raise ValueError("cce options require ops.chunked_cross_entropy: ascendc")

    def projection(self) -> tuple[int, bool]:
        """Return the per-call byte allowance and full-storage flag."""
        if not isinstance(self.cache, str):
            raise TypeError("cce.cache must be a string, e.g. '256MiB', 'recompute' or 'full'")
        if self.cache in ("recompute", "full"):
            return 0, self.cache == "full"
        match = re.fullmatch(r"([1-9][0-9]{0,18})(MiB|GiB|B)", self.cache)
        if match:
            size = int(match[1]) * {"B": 1, "MiB": 2**20, "GiB": 2**30}[match[2]]
            if size < 2**63:
                return size, False
        raise ValueError("cce.cache expects 'recompute', 'full' or a positive int64 size like '256MiB'")


def validate_chunk_options(chunk_size: int, ignore_index: int) -> None:
    """Validate scalar chunk-loss options.

    Args:
        chunk_size: Positive sequence block size.
        ignore_index: Label excluded from the loss.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError(
            f"chunk_size must be an integer, got {type(chunk_size).__name__}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError(
            f"ignore_index must be an integer, got {type(ignore_index).__name__}"
        )


def projection_options(config: CCEConfig = CCEConfig()) -> tuple[int, bool]:
    """Return the additional per-call projection bytes and full-storage request.

    Args:
        config: Policy applied when no local override is active.
    """
    override = _PROJECTION.get()
    return config.projection() if override is None else override


@contextmanager
def projection_cache(
    *, cache_bytes: int = 0, max_live_graphs: int = 1, store_logits: bool = False,
) -> Iterator[None]:
    """Allocate a projection allowance across concurrently retained training graphs.

    Args:
        cache_bytes: Total BF16 projection payload budget on this rank.
        max_live_graphs: Upper bound supplied by the training schedule. Each
            invocation receives at most cache_bytes // max_live_graphs bytes.
        store_logits: Explicitly save all projected tiles, without a byte limit.

    Notes:
        The default recomputes the projection. This hint affects Ascend C only.
        It excludes inputs, outputs, workspaces and allocator rounding. Cover
        forward and checkpoint replay with the same context. The caller bounds
        the number of live graphs, including repeated forward calls per batch.
    """
    if isinstance(cache_bytes, bool) or not isinstance(cache_bytes, int) or not 0 <= cache_bytes < 2**63:
        raise ValueError("cache_bytes must be a nonnegative int64")
    if isinstance(max_live_graphs, bool) or not isinstance(max_live_graphs, int) or max_live_graphs < 1:
        raise ValueError("max_live_graphs must be a positive integer")
    if not isinstance(store_logits, bool):
        raise TypeError("store_logits must be a bool")
    if cache_bytes and store_logits:
        raise ValueError("store_logits and cache_bytes are mutually exclusive")
    token = _PROJECTION.set((cache_bytes // max_live_graphs, store_logits))
    try:
        yield
    finally:
        _PROJECTION.reset(token)
