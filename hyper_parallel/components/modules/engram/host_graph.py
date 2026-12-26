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
"""Joint graph lookup boundary for CPU-resident Engram tables."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import torch

from .parallel_engram import host_lookup

if TYPE_CHECKING:
    from .host_engram_table import HostEngramTable


class HostGraphContext:
    """Bind one trace or replay. A slot denotes a call site, even for a shared table."""

    def __init__(self, tables: Mapping[str, HostEngramTable]) -> None:
        """Create per-invocation state for the model's external tables.

        Args:
            tables: Live Host tables indexed by fully qualified name.
        """
        self.tables = tables
        self.targets: list[torch.Tensor] = []
        self.routes: dict[int, tuple[HostEngramTable, torch.Tensor, torch.Tensor]] = {}

    def trace_lookup(self, table: HostEngramTable, ids: torch.Tensor) -> torch.Tensor:
        """Differentiate the expanded rows without tracing the table or data-dependent unique count.

        Args:
            table: External owner of the CPU weight.
            ids: Global IDs for this invocation.
        """
        name = next(name for name, value in self.tables.items() if value is table)
        slot = len(self.targets) if table.weight.requires_grad and torch.is_grad_enabled() else -1
        rows = _lookup(ids, name, slot, table.width, table.lookup_compute_dtype)
        if slot >= 0:
            self.targets.append(rows.requires_grad_(True))
        return rows

    def accumulate(self, gradients: list[torch.Tensor | None]) -> None:
        """Run index-select backward before copying unique row gradients to CPU.

        Args:
            gradients: Gradients of the expanded rows in call-site order.
        """
        for slot, grad in enumerate(gradients):
            if grad is None:
                continue
            table, unique_ids, inverse = self.routes[slot]
            values = torch.ops.aten.index_select_backward.default(
                grad.reshape(-1, table.width), [unique_ids.numel(), table.width], 0, inverse,
            )
            table.append_rows(unique_ids, values.cpu().float().contiguous())


_ACTIVE: ContextVar[HostGraphContext | None] = ContextVar("host_engram_graph", default=None)


@contextmanager
def host_graph_context(tables: Mapping[str, HostEngramTable]) -> Iterator[HostGraphContext]:
    """Limit routing metadata to one graph invocation, including failed invocations.

    Args:
        tables: Tables owned by the current model, keyed by fully qualified name.
    """
    context = HostGraphContext(tables)
    token = _ACTIVE.set(context)
    try:
        yield context
    finally:
        _ACTIVE.reset(token)


def active_host_graph() -> HostGraphContext | None:
    """Return the current graph scope, or None for ordinary eager lookup."""
    return _ACTIVE.get()


@torch.library.custom_op("hyper_parallel::host_engram_lookup", mutates_args=())
def _lookup(ids: torch.Tensor, name: str, slot: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Resolve the live table at execution time so optimizer updates are visible on every replay."""
    context = _ACTIVE.get()
    if context is None:
        raise RuntimeError("Host Engram lookup requires an active joint graph")
    table = context.tables[name]
    if table.width != width or table.lookup_compute_dtype != dtype:
        raise RuntimeError("Host Engram lookup metadata changed after tracing")

    def save_indices(unique_ids: torch.Tensor, inverse: torch.Tensor) -> None:
        # Recompute refreshes the same call site. Only the graph output commits its gradient.
        context.routes[slot] = (table, unique_ids, inverse)

    return host_lookup(table, ids, save_indices=save_indices if slot >= 0 else None)


@_lookup.register_fake
def _fake_lookup(ids: torch.Tensor, name: str, slot: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    del name, slot
    return ids.new_empty((*ids.shape, width), dtype=dtype)
