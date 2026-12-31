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
"""Joint FX bindings for VP=1 external Engram tables.

Only request-shaped tensors cross the FX boundary. A per-invocation context
resolves FQNs to live owners, including after an optimizer update. Fake
kernels neither touch CPU storage nor publish any sparse contributions.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

import torch
from torch.fx.node import has_side_effect

from . import parallel_engram

_TABLES: ContextVar[Mapping[str, Any]] = ContextVar("engram_tables", default={})


@contextmanager
def bind_tables(tables: Mapping[str, Any]) -> Iterator[None]:
    """Scope table access to this trace or graph invocation."""
    token = _TABLES.set(tables)
    try:
        yield
    finally:
        _TABLES.reset(token)


@torch.library.custom_op("hyper_parallel::host_engram_lookup", mutates_args=())
def _lookup(ids: torch.Tensor, name: str, width: int) -> torch.Tensor:
    table = _TABLES.get()[name]
    if table.width != width:
        raise RuntimeError("Host Engram graph table width changed")
    return parallel_engram.host_lookup(table, ids)


@_lookup.register_fake
def _fake_lookup(ids: torch.Tensor, name: str, width: int) -> torch.Tensor:
    del name
    return ids.new_empty((*ids.shape, width), dtype=torch.bfloat16)


@torch.library.custom_op("hyper_parallel::host_engram_backward", mutates_args=())
def _append(ids: torch.Tensor, grad: torch.Tensor, name: str) -> None:
    """Sum gradients for repeated row IDs and append them to the Host table."""
    table = _TABLES.get()[name]
    # Rebuild the request map from this invocation. Keeping a mutable saved
    # map in the table would alias microbatches and checkpoint replays.
    unique, inverse = torch.unique(ids.reshape(-1).long(), sorted=True, return_inverse=True)
    rows = torch.ops.aten.index_select_backward.default(
        grad.reshape(-1, table.width), [unique.numel(), table.width], 0, inverse,
    )
    owner_ids = unique.cpu()
    gradients = rows.cpu()
    table.record_transfer("backward_ids", unique, owner_ids)
    table.record_transfer("gradients", rows, gradients)
    table.record_backward(rows)
    table.append_rows(owner_ids, gradients.float().contiguous())


@_append.register_fake
def _fake_append(ids: torch.Tensor, grad: torch.Tensor, name: str) -> None:
    """Mirror the backward operator without writing gradients during tracing."""
    del ids, grad, name


# Validation, stage agreement and transfer accounting are observable even
# when a caller discards the embedding result.
has_side_effect(torch.ops.hyper_parallel.host_engram_lookup.default)

# The sparse optimizer consumes this write outside FX. Keep it live through
# dead-code elimination even though no dense gradient slot exists for it.
BACKWARD_OP = torch.ops.hyper_parallel.host_engram_backward.default
has_side_effect(BACKWARD_OP)


class _JointRows(torch.autograd.Function):
    """Use the CPU leaf only as an autograd edge during make_fx capture."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, ids: torch.Tensor, name: str) -> torch.Tensor:
        ctx.name = name
        # Disjoint views of a reusable ID buffer share a version counter.
        # Keep this invocation's request independent of subsequent writes.
        request = ids.clone(memory_format=torch.contiguous_format)
        ctx.save_for_backward(request)
        return _lookup(request, name, weight.shape[1])

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[None, None, None]:
        (ids,) = ctx.saved_tensors
        _append(ids, grad, ctx.name)
        return None, None, None


def joint_lookup(table: Any, ids: torch.Tensor) -> Optional[torch.Tensor]:
    """Route bound table calls through the request-shaped trace boundary."""
    for name, owner in _TABLES.get().items():
        if table is owner:
            return _JointRows.apply(table.weight, ids, name)
    return None
