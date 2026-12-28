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
"""Causal window attention over contiguous CP shards with owner-local queries."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import accumulate
from typing import Any, Callable

import torch
import torch.distributed as dist

from hyper_parallel.components.attention_layout import valid_token_ranges, validate_window_ranges
from hyper_parallel.core.utils.communication import (
    _is_tracing_or_compiling, differentiable_all_to_all_single_async, wait_async_tensor,
)
from hyper_parallel.distributed.context_parallel.sequence_dispatch import sliding_window_halos


WINDOW_EXCHANGES = ("window_a2av", "window_p2p")


@dataclass(frozen=True)
class _Row:
    start: int
    end: int
    receive: int
    send: int


@dataclass(frozen=True)
class WindowPlan:
    """Host-only layout for one rank. Row offsets are local, endpoints are cumulative TND counts."""

    length: int
    rows: tuple[_Row, ...]
    query_ends: tuple[int, ...]
    key_ends: tuple[int, ...]
    exchange: bool
    window: int
    pad_first_key: bool = False

    def align_full_window(self) -> WindowPlan:
        """Align a single dense TND segment locally, keeping its wire format unchanged."""
        if (len(self.rows) != 1 or self.query_ends != (self.length,) or self.length % 128 or self.window % 128
                or self.rows[0].receive != self.window - 1 or self.pad_first_key):
            return self
        # Right alignment places this extra row W positions before the first
        # query. It lies outside every inclusive W-token causal window.
        return replace(self, key_ends=(self.key_ends[0] + 1,), pad_first_key=True)

    @property
    def full(self) -> bool:
        """Whether all local tokens are valid."""
        return bool(self.query_ends) and self.query_ends[-1] == self.length * len(self.rows)

    def split_valid(self, tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split the compact batch at the original row boundaries.

        Args:
            tensor: Compact tensor with one leading batch row.
        """
        return tensor.squeeze(0).split([row.end - row.start for row in self.rows])

    def compact(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select the valid local rows from B,S,... without reading device metadata.

        Args:
            tensor: Physical tensor with batch and sequence as its first two dimensions.
        """
        if self.full:
            return tensor.flatten(0, 1).unsqueeze(0)
        if len(self.rows) == 1:
            return tensor[:, self.rows[0].start:self.rows[0].end]
        return torch.cat([tensor[i, row.start:row.end] for i, row in enumerate(self.rows)]).unsqueeze(0)

    def restore(self, output: torch.Tensor) -> torch.Tensor:
        """Restore physical batch rows, including leading/trailing padding and empty rows.

        Args:
            output: Compact attention output in BSND layout.
        """
        if self.full:
            return output.reshape(len(self.rows), self.length, *output.shape[2:])
        if len(self.rows) == 1:
            row = self.rows[0]
            # Keep padding on the TND tensor. Stacking a single row copies the whole output.
            restored = torch.nn.functional.pad(output.squeeze(0), (0, 0, 0, 0, row.start, self.length - row.end))
            return restored.unsqueeze(0)
        parts = self.split_valid(output)
        return torch.stack([part if row.end - row.start == self.length else
                            torch.nn.functional.pad(part, (0, 0, 0, 0, row.start, self.length - row.end))
                            for part, row in zip(parts, self.rows)])

    def options(self) -> dict[str, Any]:
        """Use a different right alignment for every document fragment."""
        return {"sliding_window": self.window, "is_causal": True,
                "actual_seq_qlen": self.query_ends, "actual_seq_kvlen": self.key_ends}


def _row_boundaries(ends, batch, width):
    start = 0
    for base in range(0, batch * width, width):
        stop = bisect_right(ends, base + width)
        if start == stop or ends[stop - 1] != base + width:
            raise ValueError("Neighbor SWA requires documents within each row. Flatten spanning documents before CP")
        yield (0, *(value - base for value in ends[start:stop]))
        start = stop


def _row_halos(boundaries, low, high, length, size, window):
    """Determine the same active document cuts and predecessor lengths on every rank."""
    width = length * size
    if not 0 <= low <= high <= width:
        raise ValueError("Invalid global padding range for window attention")
    # Cuts in padding have no consumers. A left padding boundary resets history.
    active = (low, *(end for end in boundaries if low < end < high), high)
    bounds = boundaries if low == 0 and high == width else tuple(sorted({0, *active, width}))
    halos = sliding_window_halos(bounds, length, size, window)
    halos = tuple(count if low < peer * length < high else 0 for peer, count in enumerate(halos))
    if max(halos) > length:
        raise ValueError("SWA crosses more than one preceding shard. Use an equivalent full KV exchange")
    return active, halos


def _validate_window_layout(ends, batch, length, size, rank, window, valid_ranges):
    """Check the global geometry and fill default per-row document and padding metadata."""
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        raise ValueError("Neighbor SWA requires a positive integer sliding_window including the current token")
    if min(batch, length, size) < 1 or not 0 <= rank < size:
        raise ValueError("Invalid batch or CP shard for window attention")
    width = length * size
    ends = ends or tuple(range(width, batch * width + 1, width))
    if ends[-1] != batch * width or any(x >= y for x, y in zip((0, *ends), ends)):
        raise ValueError("Window document ends must increase and cover the global batch")
    limits = valid_ranges or ((0, width),) * batch
    if len(limits) != batch:
        raise ValueError("Window attention requires one valid range per physical batch row")
    return ends, limits


@lru_cache(maxsize=128, typed=True)
def window_plan(ends: tuple[int, ...], batch: int, length: int, size: int, rank: int,
                window: int, valid_ranges: tuple[tuple[int, int], ...] = ()) -> WindowPlan:
    """Plan every edge from global documents before any rank submits communication.

    Args:
        ends: Global cumulative document ends without a leading zero, or empty for one document per row.
        batch: Number of physical batch rows.
        length: Local length per row before unpadding.
        size: CP world size.
        rank: CP coordinate in sequence order.
        window: Positive causal width including the current token.
        valid_ranges: Optional global [start, end) of valid tokens within each row.
    """
    ends, limits = _validate_window_layout(ends, batch, length, size, rank, window, valid_ranges)
    width = length * size
    rows, queries, keys = [], [], []
    exchange = False
    base = rank * length
    for boundaries, (low, high) in zip(_row_boundaries(ends, batch, width), limits):
        active, halos = _row_halos(boundaries, low, high, length, size, window)
        exchange = exchange or any(halos)
        start = min(length, max(0, low - base))
        end = min(length, max(0, high - base))
        row = _Row(start, end, halos[rank], halos[rank + 1])
        rows.append(row)
        history = row.receive
        for left, right in zip(active, active[1:]):
            count = min(right, base + length) - max(left, base)
            if count > 0:
                queries.append(count)
                keys.append(count + history)
                history = 0
    return WindowPlan(length, tuple(rows), tuple(accumulate(queries)), tuple(accumulate(keys)), exchange, window)


def plan_window_inputs(context: Any, shape: tuple[int, int], ends: tuple[int, ...] | None,
                       window: int, mask: torch.Tensor | None, options: dict) -> WindowPlan:
    """Accept only unambiguous contiguous padding or precomputed global valid intervals.

    Args:
        context: Sequence rank and size.
        shape: Local batch size and physical shard length.
        ends: Cumulative document ends across the global batch.
        window: Causal width including the current token.
        mask: Optional global Boolean padding mask.
        options: Mutable arguments from which padding metadata is consumed.
    """
    batch, length = shape
    width = length * context.size
    ranges = options.pop("window_valid_ranges", None)
    kind = options.pop("attention_mask_kind", "auto")
    if mask is not None:
        if kind == "padding" and mask.shape == (batch, 1, 1, width):
            mask = mask[:, 0, 0, :]
        if (ranges is not None or mask.shape != (batch, width) or kind not in ("padding", "auto")
                or (kind == "auto" and batch == width)):
            raise ValueError("Neighbor SWA supports global padding only, not a pairwise attention mask")
        ranges = valid_token_ranges(mask)
    if ranges is not None:
        ranges = validate_window_ranges(ranges, batch, width)
    return window_plan(tuple(ends or ()), batch, length, context.size, context.rank, window, ranges or ())


@dataclass(frozen=True)
class WindowInputs:
    """Compact BNSD operands with the original physical output layout."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    plan: WindowPlan
    output_state: Any
    attention_mask: None = None

    @property
    def options(self) -> dict[str, Any]:
        """Return a fresh set of kernel arguments for this invocation."""
        return self.plan.options()

    def run(self, attention: Callable) -> tuple[torch.Tensor, None]:
        """Compute attention and restore BSND. Keep all gradient edges on empty and width-one shards.

        Args:
            attention: Local attention implementation for the nontrivial window case.
        """
        if not self.plan.query_ends or self.plan.window == 1:
            groups = self.query.shape[1] // self.value.shape[1]
            output = self.value.repeat_interleave(groups, dim=1).transpose(1, 2)
            output = output + self.query[:, :, :0].sum() + self.key[:, :, :0].sum()
        else:
            output, _ = attention(self)
        return self.plan.restore(output), None


def _post(send, receive, destination, source, group):
    # A non-wrapping chain has a receive-only sink in either direction.
    requests = []
    if receive.shape[0]:
        requests.append(dist.irecv(receive, src=source, group=group))
    if send.shape[0]:
        requests.append(dist.isend(send, dst=destination, group=group))
    return requests


def _post_all_to_all(send, receive, inputs, outputs, group):
    work = dist.all_to_all_single(receive, send, input_split_sizes=inputs, output_split_sizes=outputs,
                                  group=group, async_op=True)
    return (work,)


class _NeighborWait(torch.autograd.Function):
    """Connect an asynchronous one-way exchange to its reverse, even for send-only ranks."""

    @staticmethod
    def forward(ctx: Any, send: torch.Tensor, receive: torch.Tensor, pending: tuple,
                reverse: Callable) -> torch.Tensor:
        """Wait at the first consumer and retain the inverse routing operation.

        Args:
            ctx: Autograd context for the reverse transfer.
            send: Tensor whose gradient comes from the successor.
            receive: Payload written by the predecessor.
            pending: Outstanding forward requests.
            reverse: Callable that submits gradient transfers.
        """
        ctx.reverse = reverse
        ctx.shape = send.shape
        for request in pending:
            request.wait()
        return receive

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        """Return the gradient to the owner of each sent row.

        Args:
            ctx: Saved reverse operation and input shape.
            grad: Gradient of the received payload.
        """
        send = grad.contiguous()
        receive = send.new_empty(ctx.shape)
        for request in ctx.reverse(send, receive):
            request.wait()
        return receive, None, None, None


@dataclass
class _PendingRows:
    send: torch.Tensor
    receive: torch.Tensor
    eager: tuple | None

    def wait(self) -> torch.Tensor:
        """Keep the send tensor live until the corresponding work has completed."""
        if self.eager is None:
            # Functional collectives insert the tensor wait directly in captured graphs.
            return self.receive if _is_tracing_or_compiling() else wait_async_tensor(self.receive)
        return _NeighborWait.apply(self.send, self.receive, *self.eager)


class NeighborGroup:
    """Map sequence neighbors to global P2P peers and process-group split indices."""

    def __init__(self, mesh: Any, *, native_a2av: bool = False) -> None:
        """Borrow the bound one-dimensional CP mesh without constructing new process groups."""
        if not isinstance(native_a2av, bool):
            raise TypeError("swa_a2av_native must be boolean")
        self.native_a2av = native_a2av
        self.group = (mesh.get_group() or dist.group.WORLD) if mesh.size() > 1 else None
        self.size = mesh.size()
        order = tuple(dist.get_process_group_ranks(self.group or dist.group.WORLD)) if self.size > 1 else (0,)
        ranks = tuple(getattr(mesh, "rank_list", order))
        if len(ranks) != self.size or sorted(ranks) != sorted(order):
            raise ValueError("CP mesh must contain the members of the communication group")
        rank = mesh.get_local_rank()
        self.source = ranks[rank - 1] if rank else None
        self.destination = ranks[rank + 1] if rank + 1 < self.size else None
        self.send_index = order.index(self.destination) if self.destination is not None else None
        self.receive_index = order.index(self.source) if self.source is not None else None

    def launch(self, send: torch.Tensor, count: int, backend: str) -> _PendingRows:
        """Exchange only successor-bound rows. The caller supplies the exact predecessor row count.

        Args:
            send: Rows needed by the successor.
            count: Rows expected from the predecessor.
            backend: Window exchange strategy.
        """
        send = send.contiguous()
        if backend == "window_p2p":
            if _is_tracing_or_compiling():
                raise ValueError("Use window_a2av for compiled neighbor exchanges")
            receive = send.new_empty((count, *send.shape[1:]))
            pending = _post(send, receive, self.destination, self.source, self.group)
            reverse = partial(_post, destination=self.source, source=self.destination, group=self.group)
            return _PendingRows(send, receive, (pending, reverse))
        if backend != "window_a2av":
            raise ValueError(f"Unknown window exchange {backend}")
        inputs = [send.shape[0] if i == self.send_index else 0 for i in range(self.size)]
        outputs = [count if i == self.receive_index else 0 for i in range(self.size)]
        if self.native_a2av and not _is_tracing_or_compiling():
            # Eager Work avoids carrying an AsyncCollectiveTensor through splits and views.
            # All ranks participate, including workers with two zero splits.
            receive = send.new_empty((count, *send.shape[1:]))
            pending = _post_all_to_all(send, receive, inputs, outputs, self.group)
            reverse = partial(_post_all_to_all, inputs=outputs, outputs=inputs, group=self.group)
            return _PendingRows(send, receive, (pending, reverse))
        # The shared autograd function traces both directions with explicit inverse
        # splits, keeping wait_tensor outside the mathematical derivative.
        receive = differentiable_all_to_all_single_async(send, inputs, outputs, self.group)
        return _PendingRows(send, receive, None)


class _LocalBanks(torch.autograd.Function):
    """Keep the reverse communication edge without copying both banks on a zero-receive rank."""

    @staticmethod
    def forward(ctx: Any, first: torch.Tensor, second: torch.Tensor,
                received: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the local views and remember the empty payload shape.

        Args:
            ctx: Backward metadata.
            first: Local keys or latent rows.
            second: Local values or rotary rows.
            received: Empty receive tensor carrying the reverse exchange.
        """
        ctx.shape = received.shape
        return first, second

    @staticmethod
    def backward(ctx: Any, first: torch.Tensor, second: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Trigger the inverse exchange even when this rank only sent rows.

        Args:
            ctx: Empty receive shape.
            first: Key or latent gradient.
            second: Value or rotary gradient.
        """
        return first, second, first.new_empty(ctx.shape)


@dataclass
class WindowExchange:
    """Single invocation of a joint K/V or latent/RoPE exchange."""

    plan: WindowPlan
    banks: tuple[torch.Tensor, torch.Tensor]
    pending: _PendingRows | None
    compact: bool = False
    waited: bool = False

    def wait(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Attach the received rows only to their own batch row, retaining empty backward edges."""
        if self.waited:
            raise RuntimeError("A window exchange cannot be waited twice")
        self.waited = True
        if self.pending is None:
            return self.banks if self.compact else tuple(self.plan.compact(bank) for bank in self.banks)
        received = self.pending.wait()
        self.pending = None
        if not self.plan.pad_first_key and received.shape[0] == 0 and not _is_tracing_or_compiling():
            local = self.banks if self.compact else tuple(self.plan.compact(bank) for bank in self.banks)
            return _LocalBanks.apply(*local, received)
        widths = [bank.shape[-1] for bank in self.banks]
        return tuple(self._assemble(bank, halo) for bank, halo in zip(self.banks, received.split(widths, -1)))

    def _assemble(self, bank, halo):
        parts = [bank.new_zeros((1, *bank.shape[2:]))] if self.plan.pad_first_key else []
        cursor = 0
        local = self.plan.split_valid(bank) if self.compact else None
        for i, row in enumerate(self.plan.rows):
            data = local[i] if self.compact else bank[i, row.start:row.end]
            parts.extend((halo[cursor:cursor + row.receive], data))
            cursor += row.receive
        return torch.cat(parts).unsqueeze(0)


def launch_window(plan: WindowPlan, banks: tuple[torch.Tensor, torch.Tensor],
                  group: NeighborGroup, backend: str, *, compact: bool = False) -> WindowExchange:
    """Pack only selected tails of physical B,S or pre-compacted 1,T operands.

    Args:
        plan: Valid local rows and transfer counts.
        banks: Key/value or latent/rotary tensors sharing all but the last dimension.
        group: Sequence neighbors and their process group.
        backend: Transport selected for all ranks.
        compact: Whether the tensors already contain only valid rows.
    """
    if not plan.exchange:
        return WindowExchange(plan, banks, None, compact)
    if len(plan.rows) == 1:
        tails = [bank[0, bank.shape[1] - plan.rows[0].send:] for bank in banks]
    elif compact:
        tails = [torch.cat([part[part.shape[0] - row.send:] for part, row in zip(plan.split_valid(bank), plan.rows)])
                 for bank in banks]
    else:
        tails = [torch.cat([bank[i, plan.length - row.send:] for i, row in enumerate(plan.rows)]) for bank in banks]
    pending = group.launch(torch.cat(tails, dim=-1), sum(row.receive for row in plan.rows), backend)
    return WindowExchange(plan, banks, pending, compact)
