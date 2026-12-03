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
"""Device interval geometry shared by complete and chunked MoonEP transport."""

from __future__ import annotations

from dataclasses import dataclass

import torch



@dataclass(frozen=True)
class RouteGeometry:
    """Placement tables created by build_geometry and consumed while compiling a plan.

    R is the EP size, E the global expert count and S=E/R+replica capacity.
    All counters describe selection rows, not unique token rows. Expert ids
    are global except send_ids, which indexes this rank's home expert prefix.
    These tensors survive graph export until the plan/chunk maps are compiled.
    """

    # [R, E]: source intervals in each expert's global selection axis.
    source_starts: torch.Tensor
    # [E, R]: cumulative destination quota on the same expert axis.
    target_ends: torch.Tensor
    # [E, R]: this source's rows per expert and destination.
    send_rows: torch.Tensor
    # [R, E]: rows from each source received on this rank.
    receive_rows: torch.Tensor
    # [R, R]: aggregate selection rows from source to destination.
    peer_rows: torch.Tensor
    # [S]: home experts then sorted replica slots, including inactive capacity.
    active: torch.Tensor
    # [S]: actual rows per slot; zero marks an unused replica slot.
    groups: torch.Tensor
    # [R]: home matrices sent to each destination.
    weight_send: torch.Tensor
    # [R]: replica matrices received from each home rank.
    weight_recv: torch.Tensor
    # [E]: local home ids in peer order; only weight_send.sum() is valid.
    send_ids: torch.Tensor
    # Scalar: largest total selection count received by any rank.
    max_receive_rows: torch.Tensor

    def to_graph_args(self) -> tuple[torch.Tensor, ...]:
        """Export the fixed eleven-tensor graph ABI without copying storage."""
        return (
            self.source_starts,
            self.target_ends,
            self.send_rows,
            self.receive_rows,
            self.peer_rows,
            self.active,
            self.groups,
            self.weight_send,
            self.weight_recv,
            self.send_ids,
            self.max_receive_rows,
        )

    @classmethod
    def from_graph_args(cls, tensors: tuple[torch.Tensor, ...]) -> RouteGeometry:
        """Decode exactly the route ABI; business fields cannot grow it implicitly."""
        (
            source_starts,
            target_ends,
            send_rows,
            receive_rows,
            peer_rows,
            active,
            groups,
            weight_send,
            weight_recv,
            send_ids,
            max_receive_rows,
        ) = tensors
        return cls(
            source_starts=source_starts,
            target_ends=target_ends,
            send_rows=send_rows,
            receive_rows=receive_rows,
            peer_rows=peer_rows,
            active=active,
            groups=groups,
            weight_send=weight_send,
            weight_recv=weight_recv,
            send_ids=send_ids,
            max_receive_rows=max_receive_rows,
        )


def build_geometry(
    counts: torch.Tensor, allocation: torch.Tensor, rank: int, capacity: int
) -> RouteGeometry:
    """Intersect source/expert and expert/destination intervals entirely on device."""
    ranks, experts = counts.shape
    home_count = experts // ranks
    # The executor admits at most 2**20 entries per source. Keep counter
    # prefixes on the native vector path; INT64 Cumsum otherwise uses AiCPU.
    if counts.device.type == 'npu' and ranks * 2**20 < 2**31:
        counts, allocation = counts.int(), allocation.int()
    source_ends = counts.cumsum(0, dtype=counts.dtype)
    target_ends = allocation.cumsum(1, dtype=allocation.dtype)
    source_starts, target_starts = source_ends - counts, target_ends - allocation
    overlap = (
        torch.minimum(source_ends[:, :, None], target_ends[None])
        - torch.maximum(source_starts[:, :, None], target_starts[None])
    ).clamp_min(0)
    send_rows, receive_rows = overlap[rank].clone(), overlap[:, :, rank].clone()
    peer_rows = overlap.sum(1, dtype=overlap.dtype)
    expert_ids = torch.arange(experts, device=counts.device)
    rank_ids = torch.arange(ranks, device=counts.device)
    remote = (allocation > 0) & (expert_ids[:, None] // home_count != rank_ids[None])
    remote_here = remote[:, rank]
    order = torch.argsort((expert_ids + (~remote_here).long() * experts).float())[:capacity]
    active = torch.cat((expert_ids[rank * home_count : (rank + 1) * home_count], order))
    enabled = torch.cat((torch.ones(home_count, device=counts.device, dtype=torch.bool), remote_here[order]))
    groups = allocation[:, rank].index_select(0, active) * enabled
    weight_send = remote[rank * home_count : (rank + 1) * home_count].sum(0)
    weight_recv = remote[:, rank].reshape(ranks, home_count).sum(1)
    positions = torch.arange(experts, device=counts.device)
    send_enabled = remote[rank * home_count : (rank + 1) * home_count].T.reshape(-1)
    send_order = torch.argsort((positions + (~send_enabled).long() * experts).float())
    return RouteGeometry(
        source_starts,
        target_ends,
        send_rows,
        receive_rows,
        peer_rows,
        active,
        groups,
        weight_send,
        weight_recv,
        send_order % home_count,
        allocation.sum(0, dtype=allocation.dtype).max(),
    )
