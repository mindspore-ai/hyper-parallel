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
"""Deduplicate token vectors by destination rank while retaining expert rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.distributed.expert_parallel.moonep.collective_exchange import ep_all_to_all


@dataclass(frozen=True)
class PacketRows:
    """Map vector rows and scalar lanes directly into the final opaque packet."""

    vectors: torch.Tensor
    scalar_lookup: torch.Tensor
    tails: torch.Tensor


def select_dedup_vector_rows(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Use the NPU embedding kernel for contiguous wide BF16/FP32 rows."""
    if (
        values.device.type == "npu"
        and values.dtype in (torch.bfloat16, torch.float32)
        and values.shape[1] >= 4096
        and values.is_contiguous()
        and rows.numel()
    ):
        return torch.nn.functional.embedding(rows, values)
    return values.index_select(0, rows)


@dataclass(frozen=True)
class MixedReturn:
    """One BF16 carrier segment per peer, with two carrier rows per FP32 partial."""

    send: tuple[int, ...]
    recv: tuple[int, ...]
    expert_singletons: torch.Tensor
    expert_multi_rows: torch.Tensor
    expert_multi_members: torch.Tensor
    expert_multi_score_slots: torch.Tensor
    send_single_counts: tuple[int, ...]
    recv_singletons: torch.Tensor
    recv_partials: torch.Tensor
    source_members: torch.Tensor
    source_weight_slots: torch.Tensor


@dataclass(frozen=True)
class TokenDedup:
    """Saved fanout and peer splits; forward rows may be compact or selection-dense."""

    forward_tokens: torch.Tensor
    forward_send: tuple[int, ...]
    forward_recv: tuple[int, ...]
    receive_lookup: torch.Tensor
    backward_tokens: torch.Tensor
    backward_send: tuple[int, ...]
    backward_recv: tuple[int, ...]
    backward_lookup: torch.Tensor
    backward_choice_order: torch.Tensor
    source_choices: torch.Tensor
    width: int
    score_lanes: int
    group: Any
    target_hidden_rows: torch.Tensor
    target_score_elements: torch.Tensor
    source_split_rows: tuple[int, ...]
    target_split_rows: tuple[int, ...]
    source_packet: PacketRows
    backward_source_vector_rows: torch.Tensor
    backward_source_score_elements: torch.Tensor
    backward_source_split_rows: tuple[int, ...]
    backward_target_split_rows: tuple[int, ...]
    backward_packet: PacketRows
    forward_target_members: torch.Tensor
    forward_source_members: torch.Tensor
    backward_source_members: torch.Tensor
    reduction_scales: torch.Tensor
    top_k: int
    score_slots: torch.Tensor
    mixed_return: MixedReturn | None

    @property
    def saved_rows(self) -> int:
        """Count vector rows omitted from one forward transfer direction."""
        return self.source_choices.numel() - sum(self.forward_send)

    def _check_width(self, value: torch.Tensor) -> None:
        """Reject a route compiled for a different hidden-vector width."""
        if value.ndim != 2 or value.shape[-1] != self.width:
            raise ValueError("dedup vector width differs from the compiled peer layout")

    def _pack(self, vectors: torch.Tensor, scores: torch.Tensor, layout: PacketRows) -> torch.Tensor:
        """Write scalar tails into their final rows without a temporary vector concatenation."""
        if not layout.vectors.numel():
            return vectors.new_empty((0, self.width))
        packet = select_dedup_vector_rows(vectors, layout.vectors)
        lanes = torch.cat((scores.reshape(-1), scores.new_zeros(1))).index_select(0, layout.scalar_lookup)
        tails = lanes.reshape(-1, self.width)
        if packet.device.type == "npu":
            import torch_npu  # pylint: disable=import-outside-toplevel

            torch_npu.npu_scatter_nd_update_(packet, layout.tails.reshape(-1, 1), tails)
        else:
            packet.index_copy_(0, layout.tails.long(), tails)
        return packet

    def pack_backward(self, hidden_gradient: torch.Tensor, score_gradient: torch.Tensor) -> torch.Tensor:
        """Pack BC vectors and independent scores without submitting communication."""
        score_lanes = score_gradient.reshape(-1).contiguous().view(hidden_gradient.dtype)
        return self._pack(hidden_gradient, score_lanes, self.backward_packet)

    def _unpack_scalars(
        self, packet: torch.Tensor, indices: torch.Tensor, transport_dtype: torch.dtype,
    ) -> torch.Tensor:
        flat = packet.flatten()
        if self.width % self.score_lanes == 0:
            return flat.view(transport_dtype).index_select(0, indices)
        return flat.index_select(0, indices).contiguous().view(transport_dtype)

    def unpack_backward(
        self,
        returned: torch.Tensor,
        *,
        tokens: int,
        transport_dtype: torch.dtype,
        score_dtype: torch.dtype,
        score_shape: torch.Size,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume completed BC storage, preserving the original source score coordinates."""
        vector_gradients = select_dedup_vector_rows(returned, self.backward_source_vector_rows)
        score_gradients = self._unpack_scalars(returned, self.backward_source_score_elements, transport_dtype)
        if vector_gradients.device.type == "npu" and vector_gradients.dtype == torch.bfloat16 and tokens:
            import torch_npu  # pylint: disable=import-outside-toplevel

            hidden_gradient = torch_npu.npu_moe_token_unpermute(
                vector_gradients, self.backward_source_members, self.reduction_scales[:tokens],
            )
        else:
            hidden_gradient = self.sum_rows(
                vector_gradients.float() if vector_gradients.dtype == torch.bfloat16 else vector_gradients,
                self.backward_tokens, tokens, self.backward_source_members,
            ).to(vector_gradients.dtype)
        return hidden_gradient, score_gradients.to(score_dtype).reshape(score_shape)

    def backward_weighted_outputs(self, values, received, scores):
        """Apply the unpermute gradient directly to the peer-major receive buffer."""
        if not values.shape[0]:
            return torch.empty_like(values), torch.empty_like(scores)
        # Move only the scalar tables. The native gradient handles the
        # width-H permutation through its existing row indices.
        ordered_scores = scores.index_select(0, self.backward_choice_order).reshape(-1, 1)
        derivative, gradient = torch.ops.npu.npu_moe_token_unpermute_grad(
            values, received, self.backward_choice_order, ordered_scores,
        )
        return derivative, gradient.index_select(0, self.backward_lookup).reshape_as(scores)

    def dispatch_with_scores(self, hidden: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack vectors and lossless BF16/FP32 score lanes by peer."""
        self._check_width(hidden)
        return _DispatchWithScores.apply(hidden, scores, self)

    def return_vectors(self, values: torch.Tensor, tokens: int) -> torch.Tensor:
        """Reduce expert rows locally before returning one vector per source token."""
        self._check_width(values)
        return _ReturnVectors.apply(values, tokens, self, None, None)

    def return_weighted(
        self, values: torch.Tensor, scores: torch.Tensor, tokens: int, source_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Combine expert values while retaining the router score precision.

        Args:
            values: Expert-major [selection, hidden] outputs.
            scores: One router score per expert-major selection.
            tokens: Number of original source tokens, including unrouted tokens.
            source_scores: Original choice weights used for raw singleton outputs.

        Returns:
            Source-token outputs. BF16 NPU values with FP32 scores use CANN
            combine and its backward; other dtypes retain the portable path.
        """
        if values.device.type != "npu" or values.dtype != torch.bfloat16 or scores.dtype != torch.float32:
            return self.return_vectors(values * scores[:, None], tokens)
        self._check_width(values)
        return _ReturnVectors.apply(values, tokens, self, scores, source_scores)

    def sum_rows(
        self, values: torch.Tensor, lookup: torch.Tensor, rows: int, members: torch.Tensor, scales=None,
    ) -> torch.Tensor:
        """Sum row groups without the generic deterministic FP32 scatter kernel.

        Args:
            values: Selection or partial vectors, retaining their numeric dtype.
            lookup: Destination row per input, used by the portable implementation.
            rows: Number of output groups, including empty source token rows.
            members: Row-major INT32 member table; -1 denotes an absent member.

        Returns:
            Group sums with the original dtype. BF16 retains its existing
            scatter/write rounding; FP32 NPU sums use CANN's deterministic
            gather-and-reduce operation, with one writer per output vector.
        """
        return _sum_rows(
            values, lookup, rows, members, self.width, self.reduction_scales if scales is None else scales,
        )


@dataclass(frozen=True)
class GroupedTokenRoute:
    """Native peer/token coordinates; packet-only NF tables stay construction-local.

    Tokens index original source rows; source_choices retains the original
    selection extent. Send/recv tuples are EP-peer counts. Source members are
    INT32 row-group tables with -1 for absent members. The common plan owns
    these coordinates through the last replay or backward reader.
    """

    forward_tokens: torch.Tensor
    forward_send: tuple[int, ...]
    forward_recv: tuple[int, ...]
    backward_tokens: torch.Tensor
    backward_send: tuple[int, ...]
    backward_recv: tuple[int, ...]
    source_choices: torch.Tensor
    forward_source_members: torch.Tensor
    backward_source_members: torch.Tensor
    width: int
    reduction_scales: torch.Tensor
    forward_singleton_slots: torch.Tensor

    @property
    def saved_rows(self) -> int:
        """Count omitted forward vectors using the original selection extent."""
        return self.source_choices.numel() - sum(self.forward_send)

    def combine_forward(self, values: torch.Tensor, scores: torch.Tensor, tokens: int) -> torch.Tensor:
        """Weight raw singleton rows during the same source reduction as FP32 partials."""
        scales = self.reduction_scales
        if scores.dtype == torch.float32 and self.width % 32 == 0 and scores.numel():
            slots = self.forward_singleton_slots
            weights = scores.flatten().gather(0, slots.clamp_min(0).flatten().long()).view_as(slots)
            scales = torch.where(slots >= 0, weights, scales)
        return _sum_rows(values, self.forward_tokens, tokens, self.forward_source_members, self.width, scales)

    def sum_rows(self, values: torch.Tensor, lookup: torch.Tensor, rows: int, members: torch.Tensor) -> torch.Tensor:
        """Reduce native partials with the same implementation used by NF."""
        return _sum_rows(values, lookup, rows, members, self.width, self.reduction_scales)


def _sum_rows(
    values: torch.Tensor,
    lookup: torch.Tensor,
    rows: int,
    members: torch.Tensor,
    width: int,
    reduction_scales: torch.Tensor,
) -> torch.Tensor:
    """Preserve the shared NF/native reduction dtype and member-table rounding."""
    if values.device.type == "npu" and values.dtype == torch.float32 and rows and values.shape[0]:
        # TorchNPU is optional for CPU/CUDA users. Drop mode admits ragged
        # members; the singleton capacity axis is a view, not H-vector padding.
        import torch_npu  # pylint: disable=import-outside-toplevel

        table = members.reshape(rows, -1)
        fan_in = min(table.shape[1], values.shape[0])
        return torch_npu.npu_moe_finalize_routing(
            values.unsqueeze(1),
            None,
            None,
            None,
            reduction_scales[:rows, :fan_in],
            table[:, :fan_in].reshape(-1),
            None,
            3,
        )
    result = values.new_zeros((rows, width))
    return result.index_add_(0, lookup, values)


class _DispatchWithScores(torch.autograd.Function):
    """Use the saved forward map while choosing an independent reverse layout."""

    @staticmethod
    def forward(
        ctx: Any, hidden: torch.Tensor, scores: torch.Tensor, plan: TokenDedup
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Send the selected forward vector layout and every expert's router score."""
        ctx.plan, ctx.hidden_shape, ctx.score_shape, ctx.score_dtype = plan, hidden.shape, scores.shape, scores.dtype
        if (
            scores.dtype not in (torch.bfloat16, torch.float32)
            or max(1, scores.element_size() // hidden.element_size()) != plan.score_lanes
        ):
            raise ValueError("dedup score dtype differs from the compiled peer layout")
        ctx.transport_score_dtype = hidden.dtype if scores.element_size() < hidden.element_size() else scores.dtype
        flat_scores = scores.flatten().contiguous()
        score_lanes = (
            flat_scores.to(hidden.dtype)
            if scores.element_size() < hidden.element_size()
            else flat_scores.view(hidden.dtype)
        )
        payload = plan._pack(hidden, score_lanes, plan.source_packet)
        received = ep_all_to_all(payload, list(plan.source_split_rows), list(plan.target_split_rows), plan.group)
        return (
            select_dedup_vector_rows(received, plan.target_hidden_rows),
            plan._unpack_scalars(received, plan.target_score_elements, ctx.transport_score_dtype),
        )

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_hidden: torch.Tensor, grad_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Return dX using the configured reverse peer layout and preserve every dScore."""
        plan = ctx.plan
        payload = plan.pack_backward(grad_hidden, grad_scores)
        returned = ep_all_to_all(
            payload, list(plan.backward_target_split_rows), list(plan.backward_source_split_rows), plan.group
        )
        hidden_gradient, score_gradient = plan.unpack_backward(
            returned,
            tokens=ctx.hidden_shape[0],
            transport_dtype=ctx.transport_score_dtype,
            score_dtype=ctx.score_dtype,
            score_shape=ctx.score_shape,
        )
        return hidden_gradient, score_gradient, None


class _ReturnVectors(torch.autograd.Function):
    """Reduce at the expert owner and reuse independent reverse-route metadata."""

    @staticmethod
    def forward(
        ctx: Any, values: torch.Tensor, tokens: int, plan: TokenDedup, scores: torch.Tensor | None,
        source_scores: torch.Tensor | None,
    ) -> torch.Tensor:
        """Optionally combine FP32 scores without materializing a weighted hidden table."""
        ctx.plan, ctx.values_shape, ctx.weighted = plan, values.shape, scores is not None
        rows = sum(plan.forward_recv)
        layout = plan.mixed_return if scores is not None and source_scores is not None else None
        if scores is None:
            compact = plan.sum_rows(values, plan.receive_lookup, rows, plan.forward_target_members)
        else:
            import torch_npu  # pylint: disable=import-outside-toplevel

            if layout is None:
                members = plan.forward_target_members.reshape(rows, plan.top_k)
                score_slots, partial_values, partial_scores = plan.score_slots, values, scores.reshape(-1)
            else:
                members, score_slots = layout.expert_multi_members, layout.expert_multi_score_slots
                partial_values = select_dedup_vector_rows(values, layout.expert_multi_rows)
                partial_scores = scores.reshape(-1).gather(0, layout.expert_multi_rows.long())
            if members.shape[0]:
                scales = torch_npu.npu_scatter_nd_update_(
                    scores.new_zeros(members.numel()), score_slots[:, None], partial_scores
                ).view_as(members)
                compact = torch_npu.npu_moe_finalize_routing(
                    partial_values.float().unsqueeze(1), None, None, None, scales, members.reshape(-1), None, 3
                )
            else:
                compact = values.new_empty((0, plan.width), dtype=torch.float32)
            del partial_values, partial_scores
            ctx.save_for_backward(values, scores)
        source_scales = None
        source_members = plan.forward_source_members
        if layout is not None:
            singletons = select_dedup_vector_rows(values, layout.expert_singletons)
            partials = compact.contiguous().view(values.dtype).reshape(-1, plan.width)
            partial_counts = tuple(total - single for total, single in zip(layout.send, layout.send_single_counts))
            pieces = zip(singletons.split(layout.send_single_counts), partials.split(partial_counts))
            # The native concat writes the final peer order from contiguous
            # views, replacing a wide intermediate followed by a second gather.
            packet = torch.cat(tuple(section for pair in pieces for section in pair))
            del compact, singletons, partials, pieces
            wire = ep_all_to_all(packet, list(layout.send), list(layout.recv), plan.group)
            del packet
            returned = torch.cat((
                select_dedup_vector_rows(wire, layout.recv_singletons).float(),
                select_dedup_vector_rows(wire, layout.recv_partials).contiguous().view(torch.float32).reshape(
                    -1, plan.width,
                ),
            ))
            del wire
            source_members = layout.source_members
            if source_scores.numel():
                slots = layout.source_weight_slots
                weights = source_scores.flatten().gather(0, slots.clamp_min(0).long())
                source_scales = torch.where(slots >= 0, weights, 1).view(tokens, plan.top_k)
        else:
            returned = ep_all_to_all(compact, list(plan.forward_recv), list(plan.forward_send), plan.group)
        result = plan.sum_rows(returned, plan.forward_tokens, tokens, source_members, source_scales)
        return result.to(values.dtype) if scores is not None else result

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Send one gradient per choice and compute dV and independent dScore."""
        plan = ctx.plan
        payload = select_dedup_vector_rows(grad_output, plan.backward_tokens)
        received = ep_all_to_all(payload, list(plan.backward_send), list(plan.backward_recv), plan.group)
        if not ctx.weighted:
            return select_dedup_vector_rows(received, plan.backward_lookup).reshape(ctx.values_shape), None, None, None, None
        values, scores = ctx.saved_tensors
        dv, ds = plan.backward_weighted_outputs(values, received, scores)
        return dv, None, None, ds, None


@dataclass(frozen=True)
class GroupPlan:
    """Original choice identities and expert row maps shared by all packet phases."""

    token_transport: GroupedTokenRoute
    source_forward: torch.Tensor
    source_backward: torch.Tensor
    target_forward: torch.Tensor
    target_backward: torch.Tensor
    row_slots: torch.Tensor
    score_bf16: bool
    receive_geometry: Any
