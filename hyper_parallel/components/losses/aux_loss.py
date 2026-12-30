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
"""MoE load balancing and shared auxiliary-loss gradient scaling."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from math import prod
from typing import Any

import torch
import torch.distributed as dist
from torch.nn import functional as F

from hyper_parallel.core.activation_memory.recompute_state import get_recompute_state
from hyper_parallel.core.dtensor.dtensor import DTensor, SkipDTensorDispatch
from hyper_parallel.core.utils.communication import _is_tracing_or_compiling, differentiable_all_reduce


class _SequencePartitionSum(torch.autograd.Function):
    """Trace both SUMs explicitly on Torch versions without functional all-reduce autograd."""

    @staticmethod
    def forward(ctx: Any, values: torch.Tensor, group: Any) -> torch.Tensor:
        """Sum contributions to the replicated router loss."""
        ctx.group = group
        return differentiable_all_reduce(values, "sum", group)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the contributions from all consumers of the replicated loss."""
        return differentiable_all_reduce(grad, "sum", ctx.group), None


def _reduce_partition_stats(
        counts: torch.Tensor, probability_sum: torch.Tensor, groups: tuple[Any, ...], return_local_partial: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce router statistics without introducing in-place collectives into the graph."""
    for group in groups:
        if _is_tracing_or_compiling():
            counts = differentiable_all_reduce(counts, "sum", group)
            if not return_local_partial:
                probability_sum = _SequencePartitionSum.apply(probability_sum, group)
        else:
            dist.all_reduce(counts, group=group)
            if not return_local_partial:
                probability_sum = differentiable_all_reduce(probability_sum, "sum", group)
    return counts, probability_sum


def _normalize_scores_and_mask(
        scores: torch.Tensor,
        token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate scores/mask and return FP32 normalized probabilities and float mask."""
    if scores.ndim != 2:
        raise ValueError("scores must have shape [T, E]")
    num_tokens, num_experts = scores.shape
    if token_mask is not None and (token_mask.shape != (num_tokens,) or token_mask.dtype != torch.bool):
        raise ValueError("token_mask must be a boolean tensor with shape [T]")
    scores_fp32 = scores.float()
    probabilities = scores_fp32 / scores_fp32.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    valid = (
        torch.ones(num_tokens, device=scores.device, dtype=torch.float32)
        if token_mask is None
        else token_mask.to(dtype=torch.float32)
    )
    return probabilities, valid, num_experts


def _prepare_aux_inputs(
        scores: torch.Tensor,
        selected_experts: torch.Tensor,
        token_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Validate and normalize common inputs for per-layer MoE load-balancing losses."""
    if scores.ndim != 2 or selected_experts.ndim != 2 or scores.shape[0] != selected_experts.shape[0]:
        raise ValueError("scores and selected_experts must have shapes [T, E] and [T, K]")
    probabilities, valid, num_experts = _normalize_scores_and_mask(scores, token_mask)
    top_k = selected_experts.shape[1]
    if not 0 < top_k <= num_experts:
        raise ValueError("top_k must be positive and no greater than num_experts")
    return probabilities, selected_experts.to(torch.long), valid, num_experts, top_k


def local_router_stats(
        scores: torch.Tensor, selected_experts: torch.Tensor, token_mask: torch.Tensor | None,
        sequence_ids: torch.Tensor | None = None, num_sequences: int | None = None, *,
        count_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return assignment counts and differentiable FP32 probability sums.

    Args:
        scores: Unnormalized scores [T, E].
        selected_experts: Expert IDs [T, K] used for the auxiliary objective.
        token_mask: Valid tokens [T], or None for all tokens.
        sequence_ids: Optional physical batch row per token.
        num_sequences: Row capacity for [B, E] outputs instead of [E].
        count_dtype: Accumulate global counts as int64 and other counts as FP32.
    """
    probabilities, selected_experts, valid, num_experts, top_k = _prepare_aux_inputs(
        scores, selected_experts, token_mask,
    )
    if num_sequences is not None:
        if (sequence_ids is None or num_sequences <= 0 or sequence_ids.shape != (scores.shape[0],)
                or sequence_ids.dtype != torch.long):
            raise ValueError("sequence_ids must be int64 [T] and num_sequences must be positive")
        selected_experts = sequence_ids.unsqueeze(-1) * num_experts + selected_experts
    # Keep global assignments integral throughout accumulation, including mixed loss buckets.
    counts = probabilities.new_zeros((num_sequences or 1) * num_experts, dtype=count_dtype)
    assignments = valid.to(count_dtype).unsqueeze(-1).expand(-1, top_k)
    counts.scatter_add_(0, selected_experts.reshape(-1), assignments.reshape(-1))
    masked = probabilities * valid.unsqueeze(-1)
    if num_sequences is None:
        return counts, masked.sum(dim=0)
    probability_sum = probabilities.new_zeros((num_sequences, num_experts)).index_add(0, sequence_ids, masked)
    return counts.view(num_sequences, num_experts), probability_sum


def _switch_scale(counts: torch.Tensor, token_count: torch.Tensor, top_k: int) -> torch.Tensor:
    """Return E / (K * max(T, 1)^2) before applying the configured loss weight."""
    tokens = token_count.float().clamp_min(1.0)
    return counts.shape[-1] / (top_k * tokens.square())


def _router_token_count(counts: torch.Tensor, top_k: int, rows: int | torch.Tensor = 1) -> torch.Tensor:
    """Count tokens before averaging global assignments or applying a per-sequence denominator."""
    if counts.ndim == 2:
        return torch.div(counts.sum(), top_k * rows, rounding_mode="floor")
    return counts.sum().float() / top_k


def _switch_value(probability_sum: torch.Tensor, counts: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Evaluate the same linear term for immediate loss and deferred metrics."""
    return (probability_sum * counts).sum() * scale


def _switch_loss(
        probability_sum: torch.Tensor,
        counts: torch.Tensor,
        token_count: torch.Tensor,
        top_k: int,
) -> torch.Tensor:
    """Megatron Switch loss, with an explicit FP32 denominator for long sequences."""
    return _switch_value(probability_sum, counts, _switch_scale(counts, token_count, top_k))


@dataclass
class DeferredRouterLoss:
    """Small per-expert sufficient statistics, independent of the number of tokens."""

    counts: torch.Tensor
    probabilities: torch.Tensor | None
    metric: torch.Tensor
    top_k: int
    global_average: Callable | None = None
    switch_scale: torch.Tensor | None = None

    @torch.no_grad()
    def finish(self, counts: torch.Tensor) -> None:
        """Finalize both the log-only scalar and the local probability derivative.

        Args:
            counts: This objective's slice of the reduced counts.
        """
        rows = counts.shape[0] if counts.ndim == 2 else 1
        tokens = _router_token_count(counts, self.top_k, rows)
        if self.global_average is not None:
            counts = self.global_average(counts)
        scale = _switch_scale(counts, tokens, self.top_k)
        self.metric.copy_(_switch_value(self.probabilities, counts, scale) / rows)
        self.counts = counts
        self.switch_scale = scale
        self.probabilities = None
        self.global_average = None

    def gradient(self, scale: torch.Tensor) -> torch.Tensor:
        """Match the immediate Switch loss derivative, including its order of operations.

        Args:
            scale: Task backward multiplier times the auxiliary loss coefficient.
        """
        if self.switch_scale is None:
            raise RuntimeError("Router count reductions must complete before backward")
        if self.counts.ndim == 2:
            scale = scale / self.counts.shape[0]
        return (scale * self.switch_scale) * self.counts


def router_aux_loss(
        scores: torch.Tensor, selected_experts: torch.Tensor, token_mask: torch.Tensor | None, groups: tuple,
        *, rows: tuple[torch.Tensor, int] | None = None, global_average: Callable | None = None,
        pending: list | None = None, return_local_partial: bool = True,
) -> tuple[torch.Tensor | DeferredRouterLoss, torch.Tensor]:
    """Compute local statistics once and return the gradient term and detached logging metric.

    Args:
        scores: Local scores over all experts.
        selected_experts: Top-K expert IDs for this objective.
        token_mask: Optional mask for valid tokens.
        groups: Ordered partition groups.
        rows: Optional sequence IDs and physical batch size.
        global_average: Optional callback for averaging counts across microbatches.
        pending: Trainer queue for local terms whose counts can be reduced later.
        return_local_partial: Keep probabilities local instead of returning the complete loss.
    """
    counts, probabilities = local_router_stats(
        scores, selected_experts, token_mask, *(rows or ()),
        count_dtype=torch.int64 if global_average is not None else torch.float32,
    )
    top_k = selected_experts.shape[1]
    if pending is not None and groups and return_local_partial:
        entry = DeferredRouterLoss(counts, probabilities, probabilities.new_zeros(()), top_k, global_average)
        pending.append((groups, entry))
        return entry, entry.metric

    counts, probabilities = _reduce_partition_stats(counts, probabilities, groups, return_local_partial)
    batch_size = 1
    if rows is not None:
        sequence_ids, batch_size = rows
        if not groups:
            # Packed inputs may pad row capacity. Count represented rows before masking.
            present = probabilities.new_zeros(batch_size).scatter_(0, sequence_ids, 1.0)
            batch_size = present.sum().clamp_min(1.0)
    tokens = _router_token_count(counts, top_k, batch_size)
    if global_average is not None:
        counts = global_average(counts, accumulate=torch.is_grad_enabled())
    loss = _switch_loss(probabilities, counts, tokens, top_k)
    if rows is not None:
        loss = loss / batch_size
    return loss, loss.detach()


@torch.no_grad()
def reduce_router_counts(pending: list) -> None:
    """Reduce one flat count vector per compatible bucket and communication axis.

    Args:
        pending: Pairs of ordered groups and deferred losses from the current microbatch.
    """
    batch = {}
    for groups, entry in pending:
        batch.setdefault((tuple(groups), entry.counts.device), []).append(entry)
    for (groups, _), entries in batch.items():
        # A global tracker requires int64. Promote the other integral counts
        # in a mixed bucket so that large global counts stay exact.
        dtype = torch.int64 if any(e.global_average is not None for e in entries) else torch.float32
        packed = torch.cat([e.counts.reshape(-1).to(dtype) for e in entries])
        for group in groups:
            dist.all_reduce(packed, group=group)
        for entry, part in zip(entries, packed.split([e.counts.numel() for e in entries])):
            entry.finish(part.view_as(entry.counts).to(entry.counts.dtype))


def load_balancing_loss(
        scores: torch.Tensor,
        selected_experts: torch.Tensor,
        token_mask: torch.Tensor | None = None,
        partition_groups: tuple[Any, ...] = (),
        *,
        return_local_partial: bool = False,
) -> torch.Tensor:
    """Compute per-layer micro-batch Switch load-balancing loss ``E * sum_i(f_i * P_i)``.

    Args:
        scores: Nonnegative, unbiased scores for all experts, shaped ``[T, E]``.
        selected_experts: Expert IDs used for balancing assignment fractions, shaped ``[T, K]``.
        token_mask: Optional boolean ``[T]`` mask; true tokens contribute.
        partition_groups: Independent axes partitioning this micro-batch's tokens
            (for example CP and sequence-partitioned TP). Never include DP groups.
        return_local_partial: When true, all-reduce only non-differentiable expert
            counts and return this rank's linear contribution without a
            differentiable probability all-reduce. Pair with
            ``aux_loss_auto_scale(..., scale_reduce_groups=partition_groups)`` to
            avoid per-layer backward collectives.

    Returns:
        Scalar unweighted load-balancing loss (or local linear share when
        ``return_local_partial=True``). Empty or fully masked inputs return a
        differentiable zero.
    """
    loss, _ = router_aux_loss(
        scores, selected_experts, token_mask, partition_groups, return_local_partial=return_local_partial,
    )
    return loss


def router_batch_rows(
        hidden: torch.Tensor, sequence_ids: torch.Tensor | None, num_sequences: int | None,
) -> tuple[torch.Tensor, int]:
    """Return Megatron batch row IDs, independent of packed document boundaries.

    Validate optional document metadata for callers that also use it outside
    the loss. A flattened [T, H] input represents one physical batch row.

    Args:
        hidden: Local hidden states with trailing sequence and feature dimensions.
        sequence_ids: Optional packed document IDs matching the token dimensions.
        num_sequences: Document count or capacity when IDs are supplied.

    Returns:
        Flattened batch row IDs and the number of physical rows.
    """
    if sequence_ids is not None and (
            sequence_ids.shape != hidden.shape[:-1] or sequence_ids.dtype != torch.int64
            or sequence_ids.device != hidden.device or num_sequences is None or num_sequences <= 0):
        raise ValueError("sequence_ids must be local int64 token metadata with positive num_sequences")
    batch_size = prod(hidden.shape[:-2])
    rows = torch.arange(batch_size, device=hidden.device).repeat_interleave(hidden.shape[-2])
    return rows, max(1, batch_size)


def sequence_load_balancing_loss(
        scores: torch.Tensor,
        selected_experts: torch.Tensor,
        sequence_ids: torch.Tensor,
        num_sequences: int,
        token_mask: torch.Tensor | None = None,
        sequence_partition_groups: tuple[Any, ...] = (),
        *,
        return_local_partial: bool = False,
) -> torch.Tensor:
    """Compute Megatron seq_aux_loss with one shared, floored sequence length.

    Args:
        scores: Nonnegative, unbiased scores for all experts, shaped ``[T, E]``.
        selected_experts: Expert IDs used for balancing assignment fractions, shaped ``[T, K]``.
        sequence_ids: Batch row index of each token, shaped ``[T]``.
        num_sequences: Batch size shared by the token-partition ranks. Unsharded
            packed inputs may supply a larger static row capacity.
        token_mask: Optional boolean ``[T]`` mask; true tokens contribute.
        sequence_partition_groups: Independent axes partitioning the same
            sequences' tokens. Never include a data-parallel/expert-dispatch
            group.
        return_local_partial: When true, all-reduce only non-differentiable
            counts and return this rank's linear contribution without a
            differentiable probability all-reduce. Pair with
            ``aux_loss_auto_scale(..., scale_reduce_groups=sequence_partition_groups)``.

    Returns:
        Unweighted sum of sequence terms divided by the batch size, or its
        local linear share. Fully masked rows still belong to the batch.
        An entirely masked batch returns a differentiable zero.
    """
    loss, _ = router_aux_loss(
        scores, selected_experts, token_mask, sequence_partition_groups,
        rows=(sequence_ids, num_sequences), return_local_partial=return_local_partial,
    )
    return loss


def global_load_balancing_loss(
        scores: torch.Tensor,
        avg_tokens_per_expert: torch.Tensor,
        total_num_tokens: torch.Tensor | int | float,
        token_mask: torch.Tensor | None = None,
        partition_groups: tuple[Any, ...] = (),
        *,
        top_k: int,
        return_local_partial: bool = False,
) -> torch.Tensor:
    """Compute Megatron global_aux_loss using the current microbatch length.

    Average accumulated assignment counts over the microbatches seen so far.
    Both factors of the Switch denominator use the current valid token count.

    Args:
        scores: Nonnegative, unbiased scores for all experts, shaped ``[T, E]``.
        avg_tokens_per_expert: Detached mean global counts over accumulation
            steps, shaped ``[E]``.
        total_num_tokens: Global number of valid tokens in the current micro-batch
            across ``partition_groups``.
        token_mask: Optional boolean ``[T]`` mask; true tokens contribute.
        top_k: Number of expert assignments per valid token.
        partition_groups: Global batch axes (e.g. DP, CP, TP-SP). Used only when
            ``return_local_partial=False``.
        return_local_partial: When true, return this rank's linear contribution
            without all-reducing probabilities. Pair with
            ``aux_loss_auto_scale(..., scale_reduce_groups=global_groups)``.

    Returns:
        Scalar unweighted global load-balancing loss (or local linear share when
        ``return_local_partial=True``).
    """
    probabilities, valid, num_experts = _normalize_scores_and_mask(scores, token_mask)
    probability_sum = (probabilities * valid.unsqueeze(-1)).sum(dim=0)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= num_experts:
        raise ValueError("top_k must be an integer in [1, num_experts]")
    if avg_tokens_per_expert.shape != (num_experts,):
        raise ValueError("avg_tokens_per_expert must have shape [E] matching scores")
    if not return_local_partial:
        for group in partition_groups:
            probability_sum = differentiable_all_reduce(probability_sum, "sum", group)
    counts = avg_tokens_per_expert.detach().to(device=scores.device, dtype=torch.float32)
    token_count = (
        total_num_tokens.detach().to(device=scores.device, dtype=torch.float32)
        if isinstance(total_num_tokens, torch.Tensor)
        else probability_sum.new_full((), float(total_num_tokens))
    )
    return _switch_loss(probability_sum, counts, token_count, top_k)


def token_choice_load_balancing_loss(
    router_logits: tuple[torch.Tensor, ...], num_experts: int, top_k: int, attention_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute the token-choice objective used by Qwen3-MoE chunked loss in PR #1652.

    Pool statistics across router layers and valid tokens. Probabilities retain
    the source logit dtype, and counts and probability sums accumulate in FP32.

    Args:
        router_logits: Per-layer router logits of shape [tokens, num_experts].
        num_experts: Number of routed experts per layer.
        top_k: Number of experts selected per token.
        attention_mask: Optional [batch, sequence] mask with 1 for valid tokens.

    Returns:
        Scalar auxiliary loss before applying the model's coefficient.
    """
    if not isinstance(router_logits, tuple) or not router_logits:
        raise ValueError("router_logits must contain at least one layer")
    if not 0 < top_k <= num_experts:
        raise ValueError("top_k must be positive and no larger than num_experts")
    device = router_logits[0].device
    assignments = torch.zeros(num_experts, dtype=torch.float32, device=device)
    probability_sum = torch.zeros_like(assignments)
    rows = 0.0
    valid = None
    if attention_mask is not None:
        if attention_mask.ndim != 2:
            raise ValueError("padding mask must have shape [batch, sequence]")
        valid = attention_mask.reshape(-1).to(device=device, dtype=torch.float32)
    for logits in router_logits:
        if logits.ndim != 2 or logits.shape[1] != num_experts:
            raise ValueError("router logits must have shape [tokens, num_experts]")
        if valid is not None and valid.numel() != logits.shape[0]:
            raise ValueError("padding mask must cover every token in each router layer")
        probabilities = F.softmax(logits.to(device), dim=-1)
        selected = probabilities.topk(top_k, dim=-1).indices
        if valid is None:
            counts = torch.bincount(selected.reshape(-1), minlength=num_experts).float()
            probability_sum = probability_sum + probabilities.float().sum(dim=0)
            rows = rows + logits.shape[0]
        else:
            counts = torch.zeros_like(assignments).scatter_add_(0, selected.reshape(-1), valid.repeat_interleave(top_k))
            probability_sum = probability_sum + (probabilities.float() * valid[:, None]).sum(dim=0)
            rows = rows + valid.sum()
        assignments = assignments + counts
    rows = torch.as_tensor(rows, dtype=torch.float32, device=device).clamp_min(1.0)
    return ((assignments / rows) * (probability_sum / rows)[None, :]).sum() * num_experts


@dataclass
class _AuxLossScaleState:
    """Per-forward scale, shared with its backward and recomputation."""

    scale: torch.Tensor | float = 1.0
    active: bool = False
    handles: list[Any] = field(default_factory=list)
    reduced_scales: dict[tuple[int, ...], torch.Tensor] = field(default_factory=dict)


_AUX_LOSS_STATE: ContextVar[_AuxLossScaleState | None] = ContextVar("aux_loss_state", default=None)
_RECOMPUTE_SCALE_STATE_KEY = object()


@contextmanager
def aux_loss_scale_context(scale: torch.Tensor | float = 1.0) -> Iterator[None]:
    """Isolate auxiliary gradient scaling for one forward/backward microstep.

    Call :func:`bind_aux_loss_scale` on the local scalar task loss before
    weighting it. Keep this context active through backward so checkpoint
    recomputation observes the same scale. Share one context across all layers
    of a microstep to reduce the multiplier once per group tuple. Without it,
    each distributed auxiliary loss reduces its multiplier independently.

    Args:
        scale: Initial gradient multiplier for stages that do not compute the task loss.
    """
    state = _AuxLossScaleState(scale=scale)
    token = _AUX_LOSS_STATE.set(state)
    try:
        yield
    finally:
        for handle in state.handles:
            handle.remove()
        _AUX_LOSS_STATE.reset(token)


def bind_aux_loss_scale(loss: torch.Tensor) -> None:
    """Make injected losses follow the scalar task loss's backward multiplier.

    This is a no-op outside :func:`aux_loss_scale_context` or when no auxiliary
    loss was attached. The hook runs before upstream model backward, including
    checkpoint recomputation, and never changes the task-loss gradient.

    Args:
        loss: Unweighted scalar foundation loss connected to the model output.
    """
    state = _AUX_LOSS_STATE.get()
    if state is None or not state.active or not loss.requires_grad:
        return
    if loss.numel() != 1:
        raise ValueError("Auxiliary gradient scaling requires a scalar task loss")

    def save_scale(gradient: torch.Tensor) -> None:
        """Capture the actual multiplier after token and parallel weighting.

        Args:
            gradient: Upstream scalar loss multiplier, possibly a DTensor.
        """
        with SkipDTensorDispatch():
            local_gradient = gradient.to_local() if isinstance(gradient, DTensor) else gradient
            state.scale = local_gradient.detach()
            state.reduced_scales.clear()

    state.handles.append(loss.register_hook(save_scale))


def _resolve_backward_scale(
        scale: torch.Tensor | float,
        aux_loss: torch.Tensor,
        scale_state: _AuxLossScaleState | None,
        scale_reduce_groups: tuple[Any, ...],
) -> torch.Tensor:
    """Resolve and optionally sum the scalar backward multiplier across groups."""
    if isinstance(scale, torch.Tensor):
        scale_tensor = scale.to(device=aux_loss.device, dtype=aux_loss.dtype)
    else:
        scale_tensor = torch.tensor(scale, device=aux_loss.device, dtype=aux_loss.dtype)
    if not scale_reduce_groups:
        return scale_tensor
    cache_key = tuple(id(group) for group in scale_reduce_groups)
    if scale_state is not None and cache_key in scale_state.reduced_scales:
        return scale_state.reduced_scales[cache_key].to(device=aux_loss.device, dtype=aux_loss.dtype)
    reduced = scale_tensor.detach().clone()
    for group in scale_reduce_groups:
        if _is_tracing_or_compiling():
            reduced = differentiable_all_reduce(reduced, "sum", group)
        else:
            dist.all_reduce(reduced, group=group)
    if scale_state is not None:
        scale_state.reduced_scales[cache_key] = reduced
    return reduced


class _AuxLossAutoScaler(torch.autograd.Function):
    """Inject auxiliary-loss gradients without changing the forward loss value."""

    main_loss_backward_scale = torch.tensor(1.0)

    @staticmethod
    def forward(
            ctx: Any,
            output: torch.Tensor,
            aux_loss: torch.Tensor,
            scale_reduce_groups: tuple[Any, ...],
            deferred: DeferredRouterLoss | None,
            coeff: float,
    ) -> torch.Tensor:
        """Save the auxiliary loss and return the output unchanged.

        Args:
            ctx: Autograd context for the auxiliary loss and scale state.
            output: Forward tensor carrying the injected gradient.
            aux_loss: Scalar objective or differentiable local probability sums.
            scale_reduce_groups: Optional groups over which to sum the scalar
                backward multiplier when ``aux_loss`` is a local linear partial.
            deferred: Statistics finalized before backward for distributed router counts.
            coeff: Loss weight applied only to the injected gradient.
        """
        ctx.deferred = deferred
        ctx.coeff = coeff
        if deferred is None:
            ctx.save_for_backward(aux_loss)
        # Reentrant replay may run on a worker without the forward ContextVar.
        # Keep the reference so bind_aux_loss_scale can update it before backward.
        checkpoint = get_recompute_state()
        if checkpoint is None:
            state = _AUX_LOSS_STATE.get()
        else:
            state = checkpoint.get_resource(_RECOMPUTE_SCALE_STATE_KEY, _AUX_LOSS_STATE.get)
        if state is not None:
            state.active = True
        ctx.scale_state = state
        ctx.scale_reduce_groups = scale_reduce_groups
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        """Pass through the output gradient and inject the auxiliary-loss gradient.

        Args:
            ctx: Context saved by forward.
            grad_output: Unchanged gradient returned to the forward tensor.
        """
        deferred = ctx.deferred
        aux_loss = deferred.metric if deferred is not None else ctx.saved_tensors[0]
        raw_scale = (
            ctx.scale_state.scale if ctx.scale_state is not None
            else _AuxLossAutoScaler.main_loss_backward_scale
        )
        scale = _resolve_backward_scale(
            raw_scale, aux_loss, ctx.scale_state, ctx.scale_reduce_groups,
        )
        if ctx.coeff != 1.0:
            scale = scale * ctx.coeff
        aux_grad = deferred.gradient(scale) if deferred is not None else torch.ones_like(aux_loss) * scale
        return grad_output, aux_grad, None, None, None

    @staticmethod
    def set_loss_scale(scale: torch.Tensor) -> None:
        """Set the auxiliary-loss gradient scale.

        Args:
            scale: Gradient multiplier applied to the auxiliary loss.
        """
        _AuxLossAutoScaler.main_loss_backward_scale = scale


def aux_loss_auto_scale(
        output: torch.Tensor,
        aux_loss: torch.Tensor | DeferredRouterLoss,
        *,
        coeff: float = 1.0,
        scale_reduce_groups: tuple[Any, ...] = (),
) -> torch.Tensor:
    """Attach an auxiliary-loss gradient to an unchanged forward tensor.

    Args:
        output: Main forward output.
        aux_loss: Scalar auxiliary loss or pending Switch statistics.
        coeff: Configured gradient coefficient. Logged metrics stay unweighted.
        scale_reduce_groups: Optional groups over which to sum the scalar
            backward multiplier (cached once per microstep) when ``aux_loss``
            is a local linear partial across those groups.

    Returns:
        ``output`` unchanged in value, with an autograd edge to ``aux_loss``.
    """
    deferred = aux_loss if isinstance(aux_loss, DeferredRouterLoss) else None
    # Autograd only sees direct tensor arguments. The metric is detached from this edge.
    source = deferred.probabilities if deferred is not None else aux_loss
    return _AuxLossAutoScaler.apply(output, source, scale_reduce_groups, deferred, coeff)


def set_aux_loss_scale(scale: torch.Tensor) -> None:
    """Set the gradient multiplier used by :func:`aux_loss_auto_scale`.

    Args:
        scale: Tensor used to scale the injected auxiliary-loss gradient.
    """
    _AuxLossAutoScaler.set_loss_scale(scale)
