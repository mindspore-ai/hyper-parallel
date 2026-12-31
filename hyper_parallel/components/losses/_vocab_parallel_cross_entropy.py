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
"""AutoModels-private vocab-parallel cross entropy (local-first).

Merges the former ``components/loss/loss_parallel_ops.py`` kernel with the
``loss_parallel_ops_common.py`` validation helpers into a single private
production implementation. The leading underscore marks this module as
internal: the generic DTensor loss API stays in ``core.tensor_parallel``
(frozen), while AutoModels production loss uses this module.

The public-in-package entry is :func:`vocab_parallel_cross_entropy_local`:
it takes the *local* logits shard plus the global vocabulary size, the mesh
and the mesh axis that shards the class dimension — no temporary DTensor is
created per call. The 2D mesh-axis recognition and the "class dimension
sharded by exactly one mesh axis" validation from the former AutoModels
DTensor wrapper are absorbed by :func:`_resolve_class_mesh_dim`.
"""

from __future__ import annotations

__all__ = [
    "vocab_parallel_cross_entropy_local",
    "entropy_from_logits",
    "distributed_log_softmax",
    "distributed_nll_loss_forward",
    "DistributedCrossEntropyFunction",
]

from typing import Any, NamedTuple, Optional, Tuple, TYPE_CHECKING

import torch
import torch.distributed._functional_collectives as funcol
import torch.distributed.nn.functional as dist_func
from torch import Tensor

from hyper_parallel.core.utils.communication import _is_tracing_or_compiling

if TYPE_CHECKING:
    from hyper_parallel.core.dtensor.device_mesh import DeviceMesh

_REDUCE_OP_MAP = {
    "sum": torch.distributed.ReduceOp.SUM,
    "prod": torch.distributed.ReduceOp.PRODUCT,
    "max": torch.distributed.ReduceOp.MAX,
    "min": torch.distributed.ReduceOp.MIN,
    "all": torch.distributed.ReduceOp.MIN,
    "avg": torch.distributed.ReduceOp.SUM,
}


def _differentiable_all_reduce(data: Tensor, op: str, group: Any) -> Tensor:
    """Use traceable collectives inside custom forwards and preserve standalone autograd."""
    if not data.is_contiguous() or data.storage_offset() != 0:
        data = data.contiguous()
    # The custom CE backward owns the derivative. Tracing the in-place c10d
    # reduction here would leave no functional dependency on its result.
    if not torch.is_grad_enabled() and group is not None and op in ("sum", "max"):
        return funcol.all_reduce(data, op, group)
    reduce_op = _REDUCE_OP_MAP.get(op, torch.distributed.ReduceOp.SUM)
    return dist_func.all_reduce(data, op=reduce_op, group=group)


def _validate_target_type_base(is_floating: bool) -> None:
    """Validate target type (base check).

    Args:
        is_floating: Whether target tensor has floating dtype.

    Raises:
        ValueError: If target is floating point (probabilistic).
    """
    if is_floating:
        raise ValueError(
            "Probabilistic target (float) is not supported in loss_parallel. "
            "Target must be class indices (int64)."
        )


def _resolve_class_mesh_dim(mesh: "DeviceMesh", mesh_dim: Optional[int]) -> int:
    """Identify the single mesh axis that shards the class dimension.

    Absorbs the 2D mesh-axis recognition of the former DTensor-based
    implementation: an explicit ``mesh_dim`` is validated against the mesh,
    a 1D mesh resolves to axis 0, and a multi-dimensional mesh resolves the
    axis named ``"tp"``. The class dimension must be sharded by exactly one
    mesh axis.

    Args:
        mesh: Mesh holding the class-sharding axis.
        mesh_dim: Explicitly declared class-sharding axis, or ``None`` to
            resolve it from the mesh shape and dimension names.

    Returns:
        The resolved mesh axis index.

    Raises:
        ValueError: If no unique class-sharding axis can be identified.
    """
    if mesh_dim is not None:
        if not isinstance(mesh_dim, int) or not 0 <= mesh_dim < mesh.ndim:
            raise ValueError(
                "Expected the class dimension to be sharded on exactly one "
                f"mesh dimension. Got mesh_dim={mesh_dim} for a "
                f"{mesh.ndim}D mesh."
            )
        return mesh_dim
    if mesh.ndim == 1:
        return 0
    names = mesh.mesh_dim_names or ()
    matches = [axis for axis, name in enumerate(names) if name == "tp"]
    if len(matches) != 1:
        raise ValueError(
            "Expected the class dimension to be sharded on exactly one mesh "
            f"dimension. Got {mesh.ndim}D mesh with dimension names {names}; "
            "pass mesh_dim explicitly or name the sharding axis 'tp'."
        )
    return matches[0]


def _is_floating_torch(tensor: Tensor) -> bool:
    """Check if PyTorch tensor is floating point."""
    return tensor.is_floating_point()


def _compute_vocab_start(vocab_size: int, tp_size: int, rank: int) -> int:
    """Compute the starting index for this rank's vocab shard.

    Args:
        vocab_size: Total vocabulary size.
        tp_size: Tensor parallel world size.
        rank: Current rank in TP mesh.

    Returns:
        Starting index of this rank's vocab shard.

    Note:
        This follows torch.chunk behavior: chunk_size = ceil(vocab_size/tp_size),
        and each rank's start = rank * chunk_size. The last rank may have fewer elements.
    """
    chunk_size = (vocab_size + tp_size - 1) // tp_size  # ceil division
    return rank * chunk_size


def _can_reuse_buffer() -> bool:
    """Keep functional ops for higher-order gradients and graph capture."""
    return not torch.is_grad_enabled() and not _is_tracing_or_compiling() and not torch.jit.is_tracing()


def distributed_log_softmax(
    logits_local: Tensor,
    dim: int,
    mesh: DeviceMesh,
    mesh_dim: int = 0,
    *,
    _reuse_workspace: bool = False,
) -> Tensor:
    """K1: Stable log-softmax on class-sharded dimension.

    Args:
        logits_local: Local logits shard.
        dim: Class dimension.
        mesh: DeviceMesh.
        mesh_dim: Mesh dimension (default 0).
        _reuse_workspace: Allow the custom CE forward to reuse its private buffer.

    Returns:
        Local log-softmax with unchanged layout.

    Communication:
        MAX + SUM all_reduce
    """
    max_local = logits_local.max(dim=dim, keepdim=True).values

    group = mesh.get_group(mesh_dim)
    max_global = _differentiable_all_reduce(max_local, op="max", group=group)

    # In-place/out= ops bypass autocast promotion; keep functional math for
    # low-precision AMP inputs so the log probabilities retain their promoted dtype.
    if _reuse_workspace and _can_reuse_buffer() and not (
        logits_local.dtype in (torch.float16, torch.bfloat16)
        and torch.is_autocast_enabled(logits_local.device.type)
    ):
        # Once the row sums are known, recompute the shift into the dead exponential buffer.
        log_softmax_buffer = logits_local - max_global
        sum_local = log_softmax_buffer.exp_().sum(dim=dim, keepdim=True)
        sum_global = _differentiable_all_reduce(sum_local, op="sum", group=group)
        torch.sub(logits_local, max_global, out=log_softmax_buffer)
        return log_softmax_buffer.sub_(sum_global.log())

    shifted_logits = logits_local - max_global
    sum_local = shifted_logits.exp().sum(dim=dim, keepdim=True)
    sum_global = _differentiable_all_reduce(sum_local, op="sum", group=group)

    return shifted_logits - sum_global.log()


def distributed_nll_loss_forward(
    log_probs: Tensor,
    target: Tensor,
    weight: Optional[Tensor],
    ignore_index: int,
    reduction: str,
    vocab_start: int,
    vocab_end: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """K2: Index target + optional weight + reduction.

    Args:
        log_probs: Sharded log_probs.
        target: Target class indices.
        weight: Optional weights.
        ignore_index: Index to ignore.
        reduction: Reduction method.
        vocab_start: Start index of this vocab shard.
        vocab_end: End index of this vocab shard.

    Returns:
        Tuple of (loss, total_weight, target_mask, vocab_start_tensor).
    """
    target_flat = target.flatten()
    target_mask = (target_flat >= vocab_start) & (target_flat < vocab_end) & (target_flat != ignore_index)
    # Select one valid column per row, including rows owned by another rank.
    local_target = torch.where(target_mask, target_flat - vocab_start, 0)
    rows = log_probs.reshape(-1, log_probs.shape[-1])
    selected = rows.gather(1, local_target.unsqueeze(1)).squeeze(1)
    if weight is None:
        total_weight = target_mask.sum().to(log_probs.dtype).reshape(1)
    else:
        sample_weights = weight[torch.where(target_mask, target_flat, 0)]
        selected = selected * sample_weights
        total_weight = sample_weights.masked_select(target_mask).sum().reshape(1)

    if reduction == "none":
        loss = torch.where(target_mask, -selected, 0).reshape(target.shape)
    else:
        # Keep the compact, row-ordered FP32 sum. Padding non-local rows
        # with zeros changes the reduction tree and hence the training loss.
        loss = (-selected.masked_select(target_mask)).sum().reshape(1)

    return loss, total_weight, target_mask, torch.tensor(
        vocab_start, dtype=torch.long, device=log_probs.device
    )


class _CrossEntropyGradients(NamedTuple):
    """Gradients aligned with the eight inputs of the autograd function."""

    input_local: Tensor
    target: None = None
    weight: None = None
    ignore_index: None = None
    reduction: None = None
    vocab_size: None = None
    mesh: None = None
    mesh_dim: None = None


class _CrossEntropyContext(NamedTuple):
    """State required by the custom cross-entropy backward pass."""

    log_probs_local: Tensor
    target: Tensor
    weight: Optional[Tensor]
    total_weight: Tensor
    target_mask: Tensor
    vocab_start_tensor: Tensor
    reduction: str
    ignore_index: int
    vocab_start: int
    vocab_end: int


def _compute_cross_entropy_gradient(
    state: _CrossEntropyContext,
    grad_output: Tensor,
) -> Tensor:
    """Compute the local logits gradient for one reduction mode."""
    target_flat = state.target.flatten()
    log_probs = state.log_probs_local
    softmax_local = log_probs.reshape(-1, log_probs.shape[-1]).exp()
    ignore_mask = target_flat != state.ignore_index

    if state.weight is not None:
        # Ignore positions can contain -100, so use a valid class index before
        # masking their gradients out below.
        safe_target = torch.where(ignore_mask, target_flat, torch.zeros_like(target_flat))
        sample_weights = state.weight[safe_target]
    else:
        sample_weights = None

    if state.reduction == "mean":
        grad_scale = grad_output / state.total_weight.clamp(min=1e-12)
    elif state.reduction == "sum":
        grad_scale = grad_output
    else:
        grad_scale = grad_output.flatten()

    grad_scale_expanded = (
        grad_scale.unsqueeze(-1) if state.reduction == "none" else grad_scale.reshape(1, 1)
    )
    if sample_weights is not None:
        grad_scale_expanded = grad_scale_expanded * sample_weights.unsqueeze(-1)

    # There is exactly one destination per row. Non-owner ranks keep the
    # softmax contribution, while ignored rows have zero gradient everywhere.
    local_targets = torch.where(state.target_mask, target_flat - state.vocab_start, 0).unsqueeze(1)
    correction = torch.where(state.target_mask.unsqueeze(1), grad_scale_expanded, 0)
    # Read target probabilities before scaling the buffer, or these entries would be scaled twice.
    updated = softmax_local.gather(1, local_targets) * grad_scale_expanded - correction
    if _can_reuse_buffer() and softmax_local.dtype == grad_scale_expanded.dtype:
        # exp() created a private tensor. Saved log probabilities must survive repeated backward.
        grad_input = softmax_local.mul_(grad_scale_expanded)
    else:
        grad_input = softmax_local * grad_scale_expanded
    rows = torch.arange(grad_input.shape[0], device=grad_input.device)
    grad_input[rows, local_targets.squeeze(1)] = updated.squeeze(1)
    grad_input.masked_fill_(~ignore_mask.unsqueeze(1), 0)
    return grad_input


class DistributedCrossEntropyFunction(torch.autograd.Function):
    """K3: Fused backward for distributed cross_entropy."""

    @staticmethod
    def forward(
        ctx: Any,
        input_local: Tensor,
        target: Tensor,
        weight: Optional[Tensor],
        ignore_index: int,
        reduction: str,
        vocab_size: int,
        mesh: DeviceMesh,
        mesh_dim: int,
    ) -> Tensor:
        """Forward pass with shared context setup for each reduction mode."""
        ctx.vocab_start = _compute_vocab_start(
            vocab_size, mesh.size(mesh_dim), mesh.get_local_rank(mesh_dim)
        )
        ctx.vocab_end = ctx.vocab_start + input_local.shape[-1]
        ctx.reduction = reduction
        ctx.ignore_index = ignore_index
        log_probs_local = distributed_log_softmax(
            input_local, dim=-1, mesh=mesh, mesh_dim=mesh_dim, _reuse_workspace=True
        )
        # Use int64 indices for gather and the gradient update on all backends.
        target = target.long()
        nll_result = distributed_nll_loss_forward(
            log_probs_local,
            target,
            weight,
            ignore_index,
            reduction,
            ctx.vocab_start,
            ctx.vocab_end,
        )
        loss, total_weight = nll_result[:2]
        if reduction in ("mean", "sum"):
            group = mesh.get_group(mesh_dim)
            loss = _differentiable_all_reduce(loss, op="sum", group=group)
            if reduction == "mean":
                total_weight = _differentiable_all_reduce(
                    total_weight, op="sum", group=group
                )
        if reduction != "mean":
            total_weight = torch.zeros(1, dtype=loss.dtype, device=loss.device)
        ctx.save_for_backward(
            log_probs_local, target, weight, total_weight, nll_result[2], nll_result[3]
        )
        if reduction == "mean":
            return torch.where(total_weight == 0, torch.full_like(loss, float("nan")), loss / total_weight)
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Optional[Tensor], ...]:
        """Backward pass (vectorized implementation)."""
        state = _CrossEntropyContext(
            *ctx.saved_tensors,
            reduction=ctx.reduction,
            ignore_index=ctx.ignore_index,
            vocab_start=ctx.vocab_start,
            vocab_end=ctx.vocab_end,
        )
        return _CrossEntropyGradients(_compute_cross_entropy_gradient(state, grad_output))


def vocab_parallel_cross_entropy_local(
    local_logits: Tensor,
    target: Tensor,
    *,
    vocab_size: int,
    mesh: "DeviceMesh",
    mesh_dim: Optional[int] = None,
    ignore_index: int = -100,
    reduction: str = "sum",
) -> Tensor:
    """Vocab-parallel cross entropy on a local logits shard (local-first).

    AutoModels production entry: the caller owns the sharding contract and
    passes the local shard directly, so no temporary DTensor is created per
    call. ``mesh``/``mesh_dim`` identify the single mesh axis that shards the
    class dimension; see :func:`_resolve_class_mesh_dim`.

    Args:
        local_logits: Local class-sharded logits, ``[..., local_vocab_size]``.
            Rank above 2 is flattened to ``[-1, local_vocab_size]`` together
            with ``target``.
        target: Class indices aligned with the leading dims of
            ``local_logits``.
        vocab_size: Global vocabulary size (across all shard ranks).
        mesh: Mesh holding the class-sharding axis.
        mesh_dim: Explicit class-sharding mesh axis; ``None`` resolves it
            from the mesh (1D mesh → axis 0; otherwise the axis named "tp").
        ignore_index: Target value excluded from the loss.
        reduction: Reduction method: 'none', 'mean', or 'sum'.

    Returns:
        Loss tensor.

    Raises:
        ValueError: If the class-sharding mesh axis cannot be uniquely
            identified, the target is probabilistic, or the reduction is
            invalid.
    """
    mesh_dim = _resolve_class_mesh_dim(mesh, mesh_dim)
    _validate_target_type_base(_is_floating_torch(target))
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Invalid reduction: {reduction}. Must be 'none', 'mean', or 'sum'.")

    local_vocab_size = local_logits.shape[-1]
    if local_logits.ndim > 2:
        local_logits = local_logits.reshape(-1, local_vocab_size)
        target = target.reshape(-1)

    return DistributedCrossEntropyFunction.apply(
        local_logits,
        target,
        None,
        ignore_index,
        reduction,
        vocab_size,
        mesh,
        mesh_dim,
    )


def entropy_from_logits(logits: Tensor, *, mesh: DeviceMesh, chunk_size: Optional[int] = None) -> Tensor:
    """Return FP32 per-token entropy; optionally process ``chunk_size`` tokens at a time.

    With ``chunk_size=None`` (the default), process all tokens together.
    """
    if mesh.ndim != 1:
        raise ValueError("Vocabulary-parallel entropy requires a one-dimensional vocabulary mesh")
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError("chunk_size must be positive or None")
    return _VocabParallelEntropy.apply(logits, mesh, chunk_size)


class _VocabParallelEntropy(torch.autograd.Function):
    """Compute shard-local entropy gradients with optional token chunking."""

    @staticmethod
    def forward(ctx: Any, logits: Tensor, mesh: "DeviceMesh", chunk_size: Optional[int]) -> Tensor:
        """Sum vocabulary-local entropy contributions without gathering logits."""
        flat = logits.reshape(-1, logits.shape[-1])
        entropy = torch.empty(
            flat.shape[0],
            dtype=torch.float32,
            device=logits.device,
        )
        needs_backward = ctx.needs_input_grad[0]
        chunk_size = chunk_size if chunk_size is not None else max(flat.shape[0], 1)
        for start in range(0, flat.shape[0], chunk_size):
            values = flat[start : start + chunk_size].float()
            local_log_probs = distributed_log_softmax(
                values,
                dim=-1,
                mesh=mesh,
                mesh_dim=0,
            )
            local_probabilities = local_log_probs.exp()
            local_entropy = -(local_probabilities * local_log_probs).sum(dim=-1)
            torch.distributed.all_reduce(local_entropy, group=mesh.get_group())
            entropy[start : start + len(values)] = local_entropy
        if needs_backward:
            ctx.save_for_backward(logits, entropy)
            ctx.mesh = mesh
            ctx.chunk_size = chunk_size
        return entropy.reshape(logits.shape[:-1])

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[Tensor, None, None]:
        """Recompute local probabilities and return the logits-shard gradient."""
        logits, entropy = ctx.saved_tensors
        flat = logits.reshape(-1, logits.shape[-1])
        gradient = torch.empty_like(flat)
        grad = grad_output.reshape(-1)
        for start in range(0, flat.shape[0], ctx.chunk_size):
            end = start + ctx.chunk_size
            log_probs = distributed_log_softmax(
                flat[start:end].float(),
                dim=-1,
                mesh=ctx.mesh,
                mesh_dim=0,
            )
            local = -log_probs.exp() * (log_probs + entropy[start:end, None])
            local.mul_(grad[start:end, None])
            gradient[start:end].copy_(local)
        return gradient.reshape(logits.shape), None, None
