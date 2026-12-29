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
"""Full or vocabulary-sharded summed cross-entropy with an optional Ascend C implementation."""

from typing import Any, Protocol

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional

from .._dependency import require_package, require_symbol
from ..chunk_loss import projection_options, validate_chunk_options
from ..factory import _select_for_call, ops
from ..registry import OpRegistry
from ..spec import OpSpec
from ._vocab_chunk import VocabParallel, parallel_chunk_loss


class ChunkedCrossEntropyFn(Protocol):
    """Return summed FP32 CE with first-order gradients for hidden states and head weight."""

    def __call__(
        self, hidden_states: torch.Tensor, targets: torch.Tensor, head_weight: torch.Tensor,
        chunk_size: int = 1024, ignore_index: int = -100, *, vocab_parallel: VocabParallel | None = None,
    ) -> torch.Tensor:
        """Accept global labels with a full or TP-local vocabulary."""


CHUNKED_CROSS_ENTROPY = OpSpec[ChunkedCrossEntropyFn](config_key="chunked_cross_entropy")


def _validate_chunk_shapes(
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    head_weight: torch.Tensor,
    vocab_parallel: VocabParallel | None = None,
) -> None:
    """Validate tensor ranks and logical dimensions."""
    if hidden_states.dim() != 3:
        raise ValueError(
            "hidden_states must have shape [batch, sequence, hidden], "
            f"got {tuple(hidden_states.shape)}"
        )
    shards = vocab_parallel.size if vocab_parallel and vocab_parallel.sequence_parallel else 1
    expected = (hidden_states.size(0), hidden_states.size(1) * shards)
    if targets.dim() != 2 or expected != targets.shape:
        raise ValueError(
            "targets must match hidden_states batch/sequence dimensions, "
            f"got hidden={tuple(hidden_states.shape)} and targets={tuple(targets.shape)}"
        )
    if hidden_states.size(1) == 0 or hidden_states.size(2) == 0:
        raise ValueError(
            "hidden_states sequence and hidden dimensions must be non-empty"
        )
    if head_weight.dim() != 2 or head_weight.size(1) != hidden_states.size(2):
        raise ValueError(
            "head_weight must have shape [vocabulary, hidden] matching "
            f"hidden_states, got hidden={tuple(hidden_states.shape)} and "
            f"weight={tuple(head_weight.shape)}"
        )
    if head_weight.size(0) == 0:
        raise ValueError("head_weight vocabulary dimension must be non-empty")


def _validate_chunk_dtypes_and_device(
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    head_weight: torch.Tensor,
) -> None:
    """Validate tensor dtypes and device ownership."""
    if not torch.is_floating_point(hidden_states) or not torch.is_floating_point(
        head_weight
    ):
        raise TypeError("hidden_states and head_weight must be floating-point tensors")
    if targets.dtype != torch.long:
        raise TypeError(f"targets must have dtype torch.long, got {targets.dtype}")
    if hidden_states.dtype != head_weight.dtype:
        raise TypeError(
            "hidden_states and head_weight must have the same dtype, "
            f"got {hidden_states.dtype} and {head_weight.dtype}"
        )
    if not hidden_states.device == targets.device == head_weight.device:
        raise ValueError(
            "hidden_states, targets, and head_weight must be on the same device, "
            f"got {hidden_states.device}, {targets.device}, and {head_weight.device}"
        )


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    head_weight: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    *,
    vocab_parallel: VocabParallel | None = None,
) -> torch.Tensor:
    """Compute summed linear cross-entropy without full-sequence logits.

    Args:
        hidden_states: Local hidden states in ``[B, S, H]`` layout.
        targets: Integer targets aligned with ``hidden_states`` in ``[B, S]``.
        head_weight: Full or TP-local output weight in ``[V_local, H]`` layout.
        chunk_size: Native sequence block size. The fused kernel tiles the vocabulary internally.
        ignore_index: Target value excluded from the summed loss.
        vocab_parallel: Optional vocabulary layout. Labels cover the whole TP sequence, including under SP.

    Returns:
        A scalar FP32 loss sum connected to ``hidden_states`` and
        ``head_weight``.

    Notes:
        Inputs are unchanged. Ignored rows have zero loss and zero hidden gradient.
        Native accumulates rounded per-chunk weight gradients. Ascend C reduces over
        all tokens before rounding and requires local BF16 activations and weight.
        Both apply the upstream scale to the unit gradients.
    """
    validate_chunk_options(chunk_size, ignore_index)
    _validate_chunk_shapes(hidden_states, targets, head_weight, vocab_parallel)
    _validate_chunk_dtypes_and_device(hidden_states, targets, head_weight)
    operation = _select_for_call(CHUNKED_CROSS_ENTROPY, device=hidden_states.device)
    if vocab_parallel is not None:
        return operation(hidden_states, targets, head_weight, chunk_size, ignore_index, vocab_parallel=vocab_parallel)
    return operation(hidden_states, targets, head_weight, chunk_size, ignore_index)


def _native(
    hidden_states: torch.Tensor, targets: torch.Tensor, head_weight: torch.Tensor,
    chunk_size: int = 1024, ignore_index: int = -100, *, vocab_parallel: VocabParallel | None = None,
) -> torch.Tensor:
    if vocab_parallel is not None:
        return parallel_chunk_loss(hidden_states, head_weight, targets, chunk_size, ignore_index, vocab_parallel)
    return _PrecomputedChunkLoss.apply(
        hidden_states,
        head_weight,
        targets,
        chunk_size,
        ignore_index,
    )


def _linear_cross_entropy_chunk(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    target_chunk: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    """Return the FP32 summed cross-entropy for one sequence chunk."""
    logits = functional.linear(
        hidden_chunk.reshape(-1, hidden_chunk.size(-1)),
        weight,
    ).float()
    return functional.cross_entropy(
        logits,
        target_chunk.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )


def _use_transposed_accumulator(buffer: torch.Tensor, grad: torch.Tensor) -> bool:
    """Match a column-major gradient without changing subclass or distributed layouts."""
    if buffer.__class__ is not torch.Tensor or grad.__class__ is not torch.Tensor:
        return False
    if buffer.ndim != 2 or buffer.shape != grad.shape or buffer.dtype != grad.dtype:
        return False
    return buffer.is_contiguous() and not grad.is_contiguous() and grad.t().is_contiguous()


class _PrecomputedChunkLoss(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Precompute per-chunk gradients and replay them in outer backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        """Compute the loss sum and retain accumulated first-order gradients.

        Args:
            ctx: Autograd context used to retain the two gradients.
            hidden_states: Local hidden states in batch, sequence, hidden order.
            head_weight: Output projection weight in vocabulary, hidden order.
            targets: Token labels aligned with the local sequence.
            chunk_size: Maximum number of sequence positions per chunk.
            ignore_index: Label excluded from the loss.

        Returns:
            The scalar FP32 loss summed over all chunks.
        """
        grad_hidden = torch.empty_like(hidden_states)
        grad_weight = torch.zeros_like(head_weight)
        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_states.device)

        grad_and_value = torch.func.grad_and_value(
            _linear_cross_entropy_chunk,
            argnums=(0, 1),
        )
        hidden_chunks = torch.split(hidden_states, chunk_size, dim=1)
        target_chunks = torch.split(targets, chunk_size, dim=1)
        grad_hidden_chunks = torch.split(grad_hidden, chunk_size, dim=1)
        transposed = False
        chunks = zip(hidden_chunks, target_chunks, grad_hidden_chunks, strict=True)
        for index, (hidden_chunk, target_chunk, grad_hidden_chunk) in enumerate(chunks):
            (chunk_grad_hidden, chunk_grad_weight), chunk_loss = grad_and_value(
                hidden_chunk,
                head_weight,
                target_chunk,
                ignore_index,
            )
            grad_hidden_chunk.copy_(chunk_grad_hidden)
            if index == 0 and len(hidden_chunks) > 1:
                transposed = _use_transposed_accumulator(grad_weight, chunk_grad_weight)
                if transposed:
                    # The buffer is still zero. Accumulate in storage order and transpose back only once.
                    grad_weight = grad_weight.view(grad_weight.shape[1], grad_weight.shape[0])
            grad_weight.add_(chunk_grad_weight.t() if transposed else chunk_grad_weight)
            loss_sum.add_(chunk_loss)
            del chunk_grad_hidden, chunk_grad_weight, chunk_loss

        if transposed:
            grad_weight = grad_weight.t().contiguous()
        ctx.save_for_backward(grad_hidden, grad_weight)
        return loss_sum

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_loss_sum: torch.Tensor | None) -> tuple:
        """Replay private gradients with the Trainer's upstream scale.

        Args:
            ctx: Saved per-input gradients.
            grad_loss_sum: Optional upstream scalar gradient.
        """
        if grad_loss_sum is None:
            return None, None, None, None, None
        grad_hidden, grad_weight = ctx.saved_tensors
        return (
            grad_hidden * grad_loss_sum,
            grad_weight * grad_loss_sum,
            None,
            None,
            None,
        )


def _load_native() -> ChunkedCrossEntropyFn:
    return _native


def _load_ascendc() -> ChunkedCrossEntropyFn:
    extension = require_package("ascendc_cce")
    require_symbol(extension, "cut_cross_entropy")

    def run(
        hidden_states: torch.Tensor, targets: torch.Tensor, head_weight: torch.Tensor,
        chunk_size: int = 1024, ignore_index: int = -100, *, vocab_parallel: VocabParallel | None = None,
    ) -> torch.Tensor:
        """Use local tensors inside the head's unshard and reshard hooks.

        Args:
            hidden_states: Local hidden states.
            targets: Aligned next-token labels.
            head_weight: Local weight after data-parallel unshard.
            chunk_size: SP communication window per rank.
            vocab_parallel: Optional TP layout for global row normalization.
            ignore_index: Label excluded from the loss.
        """
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError("Ascend C chunked_cross_entropy requires BF16 hidden states and weight")
        if any(hasattr(tensor, "placements") for tensor in (hidden_states, targets, head_weight)):
            raise ValueError(
                "Ascend C chunked_cross_entropy requires local tensors and the full vocabulary or an explicit TP layout"
            )
        config = ops.get_cce_config()
        cache_bytes, store_logits = projection_options(config)
        if vocab_parallel is not None:
            if not hasattr(torch.ops.ascendc_cce, "_vocab_forward"):
                raise RuntimeError("Rebuild ascendc_cce with vocabulary parallel support")
            if not torch.is_grad_enabled() or not (hidden_states.requires_grad or head_weight.requires_grad):
                cache_bytes, store_logits = 0, False
            stripe = extension._stripe_width(hidden_states.size(-1))
            return parallel_chunk_loss(
                hidden_states, head_weight.contiguous(), targets, chunk_size, ignore_index, vocab_parallel,
                (stripe, cache_bytes, store_logits),
            )
        return extension.cut_cross_entropy(
            hidden_states.contiguous(), head_weight.contiguous(), targets.contiguous(),
            ignore_index=ignore_index, cache_bytes=cache_bytes, store_logits=store_logits,
        )

    return run


def register_chunked_cross_entropy(registry: OpRegistry) -> None:
    """Keep native available on every device and make the BF16 extension opt-in.

    Args:
        registry: Operator registry receiving both implementations.
    """
    registry.register_family("chunked_cross_entropy", specs=(CHUNKED_CROSS_ENTROPY,))
    registry.register_impl(
        CHUNKED_CROSS_ENTROPY, name="native", devices=("cpu", "cuda", "npu"), load=_load_native,
    )
    registry.register_impl(CHUNKED_CROSS_ENTROPY, name="ascendc", devices=("npu",), load=_load_ascendc)
