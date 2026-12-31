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
"""Memory-efficient chunked output projection and cross-entropy.

The full ``[batch, sequence, vocabulary]`` logits tensor is never
materialized. Output projection, FP32 cross-entropy, and first-order
gradients are evaluated one local sequence chunk at a time.
"""

from __future__ import annotations

__all__ = [
    "ChunkedCausalLMLoss",
    "ChunkedCausalLMOutput",
    "chunked_cross_entropy",
]

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

# This loss is a PyTorch Trainer component and differentiates through
# torch.func; there is no platform-neutral autograd equivalent. PyTorch's
# Function metaclass supplies its public variadic dispatch contract.
# pylint: disable=not-callable,abstract-method,arguments-differ
import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional
from transformers.utils import ModelOutput

from hyper_parallel.core.utils.communication import _is_tracing_or_compiling


# Bound the FP32 product of a mixed-dtype scaling tile to 80 MiB.
_SCALE_TILE_ELEMENTS = 20 * 1024 * 1024
# Bound the workspace of mixed-dtype NPU addmm independently of the full vocabulary.
_WEIGHT_TILE_ROWS = 16384


def _scale_weight_grad(weight_grad: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Apply the real upstream scale before narrowing an FP32 accumulator to the weight dtype."""
    mixed_npu_scale = weight_grad.device.type == "npu" and weight_grad.dtype == torch.bfloat16
    if not (
        (mixed_npu_scale or weight_grad.dtype != dtype)
        and weight_grad.__class__ is torch.Tensor
        and scale.__class__ is torch.Tensor
        and scale.dtype == torch.float32
        and weight_grad.is_contiguous()
        and weight_grad.numel() > _SCALE_TILE_ELEMENTS
    ):
        return (weight_grad * scale).to(dtype)

    # Even mul(out=...) can allocate a full FP32 product on NPU. Bound that workspace
    # without modifying the saved gradient, which can be reused by another backward.
    result = torch.empty_like(weight_grad, dtype=dtype)
    sources = weight_grad.view(-1).split(_SCALE_TILE_ELEMENTS)
    destinations = result.view(-1).split(_SCALE_TILE_ELEMENTS)
    for source, destination in zip(sources, destinations, strict=True):
        torch.mul(source, scale, out=destination)
    return result


def _can_project_gradients(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> bool:
    """Only replace linear backward when plain matmuls preserve the original dispatch and dtype."""
    if hidden.__class__ is not torch.Tensor or weight.__class__ not in (torch.Tensor, nn.Parameter):
        return False
    device = hidden.device.type
    if targets.__class__ is not torch.Tensor or device not in ("cpu", "npu", "cuda"):
        return False
    # Native autocast can use BF16 in linear but return FP32 input and weight gradients.
    # Explicit matmuls inside the autocast region would instead return BF16.
    return not torch.is_autocast_enabled(device) or torch.get_autocast_dtype(device) == hidden.dtype


def _summed_ce(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Use the same FP32 objective for the explicit and autograd projection paths."""
    return functional.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="sum")


def _project_weight_grad(
    accumulator: torch.Tensor | None, grad: torch.Tensor, hidden: torch.Tensor,
) -> torch.Tensor:
    """Accumulate dZ.T @ X in the private gradient buffer, never in the parameter's .grad."""
    if accumulator is None:
        return grad.t() @ hidden
    if (
        grad.device.type == "npu" and grad.dtype == torch.bfloat16
        and accumulator.dtype == torch.float32 and accumulator.is_contiguous()
        and not _is_tracing_or_compiling()
    ):
        # NPU addmm_ accepts BF16 operands and an FP32 destination. Pack one
        # vocabulary slice at a time instead of materializing a full partial dW.
        for block, part in zip(accumulator.split(_WEIGHT_TILE_ROWS), grad.split(_WEIGHT_TILE_ROWS, dim=1), strict=True):
            block.addmm_(part.contiguous().t(), hidden)
    else:
        accumulator.add_(grad.t() @ hidden)
    return accumulator


@dataclass
class _WeightGradient:
    """Private dW storage for one loss call; native gradients may arrive column-major."""

    buffer: torch.Tensor | None
    check_layout: bool = False
    transposed: bool = False

    def add_native(self, grad: torch.Tensor) -> None:
        """Accumulate in the first native gradient's storage order when possible.

        Args:
            grad: Weight gradient for one sequence chunk.
        """
        if self.check_layout:
            self.check_layout = False
            self.transposed = _use_transposed_accumulator(self.buffer, grad)
            if self.transposed:
                # The buffer is still zero. Reinterpret its storage only before the first addition.
                self.buffer = self.buffer.view(grad.size(1), grad.size(0))
        self.buffer.add_(grad.t() if self.transposed else grad)

    def result(self) -> torch.Tensor | None:
        """Restore the weight layout once, after the final addition."""
        return self.buffer.t().contiguous() if self.transposed else self.buffer


def _projected_chunk_grads(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    grad_weight: _WeightGradient,
    *,
    argnums: tuple[int, ...],
    ce_grad: Callable,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Differentiate CE at the logits and emit dW directly in [vocabulary, hidden] order."""
    logits = functional.linear(hidden, weight).float()
    grad_logits, loss = ce_grad(logits, targets, ignore_index)
    del logits
    grad = grad_logits.to(hidden.dtype)
    del grad_logits
    grad_hidden = grad @ weight if 0 in argnums else None
    if 1 in argnums:
        grad_weight.buffer = _project_weight_grad(grad_weight.buffer, grad, hidden)
    return grad_hidden, loss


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
    return _summed_ce(logits, target_chunk.reshape(-1), ignore_index)


def _autograd_chunk_grads(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    grad_weight: _WeightGradient,
    *,
    argnums: tuple[int, ...],
    linear_grad: Callable,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Keep native linear derivatives for batched, autocast and subclass inputs."""
    grads, loss = linear_grad(hidden, weight, targets, ignore_index)
    if 1 in argnums:
        grad_weight.add_native(grads[-1])
    return grads[0] if 0 in argnums else None, loss


def _prepare_chunks(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    argnums: tuple[int, ...],
    *,
    single_example: bool,
    multiple_chunks: bool,
    fp32_accum: bool,
) -> tuple[Callable, _WeightGradient]:
    """Build one derivative transform per loss and choose the initial weight accumulator."""
    if not argnums:
        return _linear_cross_entropy_chunk, _WeightGradient(None)
    promote = fp32_accum and multiple_chunks and weight.dtype in (torch.float16, torch.bfloat16)
    # At larger B * chunk_size, retaining FP32 logits for a separate CE transform can raise the peak.
    if single_example and _can_project_gradients(hidden, weight, targets):
        compute = partial(_projected_chunk_grads, argnums=argnums, ce_grad=torch.func.grad_and_value(_summed_ce))
        # The first matrix product owns its storage. Preserve the original layout for
        # transposed weights and a connected zero for ranks without supervised rows.
        if not promote and targets.numel() and weight.stride(1) == 1:
            return compute, _WeightGradient(None)
    else:
        compute = partial(
            _autograd_chunk_grads, argnums=argnums,
            linear_grad=torch.func.grad_and_value(_linear_cross_entropy_chunk, argnums=argnums),
        )
    dtype = torch.float32 if promote else weight.dtype
    buffer = torch.zeros_like(weight, dtype=dtype) if 1 in argnums else None
    return compute, _WeightGradient(buffer, check_layout=multiple_chunks)


def _select_supervised_rows(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    weight: torch.Tensor,
    skip_ignored_tokens: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Keep dense batch boundaries and pack only supervised positions for sparse labels."""
    # A dynamic nonzero changes the projection shape. Traced calls use CE's
    # ignore_index on the original slices, so masks can change between replays.
    if skip_ignored_tokens and not _is_tracing_or_compiling():
        flat_targets = targets.reshape(-1)
        indices = flat_targets.ne(ignore_index).nonzero(as_tuple=True)[0]
        # Batched projections with strided weights rely on the exact sequence groups
        # of native linear backward. Flattening across samples changes those sums.
        keep_groups = targets.size(0) > 1 and not weight.is_contiguous()
        if indices.numel() != targets.numel() and (not keep_groups or indices.numel() == 0):
            flat_hidden = hidden.reshape(-1, hidden.size(-1))
            return flat_hidden.index_select(0, indices), flat_targets.index_select(0, indices), indices
    # Flattening a dense batch would regroup the low-precision dW partial sums.
    if targets.size(0) == 1:
        return hidden[0], targets[0], None
    return hidden, targets, None


def _use_transposed_accumulator(buffer: torch.Tensor, grad: torch.Tensor) -> bool:
    """Match a column-major gradient without changing subclass or distributed layouts."""
    if buffer.__class__ is not torch.Tensor or grad.__class__ is not torch.Tensor:
        return False
    if buffer.ndim != 2 or buffer.shape != grad.shape or buffer.dtype != grad.dtype:
        return False
    return buffer.is_contiguous() and not grad.is_contiguous() and grad.t().is_contiguous()


class _PrecomputedChunkLoss(torch.autograd.Function):
    """Precompute per-chunk gradients and replay them in outer backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        fp32_accum: bool,
        skip_ignored_tokens: bool,
    ) -> torch.Tensor:
        """Compute the loss sum and retain accumulated first-order gradients.

        Args:
            ctx: Autograd context owning gradient requirements and saved tensors.
            hidden_states: Local activations in [B, S, H] layout.
            head_weight: Full output projection weight in [V, H] layout.
            targets: Aligned next-token targets in [B, S] layout.
            chunk_size: Maximum sequence rows per batch item in one projection.
            ignore_index: Target value excluded from the summed loss.
            fp32_accum: Sum low-precision weight gradients across chunks in FP32.
            skip_ignored_tokens: Allow eager projection to omit rows with ignored targets.

        Returns:
            FP32 sum of cross-entropy over supervised local rows.
        """
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        selected_hidden, selected_targets, valid_indices = _select_supervised_rows(
            hidden_states, targets, ignore_index, head_weight, skip_ignored_tokens,
        )
        grad_hidden = None
        if need_hidden:
            if valid_indices is None:
                grad_hidden = torch.empty_like(selected_hidden)
            else:
                grad_hidden = hidden_states.new_zeros((targets.numel(), hidden_states.size(-1)))
        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
        argnums = tuple(index for index, needed in enumerate((need_hidden, need_weight)) if needed)
        # Packed rows share the same B * chunk_size logits bound as a dense sequence slice.
        chunk_rows = chunk_size if valid_indices is None else hidden_states.size(0) * chunk_size
        compute_chunk, grad_weight = _prepare_chunks(
            selected_hidden, head_weight, selected_targets, argnums, single_example=hidden_states.size(0) == 1,
            multiple_chunks=selected_targets.size(-1) > chunk_rows, fp32_accum=fp32_accum,
        )
        for start in range(0, selected_targets.size(-1), chunk_rows):
            end = start + chunk_rows
            chunk_args = (
                selected_hidden[..., start:end, :], head_weight, selected_targets[..., start:end], ignore_index,
            )
            if argnums:
                chunk_hidden_grad, chunk_loss = compute_chunk(*chunk_args, grad_weight)
                if need_hidden:
                    if valid_indices is None:
                        grad_hidden[..., start:end, :].copy_(chunk_hidden_grad)
                    else:
                        grad_hidden.index_copy_(0, valid_indices[start:end], chunk_hidden_grad)
                del chunk_hidden_grad
            else:
                chunk_loss = compute_chunk(*chunk_args)
            loss_sum.add_(chunk_loss)
            del chunk_loss
        if grad_hidden is not None:
            grad_hidden = grad_hidden.view_as(hidden_states)

        ctx.weight_dtype = head_weight.dtype
        ctx.save_for_backward(grad_hidden, grad_weight.result())
        return loss_sum

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_loss_sum: torch.Tensor | None) -> tuple:
        """Replay private gradients with the Trainer's upstream scale.

        Args:
            ctx: Autograd context holding accumulated hidden and weight gradients.
            grad_loss_sum: Upstream scale for the local summed objective.

        Returns:
            Scaled hidden/weight gradients and None for nondifferentiable inputs.
        """
        if grad_loss_sum is None:
            return (None,) * 7
        grad_hidden, grad_weight = ctx.saved_tensors
        return (
            grad_hidden * grad_loss_sum if grad_hidden is not None else None,
            _scale_weight_grad(grad_weight, grad_loss_sum, ctx.weight_dtype) if grad_weight is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


def _validate_chunk_options(chunk_size: int, ignore_index: int, fp32_accum: bool, skip_ignored_tokens: bool) -> None:
    """Validate scalar chunk-loss options."""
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
    if not isinstance(fp32_accum, bool):
        raise TypeError("fp32_accum must be a bool")
    if not isinstance(skip_ignored_tokens, bool):
        raise TypeError("skip_ignored_tokens must be a bool")


def _validate_chunk_shapes(
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    head_weight: torch.Tensor,
) -> None:
    """Validate tensor ranks and logical dimensions."""
    if hidden_states.dim() != 3:
        raise ValueError(
            "hidden_states must have shape [batch, sequence, hidden], "
            f"got {tuple(hidden_states.shape)}"
        )
    if targets.dim() != 2 or hidden_states.shape[:2] != targets.shape:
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
    fp32_accum: bool = False,
    skip_ignored_tokens: bool = True,
) -> torch.Tensor:
    """Compute summed linear cross-entropy over supervised rows only.

    Targets are already aligned to hidden states. Eager execution can skip
    ignored rows before projection and restore their hidden gradients as
    zeros. A fully ignored rank still participates in gradient reduction.

    Args:
        hidden_states: Local hidden states in ``[B, S, H]`` layout.
        targets: Integer targets aligned with ``hidden_states`` in ``[B, S]``.
        head_weight: Full-vocabulary output weight in ``[V, H]`` layout.
        chunk_size: Maximum sequence rows per batch item. Each projection has
            at most ``B * chunk_size`` rows.
        ignore_index: Target value excluded from the summed loss.
        fp32_accum: Accumulate BF16/FP16 weight gradients in FP32 when multiple
            chunks contribute. Scale before casting back to the weight dtype.
        skip_ignored_tokens: Allow eager row compaction before projection. False keeps
            the original slices and still excludes ignored targets from cross-entropy.

    Returns:
        A scalar FP32 loss sum connected to ``hidden_states`` and
        ``head_weight``.
    """
    _validate_chunk_options(chunk_size, ignore_index, fp32_accum, skip_ignored_tokens)
    _validate_chunk_shapes(hidden_states, targets, head_weight)
    _validate_chunk_dtypes_and_device(hidden_states, targets, head_weight)
    return _PrecomputedChunkLoss.apply(
        hidden_states,
        head_weight,
        targets,
        chunk_size,
        ignore_index,
        fp32_accum,
        skip_ignored_tokens,
    )


def _get_output_value(model_output: Any, name: str) -> Any:
    """Read one optional value from a mapping or Transformers output."""
    if isinstance(model_output, Mapping):
        return model_output.get(name)
    return getattr(model_output, name, None)


@dataclass
class ChunkedCausalLMOutput(ModelOutput):
    """Training output produced by a model-integrated Chunk Loss adapter."""

    loss_sum: torch.Tensor | None = None
    valid_token_count: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    aux_loss_coef: float | None = None
    logits: torch.Tensor | None = None
    past_key_values: Any | None = None
    hidden_states: Any | None = None
    attentions: Any | None = None
    router_logits: Any | None = None


class ChunkedCausalLMLoss(nn.Module):
    """Trainer-facing model-integrated Chunk Loss objective.

    The configured model-family adapter consumes the prepared model inputs,
    calls :func:`chunked_cross_entropy` before a full LM-head output exists,
    and returns :class:`ChunkedCausalLMOutput`. This module converts the local
    summed CE to one local token mean; global DP/CP weighting remains owned by
    ``mean_global_loss``.
    """

    reads_lm_head_weight = True

    def __init__(
        self,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        labels_are_shifted: bool = True,
        *,
        fp32_accum: bool = False,
        skip_ignored_tokens: bool = True,
    ) -> None:
        """Initialize chunk options and the dataset target alignment.

        Args:
            chunk_size: Number of token rows evaluated per CE chunk.
            ignore_index: Target value excluded from CE and token accounting.
            labels_are_shifted: Require pre-shifted targets by default. False permits raw labels
                and shifts their mask with them; explicit shift_labels always take precedence.
            fp32_accum: Accumulate low-precision LM head weight gradients across chunks in FP32.
            skip_ignored_tokens: Skip ignored rows before projection in compatible eager calls.
        """
        super().__init__()
        _validate_chunk_options(chunk_size, ignore_index, fp32_accum, skip_ignored_tokens)
        if not isinstance(labels_are_shifted, bool):
            raise TypeError("labels_are_shifted must be a bool")
        self.chunk_size = chunk_size
        self.ignore_index = ignore_index
        self.labels_are_shifted = labels_are_shifted
        self.fp32_accum = fp32_accum
        self.skip_ignored_tokens = skip_ignored_tokens
        self._model_is_bound = False

    @staticmethod

    def _parallel_size(distributed_setup: Any, name: str) -> int:
        """Read one topology size from the shared mesh context."""
        mesh = getattr(distributed_setup, "mesh_context", None)
        return int(getattr(mesh, name, 1))

    def _validate_distributed_contract(self, model: nn.Module, distributed_setup: Any) -> Any:
        """Validate Trainer topology and return the optional pipeline partition."""
        from hyper_parallel.data.constants import IGNORE_INDEX  # pylint: disable=import-outside-toplevel

        if self.ignore_index != IGNORE_INDEX:
            raise ValueError(
                "ChunkedCausalLMLoss Trainer integration requires "
                f"ignore_index={IGNORE_INDEX}, got {self.ignore_index}"
            )
        if not self.labels_are_shifted and self._parallel_size(distributed_setup, "cp_size") > 1:
            raise NotImplementedError(
                "Raw-label chunked loss requires CP1; shift global labels before CP partitioning instead"
            )
        tp_size = self._parallel_size(distributed_setup, "tp_size")
        pp_size = self._parallel_size(distributed_setup, "pp_size")
        loss_parallel = bool(getattr(getattr(distributed_setup, "mesh_context", None), "loss_parallel", False))
        partition = getattr(model, "_hp_pipeline_partition", None)
        if tp_size != 1 or (pp_size != 1 and partition is None) or loss_parallel:
            raise NotImplementedError(
                "ChunkedCausalLMLoss requires tp_size=1, pp_size=1 or a model-owned pipeline partition, "
                f"and loss_parallel=false; got tp_size={tp_size}, "
                f"pp_size={pp_size}, loss_parallel={loss_parallel}"
            )
        return partition

    def bind_model(self, model: nn.Module, distributed_setup: Any = None) -> None:
        """Bind the registered model-family Chunk Loss forward adapter.

        Args:
            model: Fully constructed model whose parameter structure is fixed.
            distributed_setup: Shared Trainer distributed setup.

        Raises:
            NotImplementedError: If an unsupported TP/PP/loss-parallel mode is
                active.
            ValueError: If the model family has no Chunk Loss adapter.
        """
        # Token aggregation and the model objective must count the same labels.
        partition = self._validate_distributed_contract(model, distributed_setup)
        if partition is not None and not partition.is_last:
            return
        if getattr(model, "supports_chunked_loss", False):
            head = getattr(model, "lm_head", None)
            if not getattr(head, "supports_chunked_cross_entropy", False):
                raise TypeError("native chunked models must own a compatible terminal head")
            self._model_is_bound = True
            return

        # Lazy imports keep generic loss-package import independent of concrete
        # model families and their optional backend dependencies.
        from hyper_parallel.models.registry import get_model_adapter  # pylint: disable=import-outside-toplevel

        model_type = getattr(getattr(model, "config", None), "model_type", "")
        adapter_spec = get_model_adapter(model_type)
        if adapter_spec is None:
            architectures = getattr(model.config, "architectures", None) or ()
            if architectures:
                adapter_spec = get_model_adapter(architectures[0])
        provider = None if adapter_spec is None else adapter_spec.loss
        if provider is None:
            raise ValueError(
                "ChunkedCausalLMLoss requires a registered model-family loss "
                f"adapter, but model_type={model_type!r} and its architecture provide none"
            )
        adapter = provider()
        bind_chunk_loss = getattr(adapter, "bind_chunk_loss", None)
        if not callable(bind_chunk_loss):
            raise TypeError(
                f"model_type={model_type!r} loss adapter must expose bind_chunk_loss(model)"
            )
        bind_chunk_loss(model)
        self._model_is_bound = True

    def prepare_model_inputs(
        self,
        model_inputs: Mapping[str, Any],
        loss_inputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Prepare aligned targets and optional supervision masks for the model adapter.

        Args:
            model_inputs: Model arguments to copy without passing labels to the decoder.
            loss_inputs: Shifted targets or configured raw labels and an optional loss mask.

        Returns:
            Model arguments with aligned chunk loss targets, mask and projection options.
        """
        if not self._model_is_bound:
            raise RuntimeError("ChunkedCausalLMLoss must be bound before model forward")
        targets = loss_inputs.get("shift_labels")
        loss_mask = loss_inputs.get("loss_mask")
        shift_raw = not isinstance(targets, torch.Tensor) and not self.labels_are_shifted
        if shift_raw:
            targets = loss_inputs.get("labels")
        if not isinstance(targets, torch.Tensor):
            raise ValueError("ChunkedCausalLMLoss requires aligned targets: shift_labels or configured raw labels")
        if loss_mask is not None:
            if not isinstance(loss_mask, torch.Tensor) or loss_mask.shape != targets.shape:
                raise ValueError("loss_mask must be a Tensor with the same shape as targets")
        if shift_raw:
            targets = functional.pad(targets, (0, 1), value=self.ignore_index)[..., 1:].contiguous()
            if loss_mask is not None:
                loss_mask = functional.pad(loss_mask.to(torch.bool), (0, 1), value=False)[..., 1:].contiguous()

        prepared = dict(model_inputs)
        # A legacy one-dictionary caller may leave loss-only fields in
        # model_inputs. Replace them with the adapter's explicit protocol so
        # labels and masks never leak into the decoder's generic **kwargs.
        prepared.pop("labels", None)
        prepared.pop("shift_labels", None)
        prepared.pop("loss_mask", None)
        prepared.update(
            {
                "chunk_loss_targets": targets,
                "chunk_loss_mask": loss_mask,
                "chunk_loss_chunk_size": self.chunk_size,
                "chunk_loss_ignore_index": self.ignore_index,
            }
        )
        if self.fp32_accum:
            prepared["chunk_loss_fp32_accum"] = True
        if not self.skip_ignored_tokens:
            prepared["chunk_loss_skip_ignored_tokens"] = False
        return prepared

    def forward(  # pylint: disable=unused-argument
        self,
        *,
        model_output: Any,
        labels: torch.Tensor | None,
    ) -> torch.Tensor:
        """Normalize one adapter-produced CE sum exactly once."""
        logits = _get_output_value(model_output, "logits")
        if logits is not None:
            raise ValueError(
                "ChunkedCausalLMLoss model adapter materialized logits; expected logits=None"
            )
        loss_sum = _get_output_value(model_output, "loss_sum")
        valid_token_count = _get_output_value(model_output, "valid_token_count")
        if not isinstance(loss_sum, torch.Tensor) or loss_sum.numel() != 1:
            raise ValueError("ChunkedCausalLMLoss requires a scalar Tensor loss_sum")
        if not isinstance(valid_token_count, torch.Tensor) or valid_token_count.numel() != 1:
            raise ValueError(
                "ChunkedCausalLMLoss requires a scalar Tensor valid_token_count"
            )

        denominator = valid_token_count.clamp_min(1).to(loss_sum.dtype)
        local_loss = loss_sum / denominator
        aux_loss = _get_output_value(model_output, "aux_loss")
        if aux_loss is not None:
            if not isinstance(aux_loss, torch.Tensor) or aux_loss.numel() != 1:
                raise ValueError("ChunkedCausalLMLoss aux_loss must be a scalar Tensor")
            aux_loss_coef = _get_output_value(model_output, "aux_loss_coef")
            local_loss = local_loss + float(
                0.0 if aux_loss_coef is None else aux_loss_coef
            ) * aux_loss
        return torch.where(
            valid_token_count.ne(0),
            local_loss,
            torch.zeros_like(local_loss),
        )
