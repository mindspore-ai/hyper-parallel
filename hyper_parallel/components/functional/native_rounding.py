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

"""Opt-in native-boundary primitives; CPU paths use ordinary Torch operations."""
from __future__ import annotations
from importlib import import_module
from types import ModuleType
import torch
from torch.nn import functional


def _backend() -> ModuleType:
    """Load optional Triton dependencies only when NPU execution is selected."""
    try:
        return import_module("hyper_parallel.components.functional._native_rounding_kernels")
    except ImportError as error:
        raise RuntimeError("Native-boundary NPU execution requires Triton-Ascend") from error


def rms_norm(hidden: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Preserve HF FP32 statistics and the cast before scale multiplication.

    Args:
        hidden: Floating hidden states; their last dimension is normalized.
        weight: One-dimensional scale with the same compute dtype.
        epsilon: Positive variance offset.
    """
    if hidden.dtype != weight.dtype or not hidden.is_floating_point():
        raise TypeError("Native-boundary RMSNorm requires matching floating compute dtypes")
    if hidden.ndim < 1 or weight.ndim != 1 or hidden.shape[-1] != weight.numel() or epsilon <= 0:
        raise ValueError("RMSNorm requires a matching one-dimensional scale and positive epsilon")
    if hidden.device != weight.device:
        raise ValueError("RMSNorm hidden states and scale must share a device")
    if hidden.device.type != "npu":
        values = hidden.float()
        return weight * (values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + epsilon)).to(hidden.dtype)
    if hidden.dtype not in (torch.float32, torch.bfloat16) or weight.numel() > 1024:
        raise ValueError("NPU native-boundary RMSNorm supports FP32/BF16 with hidden size at most1024")
    return _backend().rms_norm(hidden, weight, epsilon)


def _validate_rotary_shapes(query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """Validate the paired BNSD and broadcast coefficient shapes."""
    if query.ndim != 4 or key.ndim != 4 or query.shape[-1] != 64 or key.shape[-1] != 64:
        raise ValueError("Paired native-boundary RoPE requires BNSD tensors with head dimension64")
    if cos.ndim != 3 or cos.shape != sin.shape or cos.shape[-1] != 64:
        raise ValueError("RoPE coefficients must have matching [batch,sequence,64] shapes")
    if query.shape[0] != key.shape[0] or query.shape[2] != key.shape[2]:
        raise ValueError("RoPE query and key must share batch and sequence dimensions")
    if cos.shape[0] not in (1, query.shape[0]) or cos.shape[1] != query.shape[2]:
        raise ValueError("RoPE coefficient batch must match or broadcast over the query batch")


def _validate_rotary_values(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, verify_coefficients: bool
) -> None:
    """Validate compute types, placement and paired coefficient semantics."""
    if not query.device == key.device == cos.device == sin.device:
        raise ValueError("RoPE inputs and coefficients must share a device")
    if not query.dtype == key.dtype == cos.dtype == sin.dtype:
        raise TypeError("Paired RoPE requires matching query, key and coefficient compute dtypes")
    if query.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("Paired native-boundary RoPE supports FP32 and BF16")
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("RoPE coefficient gradients are unsupported by the paired-half kernel")
    if verify_coefficients and (
        not torch.equal(cos[..., :32], cos[..., 32:]) or not torch.equal(sin[..., :32], sin[..., 32:])
    ):
        raise ValueError("Paired RoPE requires duplicated cosine and sine halves")


def paired_rotary(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    verify_coefficients: bool = True,
    layout_boundary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply native per-product rounding for paired-half BNSD RoPE.

    Coefficient halves must be identical. Model providers that own the native HF
    rotary producer may establish this invariant structurally and omit value checks.

    Args:
        query: Query activations in batch/head/sequence/channel order.
        key: Key activations in batch/head/sequence/channel order.
        cos: Frozen duplicated-half cosine coefficients.
        sin: Frozen duplicated-half sine coefficients."""
    _validate_rotary_shapes(query, key, cos, sin)
    _validate_rotary_values(query, key, cos, sin, verify_coefficients)
    if query.device.type == "npu":
        return _backend().rotary(query, key, cos.contiguous(), sin.contiguous(), layout_boundary)

    def rotate(value: torch.Tensor) -> torch.Tensor:
        """Rotate.

        Args:
            value: Value supplied by the caller."""
        left, right = value.chunk(2, dim=-1)
        return value * cos.unsqueeze(1) + torch.cat((-right, left), dim=-1) * sin.unsqueeze(1)

    return rotate(query), rotate(key)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Preserve SiLU's rounded output and native backward without merging weights.

    Args:
        gate: Native gate-projection activations.
        up: Native up-projection activations."""
    if gate.shape != up.shape or gate.dtype != up.dtype or gate.device != up.device:
        raise ValueError("SwiGLU gate and up activations must have identical shape, dtype and device")
    if gate.device.type != "npu":
        return functional.silu(gate) * up
    if gate.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("Native-boundary NPU SwiGLU supports FP32 and BF16")
    return _backend().swiglu(gate, up)


def write_ce_gradient(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    scale_buffer: torch.Tensor,
    destination: torch.Tensor,
    ignore_index: int,
) -> None:
    """Fuse NLL/log-softmax gradients into internally owned BF16 logits storage.

    The loss component owns destination exclusively. Input logits and parameters
    supplied by its callers are never overwritten.

    Args:
        log_probs: FP32 native log probabilities.
        labels: Aligned target token indices with ignored positions.
        scale_buffer: Padded FP32 loss-gradient scale buffer.
        destination: Privately owned BF16 logits storage to receive gradients.
        ignore_index: Target index excluded from the loss."""
    if destination.device.type != "npu" or destination.dtype != torch.bfloat16:
        raise TypeError("Fused CE gradient requires an NPU BF16 private destination")
    if log_probs.shape != destination.shape or log_probs.ndim != 2:
        raise ValueError("Log probabilities must match the private two-dimensional destination")
    if log_probs.dtype != torch.float32 or labels.dtype != torch.long:
        raise TypeError("Fused CE gradient requires FP32 log probabilities and int64 labels")
    if labels.numel() != destination.shape[0] or scale_buffer.numel() < 8:
        raise ValueError("Fused CE gradient requires row-aligned labels and a padded scale buffer")
    if not log_probs.device == labels.device == scale_buffer.device == destination.device:
        raise ValueError("Fused CE gradient tensors must share a device")
    if labels.ndim != 1 or scale_buffer.ndim != 1 or scale_buffer.dtype != torch.float32:
        raise ValueError("Fused CE gradient needs one-dimensional labels and FP32 scale storage")
    if not all(value.is_contiguous() for value in (log_probs, labels, scale_buffer, destination)):
        raise ValueError("Fused CE gradient requires contiguous private storage")
    _backend().write_ce_gradient(log_probs, labels, scale_buffer, destination, ignore_index)
