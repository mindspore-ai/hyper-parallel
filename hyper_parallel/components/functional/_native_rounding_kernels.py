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

"""Explicitly selected Triton-Ascend kernels preserving native rounding.

Native Torch reductions and head GEMMs remain authoritative. Import this module
only after selecting the NPU backend; normal CPU model discovery needs no Triton.
"""
from typing import Any
import torch
import triton
import triton.language as tl
from triton.backends.ascend.compiler import get_libdevice
from torch.autograd.function import once_differentiable

# Vector kernels expose stride metadata and retain each rounded intermediate.
# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
_KERNEL_OPTIONS = "-cce-link-aicore-ll-module " + get_libdevice() + " -ffp-contract=off"


@triton.jit
def _cast_square(input_ptr, output_ptr, element_count: tl.constexpr, block_size: tl.constexpr):
    """Execute a vector kernel with explicit native rounding boundaries."""
    i = tl.program_id(0) * block_size + tl.arange(0, block_size)
    value = tl.load(input_ptr + i, i < element_count, 0).to(tl.float32)
    tl.store(output_ptr + i, value * value, i < element_count)


@triton.jit
def _norm_fwd(
    input_ptr,
    weight_ptr,
    rstd_ptr,
    output_ptr,
    hidden_size: tl.constexpr,
    row_count: tl.constexpr,
    block_cols: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    row = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None]
    col = tl.arange(0, block_cols)[None, :]
    mask = (row < row_count) & (col < hidden_size)
    x = tl.load(input_ptr + row * hidden_size + col, mask, 0).to(tl.float32)
    w = tl.load(weight_ptr + col, col < hidden_size, 0).to(tl.float32)
    r = tl.load(rstd_ptr + row, row < row_count, 0)
    normalized = (x * r).to(input_ptr.dtype.element_ty)
    output = normalized.to(tl.float32) * w
    tl.store(output_ptr + row * hidden_size + col, output, mask)


@triton.jit
def _norm_prepare(
    input_ptr,
    weight_ptr,
    rstd_ptr,
    gradient_ptr,
    weight_terms_ptr,
    dot_ptr,
    hidden_size: tl.constexpr,
    row_count: tl.constexpr,
    block_cols: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    row = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None]
    col = tl.arange(0, block_cols)[None, :]
    mask = (row < row_count) & (col < hidden_size)
    x = tl.load(input_ptr + row * hidden_size + col, mask, 0).to(tl.float32)
    g = tl.load(gradient_ptr + row * hidden_size + col, mask, 0).to(tl.float32)
    w = tl.load(weight_ptr + col, col < hidden_size, 0).to(tl.float32)
    r = tl.load(rstd_ptr + row, row < row_count, 0)
    normalized = (x * r).to(input_ptr.dtype.element_ty).to(tl.float32)
    gw = (g * normalized).to(weight_ptr.dtype.element_ty)
    gn = (g * w).to(input_ptr.dtype.element_ty).to(tl.float32)
    dot = gn * x
    tl.store(weight_terms_ptr + row * hidden_size + col, gw, mask)
    tl.store(dot_ptr + row * hidden_size + col, dot, mask)


@triton.jit
def _norm_finish(
    input_ptr,
    weight_ptr,
    rstd_ptr,
    gradient_ptr,
    mean_gradient_ptr,
    output_ptr,
    hidden_size: tl.constexpr,
    row_count: tl.constexpr,
    block_cols: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    row = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None]
    col = tl.arange(0, block_cols)[None, :]
    mask = (row < row_count) & (col < hidden_size)
    x = tl.load(input_ptr + row * hidden_size + col, mask, 0).to(tl.float32)
    gm = tl.load(mean_gradient_ptr + row, row < row_count, 0)
    magnitude = tl.exp(tl.log(tl.abs(x)))
    xp1 = tl.where(x < 0, -magnitude, magnitude)
    xp1 = tl.where(x == 0, x, xp1)
    indirect = 2.0 * xp1 * gm
    g = tl.load(gradient_ptr + row * hidden_size + col, mask, 0).to(tl.float32)
    w = tl.load(weight_ptr + col, col < hidden_size, 0).to(tl.float32)
    r = tl.load(rstd_ptr + row, row < row_count, 0)
    gn = (g * w).to(input_ptr.dtype.element_ty).to(tl.float32)
    direct = gn * r
    tl.store(output_ptr + row * hidden_size + col, direct + indirect, mask)


class _NativeRmsNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            x: Source activations.
            w: Source normalization weight.
            eps: Positive normalization stability constant."""
        if x.device.type == "cpu":
            values = x.float()
            variance = values.pow(2).mean(-1, keepdim=True)
        else:
            squared = torch.empty_like(x, dtype=torch.float32)
            _cast_square[triton.cdiv(x.numel(), 8192),](
                x,
                squared,
                element_count=x.numel(),
                block_size=8192,
                multibuffer=False,
                bisheng_options="-cce-link-aicore-ll-module " + get_libdevice() + " -ffp-contract=off",
            )
            variance = squared.mean(-1, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        ctx.save_for_backward(x, w, rstd)
        if x.device.type == "cpu":
            return w * (values * rstd).to(x.dtype)
        output = torch.empty_like(x)
        _norm_fwd[triton.cdiv(x.numel() // x.shape[-1], 8),](
            x,
            w,
            rstd,
            output,
            hidden_size=x.shape[-1],
            row_count=x.numel() // x.shape[-1],
            block_cols=triton.next_power_of_2(x.shape[-1]),
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            grad: Incoming output gradient."""
        (x, w, rstd) = ctx.saved_tensors
        grad = grad.contiguous()
        if x.device.type == "cpu":
            values = x.float()
            normed = (values * rstd).to(x.dtype)
            weight_terms = grad * normed
            gnorm = (grad * w).float()
            dot = gnorm * values
        else:
            weight_terms = torch.empty_like(x)
            dot = torch.empty_like(x, dtype=torch.float32)
            _norm_prepare[triton.cdiv(x.numel() // x.shape[-1], 8),](
                x,
                w,
                rstd,
                grad,
                weight_terms,
                dot,
                hidden_size=x.shape[-1],
                row_count=x.numel() // x.shape[-1],
                block_cols=triton.next_power_of_2(x.shape[-1]),
            )
        rstd_grad = dot.sum_to_size(rstd.shape)
        del dot
        weight_grad = weight_terms.sum_to_size(w.shape)
        variance_grad = -0.5 * rstd_grad * rstd.pow(3)
        mean_grad = variance_grad / x.shape[-1]
        if x.device.type == "cpu":
            hidden_grad = (gnorm * rstd + 2.0 * values * mean_grad).to(x.dtype)
        else:
            # The reduction consumes private terms before reuse. A single-row
            # reduction can alias its source, so retain separate output there.
            hidden_grad = weight_terms if x.numel() > w.numel() else torch.empty_like(x)
            _norm_finish[triton.cdiv(x.numel() // x.shape[-1], 8),](
                x,
                w,
                rstd,
                grad,
                mean_grad,
                hidden_grad,
                hidden_size=x.shape[-1],
                row_count=x.numel() // x.shape[-1],
                block_cols=triton.next_power_of_2(x.shape[-1]),
                multibuffer=False,
                bisheng_options="-cce-link-aicore-ll-module " + get_libdevice() + " -ffp-contract=off",
            )
        return (hidden_grad, weight_grad, None)


@triton.jit
def _rope_kernel(
    input_ptr,
    cos_ptr,
    sin_ptr,
    output_ptr,
    sequence_length: tl.constexpr,
    input_batch_stride: tl.constexpr,
    input_head_stride: tl.constexpr,
    input_sequence_stride: tl.constexpr,
    output_batch_stride: tl.constexpr,
    output_head_stride: tl.constexpr,
    output_sequence_stride: tl.constexpr,
    cos_batch_stride: tl.constexpr,
    cos_sequence_stride: tl.constexpr,
    backward: tl.constexpr,
    rows_per_program: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    sequence_index = tl.program_id(0) * rows_per_program + tl.arange(0, rows_per_program)[:, None]
    b = tl.program_id(1)
    h = tl.program_id(2)
    d = tl.arange(0, 32)[None, :]
    mask = sequence_index < sequence_length
    off = b * input_batch_stride + h * input_head_stride + sequence_index * input_sequence_stride + d
    co = b * cos_batch_stride + sequence_index * cos_sequence_stride + d
    x1 = tl.load(input_ptr + off, mask, 0).to(tl.float32)
    x2 = tl.load(input_ptr + off + 32, mask, 0).to(tl.float32)
    c1 = tl.load(cos_ptr + co, mask, 0).to(tl.float32)
    c2 = c1
    s1 = tl.load(sin_ptr + co, mask, 0).to(tl.float32)
    s2 = s1
    a1 = (x1 * c1).to(input_ptr.dtype.element_ty).to(tl.float32)
    a2 = (x2 * c2).to(input_ptr.dtype.element_ty).to(tl.float32)
    if backward:
        z1 = (x2 * s2).to(input_ptr.dtype.element_ty).to(tl.float32)
        z2 = (x1 * s1).to(input_ptr.dtype.element_ty).to(tl.float32)
        y1 = a1 + z1
        y2 = a2 - z2
    else:
        z1 = (-x2 * s1).to(input_ptr.dtype.element_ty).to(tl.float32)
        z2 = (x1 * s2).to(input_ptr.dtype.element_ty).to(tl.float32)
        y1 = a1 + z1
        y2 = a2 + z2
    dest = b * output_batch_stride + h * output_head_stride + sequence_index * output_sequence_stride + d
    tl.store(output_ptr + dest, y1, mask)
    tl.store(output_ptr + dest + 32, y2, mask)


def _launch_rotary(x, c, s, back=False, layout_boundary=False):
    if layout_boundary and back:
        y = torch.empty((x.shape[0], x.shape[2], x.shape[1], x.shape[3]), device=x.device, dtype=x.dtype).transpose(
            1, 2
        )
    elif layout_boundary:
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    else:
        y = torch.empty_like(x)
    rows = 256 if x.dtype == torch.bfloat16 else 128
    _rope_kernel[triton.cdiv(x.shape[2], rows), x.shape[0], x.shape[1]](
        x,
        c,
        s,
        y,
        sequence_length=x.shape[2],
        input_batch_stride=x.stride(0),
        input_head_stride=x.stride(1),
        input_sequence_stride=x.stride(2),
        output_batch_stride=y.stride(0),
        output_head_stride=y.stride(1),
        output_sequence_stride=y.stride(2),
        cos_batch_stride=0 if c.shape[0] == 1 else c.stride(0),
        cos_sequence_stride=c.stride(1),
        backward=back,
        rows_per_program=rows,
        multibuffer=False,
        bisheng_options="-cce-link-aicore-ll-module " + get_libdevice() + " -ffp-contract=off",
    )
    return y


class _NativeRotary(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, c: torch.Tensor, s: torch.Tensor, layout_boundary: bool) -> torch.Tensor:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            x: Source activations.
            c: Frozen cosine coefficients.
            s: Frozen sine coefficients.
            layout_boundary: Select forward attention and backward projection storage layouts."""
        if c.requires_grad or s.requires_grad:
            raise ValueError("Frozen rotary embeddings required")
        ctx.save_for_backward(c, s)
        ctx.layout_boundary = layout_boundary
        return _launch_rotary(x, c, s, layout_boundary=layout_boundary)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, g: torch.Tensor) -> tuple:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            g: Incoming output gradient."""
        (c, s) = ctx.saved_tensors
        return (_launch_rotary(g, c, s, True, ctx.layout_boundary), None, None, None)


@triton.jit
def _swiglu_forward(gate_ptr, up_ptr, output_ptr, element_count: tl.constexpr, block_size: tl.constexpr):
    """Execute a vector kernel with explicit native rounding boundaries."""
    i = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = i < element_count
    g = tl.load(gate_ptr + i, mask, 0).to(tl.float32)
    denominator = 1.0 + tl.exp(-g)
    activation = (g / denominator).to(gate_ptr.dtype.element_ty).to(tl.float32)
    u = tl.load(up_ptr + i, mask, 0).to(tl.float32)
    tl.store(output_ptr + i, activation * u, mask)


@triton.jit
def _swiglu_backward(
    gate_ptr,
    up_ptr,
    gradient_ptr,
    gate_gradient_ptr,
    up_gradient_ptr,
    element_count: tl.constexpr,
    block_size: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    i = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = i < element_count
    g = tl.load(gate_ptr + i, mask, 0).to(tl.float32)
    denominator = 1.0 + tl.exp(-g)
    activation = (g / denominator).to(gate_ptr.dtype.element_ty).to(tl.float32)
    u = tl.load(up_ptr + i, mask, 0).to(tl.float32)
    dy = tl.load(gradient_ptr + i, mask, 0).to(tl.float32)
    mul_gradient = (dy * u).to(gate_ptr.dtype.element_ty).to(tl.float32)
    tl.store(gate_gradient_ptr + i, mul_gradient, mask)
    tl.store(up_gradient_ptr + i, dy * activation, mask)


class _NativeSwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            gate: Native gate-projection activations.
            up: Native up-projection activations."""
        ctx.save_for_backward(gate, up)
        if gate.device.type == "cpu":
            return torch.nn.functional.silu(gate) * up
        out = torch.empty_like(gate)
        _swiglu_forward[triton.cdiv(gate.numel(), 16384),](
            gate,
            up,
            out,
            element_count=gate.numel(),
            block_size=16384,
            multibuffer=False,
            bisheng_options=_KERNEL_OPTIONS,
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        """Preserve the native first-order autograd boundary.

        Args:
            ctx: Autograd context retaining the required source tensors.
            gradient: Incoming output gradient."""
        (gate, up) = ctx.saved_tensors
        if gate.device.type == "cpu":
            return (
                torch.ops.aten.silu_backward.default(gradient * up, gate),
                gradient * torch.nn.functional.silu(gate),
            )
        gradient = gradient.contiguous()
        dg = torch.empty_like(gate)
        du = torch.empty_like(up)
        _swiglu_backward[triton.cdiv(gate.numel(), 8192),](
            gate,
            up,
            gradient,
            dg,
            du,
            element_count=gate.numel(),
            block_size=8192,
            multibuffer=False,
            bisheng_options=_KERNEL_OPTIONS,
        )
        return (torch.ops.aten.silu_backward.default(dg, gate), du)


@triton.jit
def _bf16_ce_gradient(
    log_probs_ptr,
    labels_ptr,
    scale_ptr,
    output_ptr,
    element_count: tl.constexpr,
    vocabulary_size: tl.constexpr,
    ignore_index: tl.constexpr,
    block_cols: tl.constexpr,
):
    """Execute a vector kernel with explicit native rounding boundaries."""
    lanes = tl.arange(0, 8)[:, None]
    row = tl.program_id(0) * 8 + lanes
    col = tl.program_id(1) * block_cols + tl.arange(0, block_cols)[None, :]
    valid = (row < element_count // vocabulary_size) & (col < vocabulary_size)
    target = tl.load(labels_ptr + row, row < element_count // vocabulary_size, ignore_index).to(tl.int32)
    log_probability = tl.load(log_probs_ptr + row * vocabulary_size + col, valid, 0).to(tl.float32)
    scale = tl.load(scale_ptr + lanes).to(tl.float32)
    negative_scale = tl.where(target != ignore_index, -scale, 0.0)
    point_gradient = tl.where((col == target) & (target != ignore_index), -scale, 0.0)
    derivative = point_gradient - tl.exp(log_probability) * negative_scale
    tl.store(output_ptr + row * vocabulary_size + col, derivative, valid)


def rms_norm(hidden: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Apply the explicit native-statistics normalization kernel.

    Args:
        hidden: Input hidden activations.
        weight: Read-only source projection or normalization weight.
        epsilon: Positive normalization stability constant."""
    return _NativeRmsNorm.apply(hidden.contiguous(), weight, epsilon)


def rotary(
    query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, layout_boundary: bool = False
) -> tuple:
    """Apply paired-half coefficients without retaining Q/K activations.

    Args:
        query: Query activations in batch/head/sequence/channel order.
        key: Key activations in batch/head/sequence/channel order.
        cos: Frozen duplicated-half cosine coefficients.
        sin: Frozen duplicated-half sine coefficients.
        layout_boundary: Select forward attention and backward projection storage layouts."""
    return _NativeRotary.apply(query, cos, sin, layout_boundary), _NativeRotary.apply(key, cos, sin, layout_boundary)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fuse rounded products while retaining native SiLU backward.

    Args:
        gate: Native gate-projection activations.
        up: Native up-projection activations."""
    return _NativeSwiGLU.apply(gate.contiguous(), up.contiguous())


def write_ce_gradient(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    scale_buffer: torch.Tensor,
    destination: torch.Tensor,
    ignore_index: int,
) -> None:
    """Write only into logits storage owned privately by the loss component.

    Args:
        log_probs: FP32 native log probabilities.
        labels: Aligned target token indices with ignored positions.
        scale_buffer: Padded FP32 loss-gradient scale buffer.
        destination: Privately owned BF16 logits storage to receive gradients.
        ignore_index: Target index excluded from the loss."""
    _bf16_ce_gradient[(triton.cdiv(log_probs.shape[0], 8), triton.cdiv(log_probs.shape[1], 1024))](
        log_probs,
        labels,
        scale_buffer,
        destination,
        element_count=log_probs.numel(),
        vocabulary_size=log_probs.shape[1],
        ignore_index=ignore_index,
        block_cols=1024,
        multibuffer=False,
        bisheng_options=_KERNEL_OPTIONS,
    )
