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
"""Half and interleaved rotary position embedding contracts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import torch
from torch.autograd.function import once_differentiable

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class RopeFn(Protocol):
    """Apply split-half rotary position embeddings to a prefix of each head.

    Compute prefix * cos + rotate_half(prefix) * sin, where rotate_half maps
    [first, second] to [-second, first]. The frequency width must be even and
    no larger than the head width; any remaining tail is preserved unchanged.
    A zero-width frequency tensor leaves the input unchanged.
    """

    def __call__(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate the prefix of x covered by the frequencies and retain the tail.

        Args:
            x: States with the head dimension on the final axis.
            cos: Cosines broadcastable to the rotated prefix, with even final width.
            sin: Sines with matching cosine width and broadcast layout.

        Returns:
            Rotated states with the same shape as x, including any unrotated tail.
        """


class InterleavedRopeFn(Protocol):
    """Rotate adjacent Q/K pairs and return the canonical split-half layout.

    The first half of the supplied frequencies rotates adjacent input pairs.
    All rotated even components precede all rotated odd components in each
    output prefix. Any tail beyond the frequency width is preserved. This
    layout conversion is part of the contract, rather than an in-place rotation.
    """

    def __call__(
        self, x: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        *, unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return query and key with their rotated pairs laid out as two halves.

        Args:
            x: Query states with head and sequence axes arranged for unsqueeze_dim.
            key: Key states with the same rotary head prefix as the queries.
            cos: Cosines [sequence, rotary_dim] or [batch, sequence, rotary_dim].
            sin: Sines with matching cosine shape; rotary_dim must be even.
            unsqueeze_dim: Head axis inserted into frequencies: 1 for BNSD or 2 for BSND.

        Returns:
            A tuple of rotated query and key tensors, each preserving its original shape.
        """


class SingleInterleavedRopeFn(Protocol):
    """Rotate one adjacent-pair prefix into split real/imaginary half-bands.

    This is the single-input form of InterleavedRopeFn: each even component
    precedes each odd component in the output, and the nonrotary tail is unchanged.
    """

    def __call__(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
    ) -> torch.Tensor:
        """Return one rotated tensor without computing a second Q/K branch.

        Args:
            x: States [B, N, S, D] or [B, S, N, D].
            cos: Frequencies [S, R] or [B, S, R], with even R no larger than D.
            sin: Sines matching cos; the first half of frequencies rotates adjacent pairs.
            unsqueeze_dim: Head axis: 1 for BNSD or 2 for BSND.

        Returns:
            Rotated states preserving the input shape and unrotated tail.
        """


ROPE = OpSpec[RopeFn](config_key='rope', variant='half')
ROPE_INTERLEAVED = OpSpec[InterleavedRopeFn](config_key='rope', variant='interleaved')
ROPE_INTERLEAVED_SINGLE = OpSpec[SingleInterleavedRopeFn](config_key='rope', variant='interleaved_single')


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the prefix of x covered by the frequencies and retain the tail.

    Args:
        x: States with the head dimension on the final axis.
        cos: Cosines broadcastable to the rotated prefix, with even final width.
        sin: Sines with matching cosine width and broadcast layout.

    Returns:
        Rotated states with the same shape as x, including any unrotated tail.

    Notes:
        Apply split-half rotary position embeddings to a prefix of each head.

        Compute prefix * cos + rotate_half(prefix) * sin, where rotate_half maps
        [first, second] to [-second, first]. The frequency width must be even and
        no larger than the head width; any remaining tail is preserved unchanged.
        A zero-width frequency tensor leaves the input unchanged.
    """
    operation = _select_for_call(ROPE, device=x.device)
    return operation(x, cos, sin)


def rope_interleaved(
    x: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return query and key with their rotated pairs laid out as two halves.

    Args:
        x: Query states with head and sequence axes arranged for unsqueeze_dim.
        key: Key states with the same rotary head prefix as the queries.
        cos: Cosines [sequence, rotary_dim] or [batch, sequence, rotary_dim].
        sin: Sines with matching cosine shape; rotary_dim must be even.
        unsqueeze_dim: Head axis inserted into frequencies: 1 for BNSD or 2 for BSND.

    Returns:
        A tuple of rotated query and key tensors, each preserving its original shape.

    Notes:
        Rotate adjacent Q/K pairs and return the canonical split-half layout.

        The first half of the supplied frequencies rotates adjacent input pairs.
        All rotated even components precede all rotated odd components in each
        output prefix. Any tail beyond the frequency width is preserved. This
        layout conversion is part of the contract, rather than an in-place rotation.
    """
    operation = _select_for_call(ROPE_INTERLEAVED, device=x.device)
    return operation(x, key, cos, sin, unsqueeze_dim=unsqueeze_dim)


def rope_interleaved_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Rotate one adjacent-pair prefix and return canonical split-half features.

    Args:
        x: States [B, N, S, D] or [B, S, N, D].
        cos: Frequencies [S, R] or [B, S, R], with even R no larger than D.
        sin: Sines matching cos.
        unsqueeze_dim: Head axis: 1 for BNSD or 2 for BSND.

    Returns:
        Rotated states preserving the input shape and nonrotary tail.

    Notes:
        The first half of the supplied frequencies rotates adjacent input pairs.
        The output prefix stores all even components followed by all odd components.
        Only one tensor is rotated; no unused key branch is evaluated.
    """
    operation = _select_for_call(ROPE_INTERLEAVED_SINGLE, device=x.device)
    return operation(x, cos, sin, unsqueeze_dim=unsqueeze_dim)


class CachedRopeFn(Protocol):
    """Rotate Q and optional K using a shared position-indexed frequency cache."""

    def __call__(
        self, query: torch.Tensor, cache: torch.Tensor, key: torch.Tensor | None = None,
        positions: torch.Tensor | None = None, *, interleaved: bool = False,
        conjugate: bool = False, sequence_offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return new tensors in the input layout, retaining any unrotated tail."""


ROPE_CACHED = OpSpec[CachedRopeFn](config_key="rope", variant="cached")


def _rotate_prefix(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    rotation: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Rotate the frequency-covered prefix and preserve the remaining head dimensions."""
    rotary_dim = cos.shape[-1]
    if rotary_dim != sin.shape[-1] or rotary_dim > x.shape[-1] or rotary_dim % 2:
        raise ValueError("RoPE requires matching, even frequency dimensions within the input head dimension")
    if rotary_dim == x.shape[-1]:
        return rotation(x, cos, sin)
    prefix, tail = x.split((rotary_dim, x.shape[-1] - rotary_dim), dim=-1)
    return torch.cat((rotation(prefix, cos, sin), tail), dim=-1)


def _half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def _native(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _rotate_prefix(x, cos, sin, _half) if cos.shape[-1] else x


def _rotate_adjacent(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)


def _native_interleaved_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Rotate one adjacent-pair input into canonical split-half layout."""
    if unsqueeze_dim not in (1, 2):
        raise ValueError("Interleaved RoPE supports unsqueeze_dim 1 or 2")
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    rotary_dim = cos.shape[-1]
    if rotary_dim != sin.shape[-1] or rotary_dim % 2 or rotary_dim > x.shape[-1]:
        raise ValueError("RoPE requires matching, even frequency dimensions within the input head dimension")
    if not rotary_dim:
        return x
    cos = cos[..., : rotary_dim // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : rotary_dim // 2].unsqueeze(unsqueeze_dim)
    return torch.cat((_rotate_adjacent(x[..., :rotary_dim], cos, sin), x[..., rotary_dim:]), dim=-1)


def _native_interleaved(
    x: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same single-input rotation to each Q/K branch."""
    return (
        _native_interleaved_single(x, cos, sin, unsqueeze_dim=unsqueeze_dim),
        _native_interleaved_single(key, cos, sin, unsqueeze_dim=unsqueeze_dim),
    )


def _load_npu() -> RopeFn:
    """Load the NPU half-layout rotary embedding adapter."""
    extension = require_package("torch_npu")
    require_symbol(extension, "npu_rotary_mul")

    def half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate a contiguous prefix with the NPU half-layout kernel."""
        return extension.npu_rotary_mul(x.contiguous(), cos, sin, rotary_mode="half")

    def run(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Apply the selected rotation while preserving the unrotated tail."""
        return _rotate_prefix(x, cos, sin, half) if cos.shape[-1] else x

    return run


def _apply_interleaved_rope(
    tensor: torch.Tensor,
    pass_through: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int,
) -> torch.Tensor:
    """Apply interleaved RoPE and append dimensions that bypass rotation."""
    torch_npu = require_package("torch_npu")
    sequence_first = (
        tensor.permute(2, 0, 1, 3)
        if unsqueeze_dim == 1
        else tensor.permute(1, 0, 2, 3)
    )
    seq_length, batch_size, num_heads, head_dim = sequence_first.shape
    if batch_size > 1 and seq_length > 1:
        rotated = torch_npu.npu_rotary_mul(
            sequence_first.reshape(batch_size * seq_length, 1, num_heads, head_dim),
            cos.reshape(batch_size * seq_length, 1, 1, head_dim),
            sin.reshape(batch_size * seq_length, 1, 1, head_dim),
            rotary_mode="interleave",
        ).reshape(seq_length, batch_size, num_heads, head_dim)
    else:
        rotated = torch_npu.npu_rotary_mul(
            sequence_first.clone(),
            cos.unsqueeze(-2),
            sin.unsqueeze(-2),
            rotary_mode="interleave",
        )
    rotated = rotated.permute(1, 2, 0, 3)
    # Transpose pairs instead of strided slices to avoid scattered writes in backward.
    rotated = rotated.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
    if unsqueeze_dim == 2:
        rotated = rotated.transpose(1, 2)
    return torch.cat((rotated, pass_through), dim=-1) if pass_through.shape[-1] else rotated


def _npu_interleaved_single(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Adapt one adjacent-pair tensor to the NPU rotation kernel."""
    if unsqueeze_dim not in (1, 2):
        raise ValueError("NPU interleaved RoPE supports unsqueeze_dim 1 or 2")
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    rotary_dim = cos.shape[-1]
    if rotary_dim != sin.shape[-1] or rotary_dim % 2 or rotary_dim > x.shape[-1]:
        raise ValueError("RoPE requires matching, even frequency dimensions within the input head dimension")
    if not rotary_dim:
        return x
    rotated, tail = x.split((rotary_dim, x.shape[-1] - rotary_dim), dim=-1)
    # Transformers repeats frequency half-bands; the NPU expects adjacent pairs.
    cos = cos[..., : rotary_dim // 2].repeat_interleave(2, dim=-1)
    sin = sin[..., : rotary_dim // 2].repeat_interleave(2, dim=-1)
    if cos.shape[0] == 1 and x.shape[0] > 1:
        cos = cos.expand(x.shape[0], -1, -1)
        sin = sin.expand(x.shape[0], -1, -1)
    return _apply_interleaved_rope(rotated, tail, cos.transpose(0, 1), sin.transpose(0, 1), unsqueeze_dim)


def _npu_interleaved(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the shared single-input NPU adapter to both Q/K branches."""
    return (
        _npu_interleaved_single(q, cos, sin, unsqueeze_dim=unsqueeze_dim),
        _npu_interleaved_single(k, cos, sin, unsqueeze_dim=unsqueeze_dim),
    )


def _load_npu_interleaved_single() -> SingleInterleavedRopeFn:
    """Load the single-input NPU rotary adapter on demand."""
    require_symbol(require_package("torch_npu"), "npu_rotary_mul")
    return _npu_interleaved_single


def _load_npu_interleaved() -> InterleavedRopeFn:
    """Load the optional NPU adjacent-pair rotary embedding adapter."""
    require_symbol(require_package("torch_npu"), "npu_rotary_mul")

    def run(
        x: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the selected rotation while preserving the unrotated tail."""
        if not cos.shape[-1]:
            return x, key
        return _npu_interleaved(x, key, cos, sin, unsqueeze_dim=unsqueeze_dim)

    return run


def _load_tile_kernels_rotation() -> Callable:
    """Prepare a packed rotation shared by the one- and two-input contracts."""
    extension = require_package("tile_kernels.transform")
    require_symbol(extension, "apply_rotary")
    kernel = extension.apply_rotary

    def prepare(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int, key: torch.Tensor | None = None,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        if (unsqueeze_dim not in (1, 2) or x.ndim != 4
                or cos.ndim not in (2, 3) or cos.shape != sin.shape):
            raise ValueError("RoPE requires 4-D states, matching-width 2-D/3-D tables and unsqueeze_dim 1 or 2")
        batch, sequence = x.transpose(unsqueeze_dim, 2).shape[:2]
        if key is not None:
            if key.ndim != 4 or key.transpose(unsqueeze_dim, 2).shape[:2] != (batch, sequence):
                raise ValueError("Q/K batch and sequence dimensions must match")
            if key.device != x.device:
                raise ValueError("RoPE query and key must be on the same device")
        rotary_dim = cos.shape[-1]
        if not rotary_dim:
            return lambda tensor: tensor
        if any(t.device != x.device for t in (cos, sin)):
            raise ValueError("RoPE states and frequencies must be on the same device")
        frequency_dtype = torch.promote_types(cos.dtype, sin.dtype)
        cache = torch.cat((cos[..., :rotary_dim // 2].float(), sin[..., :rotary_dim // 2].float()), dim=-1)
        cache = cache.expand(batch, sequence, rotary_dim).reshape(batch * sequence, rotary_dim).contiguous()

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            prefix = tensor.transpose(unsqueeze_dim, 2)[..., :rotary_dim]
            prefix = prefix.to(torch.promote_types(tensor.dtype, frequency_dtype))
            rotated = _TileCachedRope.apply(prefix.flatten(0, 1).contiguous(), cache, None, True, False, 0, kernel)
            rotated = rotated.reshape(prefix.shape).transpose(unsqueeze_dim, 2)
            rotated = rotated.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
            return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)

        return rotate

    return prepare


def _load_tile_kernels_interleaved() -> InterleavedRopeFn:
    """Load TileKernels rotary embedding for interleaved pairs."""
    prepare = _load_tile_kernels_rotation()

    def run(
        x: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use one shared frequency cache to rotate Q and K."""
        rotate = prepare(x, cos, sin, unsqueeze_dim, key)
        return rotate(x), rotate(key)

    return run


def _load_tile_kernels_interleaved_single() -> SingleInterleavedRopeFn:
    prepare = _load_tile_kernels_rotation()

    def run(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, unsqueeze_dim: int = 1,
    ) -> torch.Tensor:
        """Rotate one state tensor into HyperParallel's split-half layout."""
        return prepare(x, cos, sin, unsqueeze_dim)(x)

    return run


def _cache_positions(x, positions, offset):
    """Use the same sequence positions for every batch when no indices are supplied."""
    indices = torch.arange(x.shape[-3], device=x.device) if positions is None else positions.long()
    return (indices + offset).expand(x.shape[:-2])


def _cached_native(query, cache, key=None, positions=None, *, interleaved=False,
                   conjugate=False, sequence_offset=0):
    """Apply cached rotary coefficients using native tensor operations."""
    width = cache.shape[-1]

    def rotate(x: Any) -> Any:
        """Rotate the active prefix while retaining the surrounding tensor layout."""
        indices = _cache_positions(x, positions, sequence_offset)
        frequencies = cache.index_select(0, indices.flatten()).reshape(*indices.shape, 1, width)
        cos, sin = frequencies.chunk(2, -1)
        if conjugate:
            sin = -sin
        prefix = x[..., :width].float()
        first, second = prefix.unflatten(-1, (-1, 2)).unbind(-1) if interleaved else prefix.chunk(2, -1)
        left, right = first * cos - second * sin, second * cos + first * sin
        result = torch.stack((left, right), -1).flatten(-2) if interleaved else torch.cat((left, right), -1)
        return torch.cat((result.to(x.dtype), x[..., width:]), -1)

    return rotate(query), None if key is None else rotate(key)


class _TileCachedRope(torch.autograd.Function):
    """Differentiate the upstream cache API without modifying caller-owned inputs."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Any,
        cache: Any,
        positions: Any,
        interleaved: Any,
        conjugate: Any,
        offset: Any,
        kernel: Any,
    ) -> Any:
        """Execute the selected backend and retain the tensors needed for backward."""
        ctx.save_for_backward(x, cache, positions)
        ctx.interleaved, ctx.conjugate, ctx.offset, ctx.kernel = interleaved, conjugate, offset, kernel
        result = x.clone()
        kernel(result, cache, positions=positions, interleaved=interleaved,
               conjugate=conjugate, seqlen_offset=offset)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: Any) -> Any:
        """Return the input gradients required by the operator contract."""
        x, cache, positions = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty_like(x, memory_format=torch.contiguous_format).copy_(gradient)
            ctx.kernel(grad_x, cache, positions=positions, interleaved=ctx.interleaved,
                       conjugate=not ctx.conjugate, seqlen_offset=ctx.offset)
        grad_cache = None
        if ctx.needs_input_grad[1]:
            if ctx.interleaved:
                first, second = x.float()[..., 0::2], x.float()[..., 1::2]
                left, right = gradient.float()[..., 0::2], gradient.float()[..., 1::2]
            else:
                first, second = x.float().chunk(2, -1)
                left, right = gradient.float().chunk(2, -1)
            cos = (left * first + right * second).sum(-2)
            sin = (right * first - left * second).sum(-2)
            values = torch.cat((cos, -sin if ctx.conjugate else sin), -1).reshape(-1, cache.shape[-1])
            indices = _cache_positions(x, positions, ctx.offset).flatten()
            grad_cache = torch.zeros_like(cache).index_add_(0, indices, values.to(cache.dtype))
        return grad_x, grad_cache, None, None, None, None, None


def _load_tile_kernels_cached() -> CachedRopeFn:
    """Bind the cached TileKernels rotary embedding implementation."""
    kernels = require_package("tile_kernels.transform")
    require_symbol(kernels, "apply_rotary")

    def run(query: Any, cache: Any, key: Any=None, positions: Any=None, *, interleaved: Any=False,
            conjugate: Any=False, sequence_offset: Any=0) -> Any:
        """Pack only the rotated prefix; keep pairing and output order unchanged."""
        width = cache.shape[-1]

        def rotate(x: Any) -> Any:
            """Rotate the active prefix while retaining the surrounding tensor layout."""
            prefix = _TileCachedRope.apply(x[..., :width].contiguous(), cache, positions,
                                          interleaved, conjugate, sequence_offset, kernels.apply_rotary)
            return torch.cat((prefix, x[..., width:]), -1)

        return rotate(query), None if key is None else rotate(key)

    return run


def register_rope(registry: OpRegistry) -> None:
    """Register half, interleaved and partial rotation on compatible devices."""
    registry.register_family("rope", specs=(ROPE, ROPE_INTERLEAVED, ROPE_INTERLEAVED_SINGLE, ROPE_CACHED))
    registry.register_impl(ROPE, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native)
    registry.register_impl(
        ROPE_INTERLEAVED, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_interleaved,
    )
    registry.register_impl(ROPE, name="torch_npu", devices=("npu",), load=_load_npu)
    registry.register_impl(ROPE_INTERLEAVED, name="torch_npu", devices=("npu",), load=_load_npu_interleaved)
    registry.register_impl(
        ROPE_INTERLEAVED_SINGLE, name="native", devices=("cpu", "cuda", "npu"),
        load=lambda: _native_interleaved_single,
    )
    registry.register_impl(
        ROPE_INTERLEAVED_SINGLE, name="torch_npu", devices=("npu",), load=_load_npu_interleaved_single,
    )
    registry.register_impl(
        ROPE_INTERLEAVED, name="tile_kernels", devices=("npu",), load=_load_tile_kernels_interleaved,
    )
    registry.register_impl(
        ROPE_INTERLEAVED_SINGLE, name="tile_kernels", devices=("npu",),
        load=_load_tile_kernels_interleaved_single,
    )
    registry.register_impl(ROPE_CACHED, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _cached_native)
    registry.register_impl(ROPE_CACHED, name="tile_kernels", devices=("npu",), load=_load_tile_kernels_cached)


def apply_rotary(
    query: torch.Tensor, cos_sin_cache: torch.Tensor, key: torch.Tensor | None = None,
    positions: torch.Tensor | None = None, *, interleaved: bool = False,
    conjugate: bool = False, sequence_offset: int = 0,
) -> None:
    """Compatibility in-place inference API; use rope_cached for autograd."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (query, cos_sin_cache, key)):
        raise RuntimeError("apply_rotary is an in-place inference API; use rope_cached for autograd")
    result, key_result = rope_cached(query, cos_sin_cache, key, positions, interleaved=interleaved,
                                     conjugate=conjugate, sequence_offset=sequence_offset)
    query.copy_(result)
    if key is not None:
        key.copy_(key_result)


def rope_cached(
    query: torch.Tensor,
    cache: torch.Tensor,
    key: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    *,
    interleaved: bool = False,
    conjugate: bool = False,
    sequence_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return new tensors in the input layout, retaining any unrotated tail.

    Args:
        query: Query states.
        cache: Two-dimensional FP32 cosine and sine table.
        key: Optional key states.
        positions: Optional indices selecting rows in the frequency cache.
        interleaved: Whether adjacent feature pairs rotate together.
        conjugate: Whether to negate the sine term.
        sequence_offset: Offset added to each frequency cache index.

    Returns:
        Rotated query and optional key, retaining their original layouts.

    Notes:
        The frequency cache contains contiguous cosine and sine halves.
    """
    return _select_for_call(ROPE_CACHED, device=query.device)(
        query, cache, key, positions, interleaved=interleaved, conjugate=conjugate, sequence_offset=sequence_offset,
    )
