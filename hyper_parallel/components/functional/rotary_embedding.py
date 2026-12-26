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
"""Transformers-compatible rotary position embeddings and legacy single-tensor helpers."""

from __future__ import annotations

import torch

from hyper_parallel.components.ops import rope, rope_interleaved, rope_interleaved_single


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply selected RoPE using the Transformers ``apply_rotary_pos_emb`` contract.

    Args:
        q: Query tensor.
        k: Key tensor.
        cos: Cosine part of the rotary embedding.
        sin: Sine part of the rotary embedding.
        unsqueeze_dim: Dimension used to make ``cos`` and ``sin`` broadcastable
            to ``q`` and ``k``.

    Returns:
        Rotated query and key tensors with the same shapes as the inputs.

    Raises:
        ValueError: If the frequency dimensions differ, are odd, or exceed
            the Q/K head dimensions.
    """
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return rope(q, cos, sin), rope(k, cos, sin)


def apply_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply selected RoPE using Transformers' interleaved RoPE contract.

    Args:
        q: Interleaved-pair query tensor.
        k: Interleaved-pair key tensor.
        cos: Transformers ``cat(freqs, freqs)`` cosine tensor.
        sin: Sine tensor with the same shape and dtype as ``cos``.
        position_ids: Accepted for Transformers API compatibility.
        unsqueeze_dim: Dimension used to make ``cos`` and ``sin`` broadcastable
            to ``q`` and ``k``.

    Returns:
        Rotated query and key tensors with the same shapes as the inputs.

    Raises:
        ValueError: If ``unsqueeze_dim`` or the rotary dimension is unsupported
            by the NPU interleave kernel.
    """
    del position_ids
    return rope_interleaved(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def apply_rotary_pos_emb_bsnd(
    tensor: torch.Tensor,
    positions: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    interleaved: bool = False,
) -> torch.Tensor:
    """Rotate one BSND tensor, preserving its tail and canonical output layout.

    Interleaved input pairs become split real/imaginary half-bands. Half-layout
    inputs retain their layout. Frequencies are rounded to the input dtype before
    rotation; a missing position pair leaves the tensor unchanged.

    Args:
        tensor: States [batch, sequence, heads, hidden].
        positions: Cosine/sine tables [sequence, rotary_dim] or [batch, sequence, rotary_dim].
        interleaved: Whether the input prefix stores adjacent real/imaginary pairs.

    Returns:
        Rotated states with the input shape and untouched nonrotary tail.
    """
    if positions is None:
        return tensor
    cos, sin = (part.to(tensor.dtype) for part in positions)
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    if interleaved:
        return rope_interleaved_single(tensor, cos, sin, unsqueeze_dim=2)
    return rope(tensor, cos.unsqueeze(2), sin.unsqueeze(2))


def apply_rotary_pos_emb_single(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_interleaved: bool = False,
    use_fused_rotary_pos_emb: bool = False,
) -> torch.Tensor:
    """Rotate one tensor, retaining the legacy adjacent-pair output convention.

    Args:
        t: States with head features on the final axis, typically [S, B, N, D].
        cos: Frequencies broadcastable after inserting missing head axes.
        sin: Sines with the same layout as cos.
        rotary_interleaved: Rotate adjacent pairs instead of split half-bands.
        use_fused_rotary_pos_emb: Historical hint; execution follows ops configuration.

    Returns:
        States in the original layout and dtype, with the nonrotary tail unchanged.
    """
    del use_fused_rotary_pos_emb
    cos, sin = cos.to(t.dtype), sin.to(t.dtype)
    while cos.ndim < t.ndim:
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    if not rotary_interleaved:
        return rope(t, cos, sin)
    width = cos.shape[-1]
    if width != sin.shape[-1] or width % 2 or width > t.shape[-1]:
        raise ValueError("RoPE requires matching, even frequency dimensions within the input head dimension")
    # The legacy API keeps adjacent output pairs and accepts per-component tables.
    # Convert both states and tables so the half-layout primitive preserves that contract.
    prefix = t[..., :width].unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2) if width else t[..., :0]
    if width:
        cos, sin = (part.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2) for part in (cos, sin))
    rotated = rope(prefix, cos, sin)
    if width:
        rotated = rotated.unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2)
    return torch.cat((rotated, t[..., width:]), dim=-1)


def apply_rotary_pos_emb_single_freqs(
    t: torch.Tensor,
    freqs: torch.Tensor,
    rotary_interleaved: bool = False,
) -> torch.Tensor:
    """Apply rotary embeddings from raw frequency values.

    Args:
        t: Input tensor to rotate.
        freqs: Frequency tensor whose last dimension is the rotary
            dimension. ``cos(freqs)`` and ``sin(freqs)`` are used
            internally.
        rotary_interleaved: If ``True``, use interleaved rotary mode;
            otherwise use half rotary mode.

    Returns:
        A tensor with the same shape as ``t``. If ``freqs.shape[-1]`` is
        smaller than ``t.shape[-1]``, the remaining dimensions of ``t``
        are passed through unchanged and concatenated back.
    """
    return apply_rotary_pos_emb_single(t, torch.cos(freqs), torch.sin(freqs), rotary_interleaved)
