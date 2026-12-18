# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Padding-aware MoE load-balancing objective shared by every loss path."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from hyper_parallel.components.losses.aux_loss import token_choice_load_balancing_loss


def combine_aux_loss_mask(
    attention_mask: torch.Tensor | None, token_valid_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Intersect padded-position masking with the batch's real-token mask.

    Args:
        attention_mask: Position mask whose padding entries are zero.
        token_valid_mask: Real-token mask supplied by the batch.

    Returns:
        The mask the auxiliary objective must use, or None when unconstrained.
    """
    if attention_mask is None:
        return token_valid_mask
    if token_valid_mask is None:
        return attention_mask
    return attention_mask.to(dtype=torch.float32) * token_valid_mask.to(
        device=attention_mask.device, dtype=torch.float32)


PACKED_BOUNDARY_FIELDS = (
    "cu_seq_lens", "cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k", "packed_sequence_info",
)


def require_router_validity(
    attention_mask: object, token_valid_mask: object, forward_kwargs: Mapping[str, object],
) -> None:
    """Reject packed batches that enable the router objective without validity.

    Args:
        attention_mask: Padding mask, or a higher-dimensional attention mask.
        token_valid_mask: Real-token mask supplied by the batch.
        forward_kwargs: Forward arguments that may carry packed document boundaries.

    Raises:
        ValueError: When boundaries exist and no per-token validity is available.
    """
    if not any(forward_kwargs.get(name) is not None for name in PACKED_BOUNDARY_FIELDS):
        return
    if _is_token_mask(attention_mask) or _is_token_mask(token_valid_mask):
        return
    raise ValueError(
        "Packed batches may contain padding: pass token_valid_mask so the router "
        "auxiliary loss can exclude it."
    )


def _is_token_mask(candidate: object) -> bool:
    """Return whether a value is a two-dimensional per-token validity mask."""
    return isinstance(candidate, torch.Tensor) and candidate.ndim == 2


def _router_padding_mask(
    attention_mask: torch.Tensor | None, token_valid_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Keep only two-dimensional validity signals the objective can consume.

    The dataloader hands the model a four-dimensional document mask, which
    encodes boundaries rather than padding; the router objective needs one flag
    per token, so such masks are dropped in favour of ``token_valid_mask``.

    Args:
        attention_mask: Padding mask, or a higher-dimensional attention mask.
        token_valid_mask: Real-token mask supplied by the batch.

    Returns:
        A ``[batch, sequence]`` mask, or None when every token counts as valid.
    """
    padding = attention_mask if _is_token_mask(attention_mask) else None
    valid = token_valid_mask if _is_token_mask(token_valid_mask) else None
    return combine_aux_loss_mask(padding, valid)


def load_balancing_aux_loss(
    router_logits: tuple[torch.Tensor, ...], num_experts: int, top_k: int,
    attention_mask: torch.Tensor | None = None, token_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the released load-balancing objective over real tokens only.

    Args:
        router_logits: Per-layer router logits.
        num_experts: Number of routed experts.
        top_k: Experts selected per token.
        attention_mask: Padding mask, or a higher-dimensional attention mask.
        token_valid_mask: Real-token mask supplied by the batch.

    Returns:
        The auxiliary loss, differentiable through the router logits.
    """
    return token_choice_load_balancing_loss(
        router_logits, num_experts, top_k, _router_padding_mask(attention_mask, token_valid_mask),
    )
