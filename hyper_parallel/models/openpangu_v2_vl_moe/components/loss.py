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
"""Model-owned single-device MTP loss for text and multimodal facades."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def compute_mtp_loss(logits: torch.Tensor, labels: torch.Tensor, num_mtp_streams: int,
                     vocab_size: int, loss_function: Callable, mtp_loss_weight: float,
                     target_start: int = 0, target_length: int | None = None,
                     **kwargs: Any) -> torch.Tensor:
    """Combine next-token and auxiliary losses with cumulative supervision masks.

    Args:
        logits: Head-major logits with shape ``[num_mtp_streams * batch, sequence, vocab]``.
        labels: Unshifted labels; ignored when ``shift_labels`` is supplied.
        num_mtp_streams: Main head plus auxiliary prediction heads.
        vocab_size: Vocabulary dimension passed to the HF-compatible loss.
        loss_function: Loss accepting explicit ``shift_labels`` without another shift.
        mtp_loss_weight: Weight multiplying the mean auxiliary loss.
        target_start: Start of a local CP query interval in the global targets.
        target_length: Local query count; None uses the complete target sequence.
        **kwargs: Loss options, including optional already-shifted next-token targets
            from the training data pipeline.

    Returns:
        Main loss plus weighted mean auxiliary loss. Head i predicts i positions
        beyond the next-token target, and ignores positions invalid for any nearer head.
    """
    ignore_index = -100
    next_token_labels = kwargs.pop("shift_labels", None)
    if next_token_labels is None:
        next_token_labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    logits_per_head = logits.chunk(num_mtp_streams, dim=0)
    targets_per_head = []
    prev_valid = None
    for i, head_logits in enumerate(logits_per_head):
        shift_labels = torch.nn.functional.pad(next_token_labels, (0, i), value=ignore_index)[..., i:]
        shift_labels = shift_labels.contiguous()
        if prev_valid is not None:
            # Consistent with pangu: at column t, head i only computes loss where head i-1 is also valid.
            shift_labels = shift_labels.masked_fill(~prev_valid, ignore_index)
        prev_valid = shift_labels != ignore_index
        targets_per_head.append(shift_labels if target_length is None else
                                shift_labels.narrow(-1, target_start, target_length).contiguous())

    def head_loss(head_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Preserve the caller's normalization and already-shifted-label contract."""
        return loss_function(
            logits=head_logits,
            labels=None,
            shift_labels=targets,
            vocab_size=vocab_size,
            **kwargs,
        )

    loss = head_loss(logits_per_head[0], targets_per_head[0])
    if num_mtp_streams > 1:
        aux = torch.stack([
            head_loss(head_logits, targets)
            for head_logits, targets in zip(logits_per_head[1:], targets_per_head[1:])
        ]).mean()
        loss = loss + aux * mtp_loss_weight
    return loss
