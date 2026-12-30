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
"""Defer the dense MTP weight gradient until the shared embedding's main backward."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


@dataclass
class _LookupPair:
    """Local to one training iteration. Never retain an unsharded embedding weight."""

    calls: int = 0
    pending: tuple[torch.Tensor, torch.Tensor] | None = None
    completed: bool = False


class _Lookup(torch.autograd.Function):
    """Run both lookups through the original module boundary and delay just the MTP reduction."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, indices: torch.Tensor, padding_idx: int | None,
                pair: _LookupPair, is_mtp: bool) -> torch.Tensor:
        """Save the token IDs without saving a view of the weight across reshard."""
        ctx.save_for_backward(indices)
        ctx.rows = weight.shape[0]
        ctx.pad = -1 if padding_idx is None else padding_idx
        ctx.pair = pair
        ctx.is_mtp = is_mtp
        return F.embedding(indices, weight, padding_idx)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:
        """Accumulate the two dense reductions in the original dtype and order."""
        pair = ctx.pair
        if pair.calls != 2 or pair.completed:
            raise RuntimeError("Expected one backward for a complete main/MTP lookup pair")
        (indices,) = ctx.saved_tensors
        if ctx.is_mtp:
            if pair.pending is not None:
                raise RuntimeError("Duplicate MTP gradient")
            # Own only these rows even when grad is a view of a larger activation.
            pair.pending = (indices.detach().clone(), grad.detach().clone(memory_format=torch.contiguous_format))
            return None, None, None, None, None
        if pair.pending is None:
            raise RuntimeError("MTP must backpropagate before the main lookup")
        mtp_ids, mtp_grad = pair.pending
        pair.pending = None
        dense = torch.ops.aten.embedding_backward.default
        result = dense(mtp_grad, mtp_ids, ctx.rows, ctx.pad, False, False)
        del mtp_grad, mtp_ids
        result.add_(dense(grad, indices, ctx.rows, ctx.pad, False, False))
        pair.completed = True
        return result, None, None, None, None


class DeferredMTPEmbedding(nn.Embedding):
    """Shared dense embedding for one main lookup followed by one MTP lookup.

    Construct before sharding. Wrap the entire forward and backward of one
    microbatch in defer_mtp_gradient(). Outside that scope use native embedding.
    The MTP lookup must backpropagate first. Overlapping microbatches, replaying
    either lookup during recomputation and higher-order gradients are unsupported.

    Example:
        >>> embedding = DeferredMTPEmbedding(128, 16, padding_idx=0)
        >>> tokens = torch.tensor([[1, 2, 3]])
        >>> with embedding.defer_mtp_gradient():
        ...     hidden = embedding(tokens).square()
        ...     future = embedding(tokens[:, 1:])
        ...     (hidden[:, :-1] * future).sum().backward()
    """

    _pair: _LookupPair | None = None

    @contextmanager
    def defer_mtp_gradient(self) -> Iterator[None]:
        """Reject partial, overlapping or replayed pairs before the optimizer runs."""
        if self._pair is not None:
            raise RuntimeError("Cannot overlap MTP embedding pairs")
        if not self.training or not torch.is_grad_enabled() or not self.weight.requires_grad:
            raise RuntimeError("Deferred MTP requires training with gradients")
        if self.sparse or self.scale_grad_by_freq or self.max_norm is not None:
            raise ValueError("Deferred MTP requires dense embedding without frequency scaling or max_norm")
        pair = _LookupPair()
        self._pair = pair
        try:
            yield
            if not pair.completed:
                raise RuntimeError("Incomplete main/MTP backward")
        finally:
            pair.pending = None
            self._pair = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Keep the main and MTP lookups at their original points in the forward graph."""
        pair = self._pair
        if pair is None:
            return super().forward(input)
        if pair.calls >= 2 or not torch.is_grad_enabled():
            raise RuntimeError("Expected exactly two grad-enabled embedding calls without replay")
        pair.calls += 1
        return _Lookup.apply(self.weight, input, self.padding_idx, pair, pair.calls == 2)
