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
"""Network patch for vocab-parallel cross-entropy value dependencies."""

from typing import Any

import torch


class _TPCrossEntropyReplay:
    """TP cross-entropy replay installed for the rest of the dry-run process."""

    def __init__(self, valid_token_count: int, target_tokens_per_rank: tuple[int, ...]) -> None:
        """Store CPU-derived token ownership observed on the real batch."""
        self.update(valid_token_count, target_tokens_per_rank)

    def update(self, valid_token_count: int, target_tokens_per_rank: tuple[int, ...]) -> None:
        """Replace token ownership with values derived from the next real batch."""
        if valid_token_count < 0 or sum(target_tokens_per_rank) != valid_token_count:
            raise ValueError("CPU-derived TP target counts must be non-negative and sum to the valid count")
        self._valid_count = int(valid_token_count)
        self._owned = tuple(target_tokens_per_rank)

    def _local_count(self, target_count: int, tp_size: int, tp_rank: int) -> tuple[int, int]:
        """Return CPU-derived valid and local-owned target counts."""
        if len(self._owned) != tp_size or not 0 <= tp_rank < tp_size:
            raise ValueError(
                f"CPU-derived TP target counts contain {len(self._owned)} ranks, expected {tp_size}"
            )
        if self._valid_count > target_count:
            raise ValueError(
                f"CPU-derived valid token count {self._valid_count} exceeds "
                f"FakeTensor target size {target_count}"
            )
        return self._valid_count, self._owned[tp_rank]

    def install(self) -> "_TPCrossEntropyReplay":
        """Patch the distributed cross-entropy autograd Function."""
        # Lazy import avoids pulling optional transformers dependencies via losses/__init__.
        from hyper_parallel.components.losses import (  # pylint: disable=import-outside-toplevel
            _vocab_parallel_cross_entropy as loss_parallel_ops,
        )

        replay = self

        class DryRunDistributedCrossEntropyFunction(torch.autograd.Function):
            """CE Function preserving tensor lifetimes without inspecting labels."""

            @staticmethod
            def forward(
                    ctx: Any,
                    input_local: Any,
                    target: Any,
                    weight: Any,
                    ignore_index: int,
                    reduction: str,
                    vocab_size: int,
                    mesh: Any,
                    mesh_dim: int,
            ) -> Any:
                """Run distributed log-softmax and allocate local NLL state."""
                del weight, ignore_index, vocab_size
                tp_size = int(mesh.size(mesh_dim))
                tp_rank = int(mesh.get_local_rank(mesh_dim))
                valid_count, local_count = replay._local_count(  # pylint: disable=protected-access
                    int(target.numel()), tp_size, tp_rank,
                )
                log_probs = loss_parallel_ops.distributed_log_softmax(
                    input_local, dim=-1, mesh=mesh, mesh_dim=mesh_dim,
                )
                selected = torch.empty((local_count,), dtype=log_probs.dtype, device=log_probs.device)
                anchor = log_probs.sum() * 0.0 + selected.sum() * 0.0
                ctx.save_for_backward(log_probs)
                ctx.reduction = reduction
                ctx.valid_count = valid_count
                ctx.local_count = local_count
                if reduction == "none":
                    return torch.empty_like(target, dtype=log_probs.dtype) + anchor
                total = loss_parallel_ops._differentiable_all_reduce(  # pylint: disable=protected-access
                    anchor, op="sum", group=mesh.get_group(mesh_dim),
                )
                return total / max(valid_count, 1) if reduction == "mean" else total

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
                """Retain local softmax-gradient allocations without label indexing."""
                (log_probs,) = ctx.saved_tensors
                if ctx.reduction == "none":
                    grad_scale = grad_output.reshape(-1, 1)
                elif ctx.reduction == "mean":
                    grad_scale = grad_output / max(ctx.valid_count, 1)
                else:
                    grad_scale = grad_output
                selected_grad = torch.empty(
                    (ctx.local_count,), dtype=log_probs.dtype, device=log_probs.device,
                )
                grad_input = log_probs.exp() * grad_scale + selected_grad.sum() * 0.0
                return grad_input, None, None, None, None, None, None, None

        loss_parallel_ops.DistributedCrossEntropyFunction = DryRunDistributedCrossEntropyFunction
        return self


def install_tp_cross_entropy_replay(
        valid_token_count: int,
        target_tokens_per_rank: tuple[int, ...],
) -> _TPCrossEntropyReplay:
    """Patch TP cross-entropy with CPU-derived token ownership.

    Args:
        valid_token_count: Valid label count observed on the real CPU batch.
        target_tokens_per_rank: Per-TP-rank owned label counts for that batch.

    Returns:
        The installed replay controller whose counts can be refreshed per batch.
    """
    return _TPCrossEntropyReplay(valid_token_count, target_tokens_per_rank).install()


__all__ = [
    "_TPCrossEntropyReplay",
    "install_tp_cross_entropy_replay",
]
