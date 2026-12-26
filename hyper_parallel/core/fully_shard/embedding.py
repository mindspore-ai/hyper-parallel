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
"""Row-selective communication for an untied, row-sharded input embedding."""

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as functional


@torch.no_grad()
def active_rows_layout(
    ids: torch.Tensor, stride: int, group: Any, capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build identical padded owner row sets with no repeated scatter destinations."""
    size = group.size()
    # Participate even on overflow so peers fail together before the next collective.
    if ids.numel() > capacity:
        padded = ids.new_full((capacity,), -1, dtype=torch.int64)
    else:
        padded = functional.pad(ids.reshape(-1).long(), (0, capacity - ids.numel()))
    all_ids = padded.new_empty(size * capacity)
    dist.all_gather_into_tensor(all_ids, padded, group=group)
    used = sorted(set(all_ids.tolist()))
    if used[0] < 0 or used[-1] >= size * stride:
        raise ValueError("Invalid embedding index or embedding_row_capacity exceeded")
    blocks = [[] for _ in range(size)]
    for index in used:
        blocks[index // stride].append(index % stride)
    width = max(map(len, blocks))
    for block in blocks:
        free = sorted(set(range(width)) - set(block))
        block.extend(free[:width - len(block)])
    local_rows = torch.tensor(blocks, device=ids.device, dtype=torch.int64)
    absolute = local_rows + torch.arange(size, device=ids.device, dtype=torch.int64)[:, None] * stride
    return local_rows[group.rank()], absolute.flatten()


@torch.no_grad()
def active_rows_materialize(shard: torch.Tensor, output: torch.Tensor,
                            layout_ids: tuple[torch.Tensor, torch.Tensor], group: Any) -> None:
    """Gather rows requested anywhere in the batch using the original ownership."""
    local_rows, absolute = layout_ids
    send = shard.index_select(0, local_rows)
    received = send.new_empty((absolute.numel(), shard.shape[1]))
    dist.all_gather_into_tensor(received, send, group=group)
    with torch.autograd._unsafe_preserve_version_counter(output):
        output.index_copy_(0, absolute, received)


class ActiveRowsReduce:
    """Reduce the identical row set in FP32, then restore the full zero-filled shard."""

    def __init__(self, gradient: torch.Tensor, layout_ids: tuple[torch.Tensor, torch.Tensor],
                 scale: Any, op: Any, group: Any) -> None:
        """Launch the asynchronous reduce-scatter of selected rows."""
        self.local_rows, indices = layout_ids
        self.send = gradient.index_select(0, indices).float()
        if scale is not None:
            self.send.mul_(scale)
        self.reduced = self.send.new_empty((self.local_rows.numel(), gradient.size(1)))
        self.output = self.send.new_zeros((gradient.size(0) // group.size(), gradient.size(1)))
        self.work = dist.reduce_scatter_tensor(
            self.reduced, self.send, op=op, group=group, async_op=True,
        )

    def wait(self) -> None:
        """Finish the copy before HP exposes the gradient to clipping and AdamW."""
        self.work.wait()
        self.output.index_copy_(0, self.local_rows, self.reduced)


def enable_row_gather(module: torch.nn.Module, capacity: int) -> None:
    """Install one row lookup per update on an independently sharded embedding."""
    state = getattr(getattr(module, "hsdp_scheduler", None), "hsdp_state", None)
    if (not isinstance(module, torch.nn.Embedding) or state is None or len(state.hsdp_params) != 1
            or state.param_group is not None or module.max_norm is not None
            or module.sparse or module.scale_grad_by_freq):
        raise ValueError("Row gather requires one isolated dense embedding without communication fusion")
    target = state.hsdp_params[0]
    if (target.uses_fsdp_extension or target.hsdp_placement.dim or target.offload_to_cpu
            or target.shard_world_size <= 1 or target.replicate_world_size != 1
            or target.sharded_size[0] * target.shard_world_size != module.num_embeddings
            or target.sharded_param.dtype != torch.bfloat16 or target.apply_grad_on_fp32_main_grad):
        raise ValueError("Row gather requires evenly row-sharded BF16 weights without replication or offload")
    target.embedding_row_capacity = capacity

    def populate(layer: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        if layer.weight is not target.unsharded_param:
            raise RuntimeError("Expected a materialized embedding before lookup")
        if not layer.training or not torch.is_grad_enabled():
            raise RuntimeError("Row gather only supports training with gradients enabled")
        target.populate_active_rows(inputs[0])

    module.register_forward_pre_hook(populate)
