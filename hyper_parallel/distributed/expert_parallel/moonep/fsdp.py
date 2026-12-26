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
"""Reduce MoonEP expert gradients at the FSDP hook."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.fully_shard.hsdp_param import SharedReduceScatter
from hyper_parallel.core.fully_shard.hsdp_utils import apply_gradient_scaling_factor
from hyper_parallel.core.fully_shard.param_group import reduce_scatter_copy_in
from .expert_parameters import local_tensor
from .routing.plan import ExecutionPlan


@dataclass(frozen=True)
class _GradientDelivery:
    """Keep local and replica contributions alive until the FSDP hook."""

    home: tuple[torch.Tensor, torch.Tensor] | None
    replicas: tuple[torch.Tensor, torch.Tensor]
    plan: ExecutionPlan
    ready: Any
    home_dtype: torch.dtype | None = None
    transpose_wire: bool = False


@dataclass(frozen=True)
class _ExpertGradientBucket:
    """The rank-major input for one EFS ReduceScatter."""

    parameters: tuple
    sizes: tuple[int, ...]
    packed: torch.Tensor

    def add_replica_rows(
        self, parameter: Any, contribution: torch.Tensor, send_slots: tuple[int, ...],
    ) -> None:
        """Add replica rows to the matching slices of the packed FP32 gradient."""
        index = self.parameters.index(parameter)
        shape = parameter.padded_sharded_param_size
        dim = parameter.hsdp_placement.dim
        start = sum(self.sizes[:index])
        for rank, target in enumerate(self.packed.narrow(1, start, self.sizes[index]).unbind(0)):
            target = target.view(shape)
            values = contribution.narrow(dim, rank * shape[dim], shape[dim])
            for remote_row, local_row in enumerate(send_slots):
                target[local_row].add_(values[remote_row])


def _can_pack_directly(parameter: Any, gradient: torch.Tensor) -> bool:
    """Check that EFS splits the source into evenly sized physical shards."""
    shape = list(parameter.padded_sharded_param_size)
    shape[parameter.hsdp_placement.dim] *= parameter.shard_world_size
    return gradient.shape == torch.Size(shape)


def supports_direct_exchange(parameters: list, *, expert_axis=False) -> bool:
    """Check restored weights before the forward plan needs the gradient receive splits."""
    if expert_axis and parameters and all(p.hsdp_placement.dim == 0 for p in parameters):
        # The K64 manifest retains the logical ID of every guest. This is
        # required to select the final EFS owner when experts are sharded.
        min_dim = 0
    else:
        min_dim = 1
    return len(parameters) == 2 and all(
        param.shard_world_size == 2 and param.sharded_param.requires_grad
        and param.hsdp_placement.dim >= min_dim and param.reduce_comm_dtype() == torch.float32
        and _can_pack_directly(param, local_tensor(param.unsharded_param))
        for param in parameters
    )


def can_merge_into_bucket(parameters: tuple, *, expert_axis=False) -> bool:
    """Preserve accumulation precision and keep the full expert axis in every shard."""
    if not parameters or parameters[0].shard_world_size <= 1:
        return False
    for parameter in parameters:
        grad = parameter.unsharded_accumulated_grad_data
        if (grad is None or grad.dtype != torch.float32 or parameter.reduce_comm_dtype(grad) != grad.dtype
                or parameter.unsharded_param.grad is not None or (parameter.hsdp_placement.dim <= 0 and not expert_axis)
                or not _can_pack_directly(parameter, local_tensor(grad))):
            return False
    return True


def pack_expert_gradients(parameters: tuple) -> tuple[_ExpertGradientBucket, ...]:
    """Write each parameter shard directly to its contiguous destination when supported."""
    buckets = defaultdict(list)
    for parameter in parameters:
        grad = parameter.unsharded_accumulated_grad_data
        if grad is None:
            grad = parameter.unsharded_grad_data
        if grad is not None:
            buckets[parameter.reduce_comm_dtype(grad)].append((parameter, local_tensor(grad)))

    result = []
    for dtype, entries in buckets.items():
        params, grads = zip(*entries)
        sizes = tuple(parameter.padded_sharded_param_size.numel() for parameter in params)
        world_size = params[0].shard_world_size
        packed = torch.empty((world_size, sum(sizes)), dtype=dtype, device=grads[0].device)
        if all(_can_pack_directly(parameter, grad) for parameter, grad in entries):
            for (parameter, grad), slot in zip(entries, packed.split(sizes, dim=1)):
                shape = parameter.padded_sharded_param_size
                dim = parameter.hsdp_placement.dim
                for rank, target in enumerate(slot.unbind(0)):
                    target.view(shape).copy_(grad.narrow(dim, rank * shape[dim], shape[dim]))
        else:
            reduce_scatter_copy_in(list(params), list(grads), packed, world_size)
        result.append(_ExpertGradientBucket(params, sizes, packed))
    return tuple(result)


def install_expert_gradient_shards(
    state: Any, parameters: tuple, sizes: tuple[int, ...], output: torch.Tensor, work: Any,
    packed: torch.Tensor | None = None,
) -> None:
    """Publish EFS shard views and their shared completion to the FSDP scheduler."""
    divisor = parameters[0].shard_world_size if state.reduce_op_type == dist.ReduceOp.AVG else 1
    completion = SharedReduceScatter(packed, output, work, divisor)
    for parameter, shard in zip(parameters, output.split(sizes)):
        parameter.unsharded_accumulated_grad = None
        parameter.unsharded_param.grad = None
        context = parameter.reduce_scatter_comm_ctx
        context.reduce_scatter_output = shard
        context.shared = completion


def reduce_expert_gradients(state: Any, parameters: tuple, prepared: tuple[_ExpertGradientBucket, ...] = ()) -> tuple:
    """Submit a grouped ReduceScatter per dtype on the native EFS group."""
    if not state.reduce_grads or not parameters or parameters[0].shard_world_size <= 1:
        return ()
    supplied = []
    for bucket in prepared or pack_expert_gradients(parameters):
        params, sizes, packed = bucket.parameters, bucket.sizes, bucket.packed
        group = params[0].mesh_info.shard_process_group
        for parameter, target in zip(params, packed.split(sizes, dim=1)):
            apply_gradient_scaling_factor(target, parameter.gradient_scaling_factor)
        output = packed.new_empty(packed.shape[1])
        work = dist.reduce_scatter_tensor(
            output, packed.view(-1), group=group, op=dist.ReduceOp.SUM, async_op=True,
        )
        # Keep the EFS AVG scale on the consumer stream after the SUM.
        install_expert_gradient_shards(state, params, sizes, output, work, packed)
        supplied.extend(params)
    return tuple(supplied)
