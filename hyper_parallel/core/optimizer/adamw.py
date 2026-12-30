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
"""Adamw optimizer."""

from itertools import groupby
from typing import List, Optional

import torch

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.fully_shard.param_group import HSDPParamGroup


def adamw(
        params: List[torch.Tensor],
        grads: List[torch.Tensor],
        exp_avgs: List[torch.Tensor],
        exp_avg_sqs: List[torch.Tensor],
        max_exp_avg_sqs: List[torch.Tensor],
        step: int,
        *,
        amsgrad: bool,
        beta1: float,
        beta2: float,
        lr: float,
        weight_decay: float,
        eps: float,
        maximize: bool
) -> None:
    r"""Functional API that performs AdamW algorithm computation.
    See :class:`~torch.optim.AdamW` for details.
    """
    step_tensor = torch.tensor(step, dtype=torch.float32, device=params[0].device)
    state_steps = [step_tensor] * len(params)

    torch._fused_adamw_(  # pylint: disable=protected-access
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs if amsgrad else [],
        state_steps,
        amsgrad=amsgrad,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        maximize=maximize
    )


class AdamW(torch.optim.Optimizer):
    """AdamW optimizer implementation."""

    def __init__(
            self,
            params,
            lr=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
            amsgrad=False,
            maximize=False
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "amsgrad": amsgrad,
            "maximize": maximize
        }
        super().__init__(params, defaults)
        self.coalesced_groups = ()

    def __setstate__(self, state):
        """Set optimizer state."""
        super().__setstate__(state)
        if not hasattr(self, "coalesced_groups"):
            self.coalesced_groups = ()
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('maximize', False)

    def __str__(self):
        return super().__repr__()

    __repr__ = __str__

    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []

            amsgrad = group['amsgrad']
            beta1, beta2 = group['betas']
            group['step'] = (group.get('step') or 0) + 1

            current_rank_params = group['params']
            for p in current_rank_params:
                if p.grad is None:
                    continue

                if p.grad.data.is_sparse:
                    raise RuntimeError('AdamW does not support sparse gradients')

                state = self.state[p]

                if len(state) == 0:
                    state['exp_avg'] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                    if amsgrad:
                        state['max_exp_avg_sq'] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)

                params_with_grad.append(p)
                grads.append(p.grad)
                exp_avgs.append(state['exp_avg'])
                exp_avg_sqs.append(state['exp_avg_sq'])

                if amsgrad:
                    max_exp_avg_sqs.append(state['max_exp_avg_sq'])

            if params_with_grad:
                if self.coalesced_groups and not amsgrad:
                    params_with_grad, grads, exp_avgs, exp_avg_sqs = _coalesce_updates(
                        self.coalesced_groups, params_with_grad, grads, exp_avgs, exp_avg_sqs,
                    )
                adamw(
                    params_with_grad,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    max_exp_avg_sqs,
                    group['step'],
                    amsgrad=amsgrad,
                    beta1=beta1,
                    beta2=beta2,
                    lr=group['lr'],
                    weight_decay=group['weight_decay'],
                    eps=group['eps'],
                    maximize=group['maximize']
                )

        return loss


def _local(tensor):
    return tensor._local_tensor if isinstance(tensor, DTensor) else tensor


def _adjacent_view(tensors: list[torch.Tensor]) -> Optional[torch.Tensor]:
    """Check live storage on each update, including after a checkpoint restore."""
    first = tensors[0]
    start = first.storage_offset()
    offset = start
    storage = first.untyped_storage()
    for tensor in tensors:
        if (tensor.untyped_storage() is not storage or tensor.storage_offset() != offset
                or tensor.dtype != first.dtype or not tensor.is_contiguous() or not tensor.numel()):
            return None
        offset += tensor.numel()
    return first.as_strided((offset - start,), (1,), start)


def _pack_moments(tensors):
    flat = _adjacent_view(tensors)
    if flat is not None:
        return flat
    flat = torch.cat([tensor.view(-1) for tensor in tensors])
    for tensor, block in zip(tensors, flat.split([tensor.numel() for tensor in tensors]), strict=True):
        tensor.set_(block.view_as(tensor))
    return flat


def _coalesce_updates(groups, weights, gradients, first, second):
    """Combine adjacent leaves within this optimizer group, keeping missing gradients untouched."""
    indices = {id(param): index for index, param in enumerate(weights)}
    columns = tuple([_local(tensor) for tensor in column] for column in (weights, gradients, first, second))
    used = set()
    packed = []
    for params in groups:
        if not all(id(param) in indices for param in params):
            continue
        ids = [indices[id(param)] for param in params]
        leaves = [[column[i] for i in ids] for column in columns]
        weight = _adjacent_view(leaves[0])
        grad = _adjacent_view(leaves[1])
        if (weight is None or grad is None or weight.numel() != grad.numel()
                or weight.device != grad.device or weight.dtype != grad.dtype):
            continue
        if any(t.device != weight.device or t.dtype != weight.dtype or not t.is_contiguous()
               or t.shape != w.shape for tensors in leaves[2:] for t, w in zip(tensors, leaves[0], strict=True)):
            continue
        packed.append((weight, grad, _pack_moments(leaves[2]), _pack_moments(leaves[3])))
        used.update(ids)
    return tuple([t for i, t in enumerate(column) if i not in used] + [line[j] for line in packed]
                 for j, column in enumerate(columns))


def configure_coalesced_adamw(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Order fully sharded leaves by AdamW group before zero-copy buffers are allocated."""
    leaves = getattr(optimizer, "chained_optimizers", [optimizer])
    if len(leaves) != 1 or not isinstance(leaves[0], AdamW):
        raise ValueError("Coalescing requires a single HyperParallel AdamW optimizer")
    adam = leaves[0]
    owners = {id(p): i for i, group in enumerate(adam.param_groups) for p in group["params"]}
    packed = []
    for module in model.modules():
        state = getattr(getattr(module, "hsdp_scheduler", None), "hsdp_state", None)
        for param in getattr(state, "hsdp_params", ()):
            param._parameter_hook_migrator.check_local_hooks = True
        group = getattr(state, "param_group", None)
        if not isinstance(group, HSDPParamGroup) or not group.enable_zero_copy:
            continue
        if group.all_gather_buckets or group.reduce_scatter_buckets:
            raise RuntimeError("Configure AdamW before materializing FSDP buffers")
        if any(id(p.sharded_param) not in owners or p.get_source_replicate_process_group() is not None
               or p.apply_grad_on_fp32_main_grad or p.offload_to_cpu or p.uses_fsdp_extension
               or p.sharded_param.dtype != torch.bfloat16 for p in group.hsdp_params):
            continue

        def key(param):
            partial = (param.sharded_size != param.padded_sharded_param_size
                       or param._orig_size[0] % param.shard_world_size != 0)
            return owners[id(param.sharded_param)], partial

        group.coalesce_grad_casts = True
        group.hsdp_params = sorted(group.hsdp_params, key=key)
        for (_, partial), batch in groupby(group.hsdp_params, key=key):
            members = tuple(p.sharded_param for p in batch)
            if not partial and len(members) > 1:
                packed.append(members)
    adam.coalesced_groups = tuple(packed)
