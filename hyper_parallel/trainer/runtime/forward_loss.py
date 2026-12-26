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
"""Validate a common FSDP SUM multiplier before moving it to the scalar objective."""

from typing import Any

import torch
from torch import nn

from hyper_parallel.models.external_state import get_model_external_state


def move_fsdp_scale_to_loss(model: nn.Module, mesh: Any) -> float:
    """Replace one uniform source-layout SUM factor with a backward loss multiplier.

    Args:
        model: Fully materialized and wrapped eager model, before the first step.
        mesh: Trainer mesh defining the loss replica domain.

    Returns:
        The multiplier for the backward scalar. Incompatible models retain their
        original per-unit scaling and receive the identity multiplier.
    """
    replicas = mesh.dp_size * mesh.cp_size * (1 if mesh.loss_parallel else mesh.tp_size)
    if replicas <= 1:
        return 1.0
    factor = 1.0 / replicas
    external = get_model_external_state(model)
    if external is not None and getattr(external, "loss_replica_divisor", None) != replicas:
        return 1.0
    external_ids = set() if external is None else {id(param) for param in external.parameters.values()}
    outstanding = {id(p) for p in model.parameters() if p.requires_grad} - external_ids
    states = {}
    for module in model.modules():
        state = getattr(getattr(module, "hsdp_scheduler", None), "hsdp_state", None)
        if state is None or id(state) in states:
            continue
        params = [p for p in state.hsdp_params if p.sharded_param.requires_grad]
        if not params:
            continue
        targets = [state.param_group] if state.param_group is not None else params
        if state.reduce_op_type != torch.distributed.ReduceOp.SUM or any(
                not isinstance(t.gradient_scaling_factor, float) or t.gradient_scaling_factor != factor
                for t in targets):
            return 1.0
        states[id(state)] = state
        outstanding.difference_update(id(p.sharded_param) for p in params)
    if not states or outstanding:
        return 1.0
    # Validate all units before changing either fused buckets or individual parameters.
    for state in states.values():
        state.set_gradient_scaling_factor(None)
    return factor
