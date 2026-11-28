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
"""Explicit contiguous sequence transport shared by Qwen4 components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor

from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.mesh import LogicalDeviceMesh


def sequence_context(context: Mapping[str, Any] | None) -> CPContext | None:
    """Borrow the job's CP mesh; single-rank construction needs no process group.

    Args:
        context: Model construction or numerical-validation context.
    """
    if context is None or context.get("cp_size", 1) == 1:
        return None
    mesh = context.get("mesh")
    if mesh is None or getattr(mesh, "device_mesh", None) is None:
        raise ValueError("Qwen4 CP construction requires the job's initialized mesh")
    if isinstance(mesh.device_mesh, LogicalDeviceMesh):
        return None  # Offline planning builds topology without process groups.
    return CPContext(mesh.device_mesh["cp"])


def local_slice(value: Tensor, context: CPContext) -> Tensor:
    """Slice a globally ordered sequence at this rank's contiguous interval.

    Args:
        value: Tensor whose sequence dimension is partitioned.
        context: Model construction or numerical-validation context.
    """
    if value.shape[1] % context.size:
        raise ValueError("Qwen4 requires sequence length divisible by CP size")
    partition = context.partition(value.shape[1] // context.size)
    return value.narrow(1, partition.offset, partition.lengths[partition.rank]).contiguous()


def gather_optional_outputs(outputs: Any, context: CPContext | None) -> None:
    """Restore HF diagnostic output ordering before router auxiliary loss.

    Args:
        outputs: Structured model outputs to gather into global sequence order.
        context: Model construction or numerical-validation context.
    """
    if context is None:
        return
    batch, tokens = outputs.last_hidden_state.shape[:2]
    if outputs.router_logits is not None:
        outputs.router_logits = tuple(
            context.gather_sequence(logits.reshape(batch, -1, logits.shape[-1]))[0].flatten(0, 1)
            for logits in outputs.router_logits
        )
    if outputs.hidden_states is not None:
        outputs.hidden_states = tuple(
            context.gather_sequence(states)[0] if states is not None and states.shape[1] != tokens else states
            for states in outputs.hidden_states
        )
    if outputs.attentions is not None:
        outputs.attentions = tuple(
            context.gather_sequence(weights, dim=-2)[0] if weights is not None else None
            for weights in outputs.attentions
        )
