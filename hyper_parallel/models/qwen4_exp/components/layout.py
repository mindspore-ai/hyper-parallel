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
"""Model-owned contracts for QSA, PLE and replicated vision attention."""

from __future__ import annotations

from typing import Any

from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.module_binding import (
    NativeParallelBindingRequest,
    ParallelModuleSpec,
)
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


def shared_expert_layout(cp_size: int, sequence_parallel: bool = False) -> ModuleShardingSpec:
    """Split the shared SwiGLU width and reduce before the scalar gate and routed-expert addition.

    Args:
        sequence_parallel: Whether the expert receives a sequence shard on TP.
        cp_size: Context parallel degree. HF flattens batch and sequence before entering the expert.
    """
    tokens = {"cp": Shard(0)} if cp_size > 1 else {}
    local = {"tp": Shard(0) if sequence_parallel else Replicate(), **tokens}
    return ModuleShardingSpec(
        params={
            "gate_proj.weight": {"tp": Shard(0)},
            "up_proj.weight": {"tp": Shard(0)},
            "down_proj.weight": {"tp": Shard(1)},
        },
        in_src={"x": local},
        in_dst={"x": {"tp": Replicate(), **tokens}},
        out_src={"output": {"tp": Partial(), **tokens}},
        out_dst={"output": local},
    )


def sequence_layout(*, module: Any, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Keep weights replicated and describe contiguous sequence ownership.

    Args:
        module: Module whose execution or layout is being configured.
        module_fqn: Module fqn used by this operation.
        member: Member used by this operation.
        context: Model construction or numerical-validation context.
    """
    del member
    replicated = {axis: Replicate() for axis in context.axis_sizes if axis in ("tp", "cp")}
    local = dict(replicated)
    if context.axis_sizes["cp"] > 1 and not module_fqn.startswith("model.visual."):
        local["cp"] = Shard(1)
    if context.sequence_parallel and context.axis_sizes["tp"] > 1 and not module_fqn.startswith("model.visual."):
        local["tp"] = Shard(1)
    params = {name: dict(replicated) for name, _ in module.named_parameters()}
    inputs = {"hidden_states": local}
    outputs = {"output": local}
    return ModuleShardingSpec(
        params=params,
        in_src=inputs,
        in_dst=inputs,
        out_src=outputs,
        out_dst=outputs,
        out_names=["output", "attention_weights"] if hasattr(module, "indexer") else None,
    )


def validate_sequence_layout(*, module: Any, sharding: ModuleShardingSpec, context: Any) -> None:
    """Reject parameter sharding that the gather-based component does not implement.

    Args:
        module: Module whose execution or layout is being configured.
        sharding: Declared parameter and activation layouts.
        context: Model construction or numerical-validation context.
    """
    del module, context
    for axes in sharding.params.values():
        if any(not isinstance(placement, Replicate) for placement in axes.values()):
            raise ValueError("Qwen4 QSA, PLE and vision attention require replicated parameters")


def native_parallel(*, model: Any, context: Any) -> tuple[NativeParallelBindingRequest, ...]:
    """Declare existing class forwards to the planner without injecting computation.

    Args:
        model: Final constructed training model.
        context: Model construction or numerical-validation context.
    """
    requests = []
    for name, _ in model.named_modules():
        if name.endswith((".self_attn", ".ple")):
            kind = "cp" if context.axis_sizes["cp"] > 1 else "none"
            protocol = ParallelModuleSpec(
                "qwen4.sequence_history",
                kind,
                {"gather_history": ("hidden_states",)},
                validate=validate_sequence_layout,
            )
        elif name.startswith("model.visual.blocks.") and name.endswith(".attn"):
            protocol = ParallelModuleSpec("qwen4.replicated_vision", validate=validate_sequence_layout)
        else:
            continue
        requests.append(NativeParallelBindingRequest((name,), protocol, sequence_layout))
    return tuple(requests)
