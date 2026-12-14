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
"""Glm5Next source boundaries and pooled sparse attention defaults."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import KPoolIndexer
from hyper_parallel.components.modules.module_family import FamilyShardingContext, collect_family_modules
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model

from . import TRAINING_ARCHITECTURE
from .components.linear_attention import GlmKimiDeltaAttention

__all__ = ["GlmKimiDeltaAttention", "MODEL_SPEC", "model_sharding", "configure_activation_checkpointing"]


def _uses_standard_tp(name: str, module: nn.Module) -> bool:
    """Keep non-text and fused expert layouts outside the dense TP templates."""
    if "visual" in name.split("."):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("embed_tokens", "lm_head"):
        return True
    return leaf == "mlp" and all(hasattr(module, field) for field in ("gate_proj", "up_proj", "down_proj"))


def _validate_model_parallelism(config: Any, axis_sizes: Mapping[str, int]) -> None:
    """Reject whole-model features that attention replacement cannot supply."""
    if axis_sizes.get("pp", 1) != 1:
        raise ValueError("Pooled sparse training requires PP=1")
    recurrent = "linear_attention" in getattr(config, "layer_types", ())
    if recurrent and axis_sizes.get("tp", 1) > 1:
        raise ValueError("Mixed GLM KDA currently requires TP=1")
    if recurrent and axis_sizes.get("cp", 1) > 1 and getattr(config, "linear_attention_backend", None) is None:
        raise ValueError("GLM CP requires an explicit linear_attention_backend and the common KDA member")
    if axis_sizes.get("cp", 1) > 1 and getattr(config, "output_router_logits", False):
        raise ValueError("Sparse CP has not integrated global MoE load-balancing statistics")


def _validate_expert_ownership(model: nn.Module, boundaries: tuple, ep: int) -> None:
    """Require EP ownership for all routed experts, including the optional MTP layer."""
    experts = [module for name, module in model.named_modules() if name.endswith(".mlp.experts")]
    partitioned = {id(boundary.module) for boundary in boundaries
                   if boundary.info.resolved.family.parallel_axis == "ep"
                   and boundary.info.resolved.axis_sizes["ep"] == ep}
    if not experts or any(id(module) not in partitioned for module in experts):
        raise ValueError("GLM EP requires GroupedExperts on every routed expert layer")


def model_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Reuse dense TP templates and delegate expert layouts to their family.

    Args:
        model: Final model after component selection.
        context: Parallel axes supplied by the layout planner.
    """
    config = getattr(model.config, "text_config", model.config)
    _validate_model_parallelism(config, context.axis_sizes)
    boundaries = collect_family_modules(model)
    ep = context.axis_sizes.get("ep", 1)
    if ep > 1:
        _validate_expert_ownership(model, boundaries, ep)
    owned = {id(parameter) for boundary in boundaries
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    if context.axis_sizes.get("tp", 1) > 1:
        for name, module in model.named_modules():
            if _uses_standard_tp(name, module):
                owned.update(id(parameter) for parameter in module.parameters())
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    return _replica_layouts(params, context.axis_sizes.get("tp", 1) > 1)


def _replica_layouts(params: dict, tensor_parallel: bool) -> dict[str, ModuleShardingSpec]:
    """Separate retained replicas from the standard TP template boundaries."""
    if not tensor_parallel:
        return {"": ModuleShardingSpec(params=params, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)}
    # A root-owned layout must cover its whole subtree. Give only retained replica
    # leaves an owner, so the existing planner can own embedding/MLP/LM-head boundaries.
    leaves = {}
    for name, placements in params.items():
        parent, _, leaf = name.rpartition(".")
        leaves.setdefault(parent, {})[leaf] = placements
    return {name: ModuleShardingSpec(params=values, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)
            for name, values in leaves.items()}


def configure_activation_checkpointing(model: nn.Module) -> None:
    """Retain only discrete indexer routes inside actual checkpointed subtrees.

    Args:
        model: Model with checkpoint wrappers installed.
    """
    def configure(module: nn.Module, checkpointed: bool = False) -> None:
        """Skip excluded branches and configure indexers inside checkpointed layers.

        Args:
            module: Current subtree root.
            checkpointed: Whether a parent is checkpointed.
        """
        if isinstance(module, CheckpointExcludeWrapper):
            return
        checkpointed = checkpointed or isinstance(module, CheckpointWrapper)
        if checkpointed and isinstance(module, KPoolIndexer):
            module.enable_selection_exclude()
        for child in module.children():
            configure(child, checkpointed)

    configure(model)


MODEL_SPEC = ModelAdapterSpec(
    architecture=TRAINING_ARCHITECTURE, model_type="glm5_next",
    sharding=model_sharding,
    activation_checkpointing=configure_activation_checkpointing,
)
register_custom_model(
    TRAINING_ARCHITECTURE, "hyper_parallel.models.glm5_next.modeling_glm5_next",
    TRAINING_ARCHITECTURE,
)
