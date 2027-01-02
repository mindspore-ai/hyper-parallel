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
from functools import partial
from importlib import import_module
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import KPoolIndexer
from hyper_parallel.components.modules.module_family import FamilyShardingContext, collect_family_modules
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.encoder_parallel.attention import encoder_attention_checkpoint_contexts
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.registry import register_custom_model

__all__ = ["MODEL_SPEC", "model_sharding", "configure_activation_checkpointing"]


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


def _mask_padding_gradient(module: nn.Embedding) -> None:
    """Apply padding semantics on global IDs outside the planner's local embedding call."""
    padding = module.padding_idx
    module.padding_idx = None

    def mask_gradient(embedding: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> Tensor:
        """Detach only embeddings whose global token ID matches the padding ID.

        Args:
            embedding: Embedding layer calling this hook.
            args: Inputs containing the original token IDs.
            output: Embeddings after the TP reduction.
        """
        del embedding
        return output.where(args[0].ne(padding).unsqueeze(-1), output.detach())

    module.register_forward_hook(mask_gradient)


def _collect_tp_parameters(model: nn.Module, context: FamilyShardingContext, owned: set[int]) -> None:
    """Validate TP and record parameters managed by the standard TP templates."""
    config = getattr(model.config, "text_config", model.config)
    if context.loss_parallel:
        raise ValueError("GLM TP requires loss_parallel=false")
    if config.vocab_size % context.axis_sizes["tp"]:
        raise ValueError("GLM vocabulary size must be divisible by TP")
    for name, module in model.named_modules():
        if name.endswith(".embed_tokens") and module.padding_idx is not None:
            _mask_padding_gradient(module)
        if _uses_standard_tp(name, module):
            owned.update(id(parameter) for parameter in module.parameters())


def model_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Reuse dense TP templates and delegate expert layouts to their family.

    Args:
        model: Final model after component selection.
        context: Parallel axes supplied by the layout planner.
    """
    config = getattr(model.config, "text_config", model.config)
    _validate_model_parallelism(config, context.axis_sizes)
    boundaries = collect_family_modules(model)
    if context.axis_sizes.get("cp", 1) > 1 and "linear_attention" in getattr(config, "layer_types", ()):
        if not any(boundary.info.resolved.family.name == "glm5_next_kda" for boundary in boundaries):
            raise ValueError("GLM CP requires the common KDA module")
    ep = context.axis_sizes.get("ep", 1)
    if ep > 1:
        _validate_expert_ownership(model, boundaries, ep)
    owned = {id(parameter) for boundary in boundaries
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    if context.axis_sizes.get("tp", 1) > 1:
        _collect_tp_parameters(model, context, owned)
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    layouts = _replica_layouts(params, context.axis_sizes.get("tp", 1) > 1)
    if context.sequence_parallel and context.axis_sizes.get("tp", 1) > 1:
        layouts.update(_sequence_layouts(context.axis_sizes.get("cp", 1)))
    return layouts


def _sequence_layouts(cp_size: int) -> dict[str, ModuleShardingSpec]:
    """Keep the CP row intact for HF image insertion and partition only the fused decoder inputs."""
    row = {"tp": Replicate(), "cp": Shard(1) if cp_size > 1 else Replicate()}
    local = dict(row, tp=Shard(1))
    return {
        "model.language_model.embed_tokens": ModuleShardingSpec(
            params={"weight": {"tp": Shard(0)}}, in_src={"input": row}, in_dst={"input": row},
            out_src={"output": dict(row, tp=Partial())}, out_dst={"output": row}, is_boundary=True,
        ),
        "model.language_model.sequence_input": ModuleShardingSpec(
            params={}, in_src={"input": row}, in_dst={"input": local},
            out_src={"output": local}, out_dst={"output": local}, is_boundary=True,
        ),
    }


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
    """Preserve discrete indexer routes and the vision attention context during replay.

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
    for name, blocks in model.named_modules():
        if not name.endswith("visual.blocks"):
            continue
        for block in blocks.children():
            if isinstance(block, CheckpointWrapper) and block.checkpoint_kwargs.get("context_fn") is None:
                # All Encoder-CP ranks must replay the same collectives for this microbatch.
                block.checkpoint_kwargs.update(context_fn=encoder_attention_checkpoint_contexts, early_stop=False)


def _encoder_parallel() -> EncoderParallelAdapterSpec:
    """Load optional Transformers vision classes only when the encoder is requested."""
    return import_module(".components.encoder_parallel", __package__).get_encoder_parallel_spec()


MODEL_SPEC = ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="Glm5NextForConditionalGeneration",
    model_type="glm5_next",
    lego=partial(bind_routed_vision, module_paths=("model.visual",)),
    encoder_parallel=_encoder_parallel,
    sharding=model_sharding,
    activation_checkpointing=configure_activation_checkpointing,
)
register_custom_model(
    MODEL_SPEC.architecture,
    f"{__package__}.modeling_glm5_next",
    MODEL_SPEC.architecture,
)
