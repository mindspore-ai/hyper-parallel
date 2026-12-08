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
"""Qwen4-MoE model identities and model-owned parallel contracts."""

from torch import nn

from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.recipe_spec import CP, EP, TP, ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_model_adapter


_PLE_EMBEDDING_SUFFIX = ".ple.ple_embedding.ngram_embedding"
_COLWISE_GATHER_SUFFIXES = (
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
    ".linear_attn.out_proj",
    ".self_attn.indexer.index_qk_proj",
)
_ROWWISE_SPLIT_SUFFIX = ".input_mix_weight_down"
_REPLICATED_LEAF_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".ple.key_proj",
    ".ple.value_proj",
    ".ple.conv1d",
    ".attn_hyper_connection.input_mix_weight_up",
    ".attn_hyper_connection.block_inject_weight",
    ".mlp_hyper_connection.input_mix_weight_up",
    ".mlp_hyper_connection.block_inject_weight",
    ".hyper_connection_mixer.input_mix_weight_up",
)
_RECURRENT_PARAMS = ("A_log", "dt_bias", "conv1d.weight", "norm.weight")


def _replicated_parameters(names) -> ModuleShardingSpec:
    return ModuleShardingSpec(
        params={name: {TP: Replicate()} for name in names},
        in_src={}, in_dst={}, is_boundary=False,
    )


def _build_sharding_layouts(*, model: nn.Module, context):
    """Declare Qwen4-specific layouts and let the planner derive standard layers."""
    use_tp = context.axis_sizes.get(TP, 1) > 1
    use_ep = context.axis_sizes.get(EP, 1) > 1
    layouts = {}
    found_ple = False
    for fqn, module in model.named_modules():
        if fqn == "model.visual":
            # The native vision stack keeps its activations local to each text TP rank.
            layouts[fqn] = _replicated_parameters(name for name, _ in module.named_parameters())
            continue
        if fqn.startswith("model.visual."):
            continue

        is_ple = fqn.endswith(_PLE_EMBEDDING_SUFFIX)
        if is_ple or fqn.endswith(_COLWISE_GATHER_SUFFIXES):
            if is_ple:
                if not isinstance(module, nn.Embedding):
                    raise TypeError(f"Qwen4 PLE target {fqn!r} must be torch.nn.Embedding")
                found_ple = True
            layouts[fqn] = (
                ModuleShardingSpec(
                    params={"weight": {TP: Shard(1 if is_ple else 0)}},
                    in_src={"input": {TP: Replicate()}},
                    in_dst={"input": {TP: Replicate()}},
                    out_src={TP: Shard(-1)},
                    out_dst={TP: Replicate()},
                )
                if use_tp else _replicated_parameters(("weight",))
            )
        elif fqn.endswith(_ROWWISE_SPLIT_SUFFIX):
            layouts[fqn] = (
                ModuleShardingSpec(
                    params={"weight": {TP: Shard(1)}},
                    in_src={"input": {TP: Replicate()}},
                    in_dst={"input": {TP: Shard(-1)}},
                    out_src={TP: Partial()},
                    out_dst={TP: Replicate()},
                )
                if use_tp else _replicated_parameters(("weight",))
            )
        elif fqn.endswith(_REPLICATED_LEAF_SUFFIXES) or (
            not use_ep and fqn.endswith(".mlp.shared_expert_gate")
        ):
            layouts[fqn] = _replicated_parameters(name for name, _ in module.named_parameters())
        elif fqn.endswith(".linear_attn"):
            params = dict(module.named_parameters())
            layouts[fqn] = _replicated_parameters(name for name in _RECURRENT_PARAMS if name in params)
            if "norm.weight" in params:
                layouts[fqn].params["norm.weight"] = {TP: Replicate(), CP: Replicate(), EP: Replicate()}
    if use_tp and not found_ple:
        raise ValueError("Qwen4 TP requires a PLE ngram_embedding module")
    return layouts


QWEN4_MOE_MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4MoeForConditionalGeneration",
    model_type="qwen4_moe",
    sharding=_build_sharding_layouts,
)

QWEN4_MOE_TEXT_MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4MoeForCausalLM",
    model_type="qwen4_moe_text",
    sharding=_build_sharding_layouts,
)

MODEL_SPEC = QWEN4_MOE_MODEL_SPEC

register_model_adapter(QWEN4_MOE_MODEL_SPEC)
register_model_adapter(QWEN4_MOE_TEXT_MODEL_SPEC)


__all__ = ["MODEL_SPEC", "QWEN4_MOE_MODEL_SPEC", "QWEN4_MOE_TEXT_MODEL_SPEC"]
