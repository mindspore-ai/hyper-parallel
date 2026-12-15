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
"""Register the DeepSeek-V4.1 model and adapter providers."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import CompressedSparseAttention2
from hyper_parallel.components.modules.engram import Engram
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.deepseek_v41.adapter.conversion.checkpoint_mapping import (
    register_deepseek_v41_checkpoint_mapping,
)
from hyper_parallel.models.deepseek_v41.adapter.engram.host_state import build_deepseek_v41_external_state
from hyper_parallel.models.deepseek_v41.adapter.policies.activation_checkpointing import (
    configure_deepseek_v41_activation_checkpointing,
)
from hyper_parallel.models.deepseek_v41.adapter.policies.sharding import (
    build_parameter_sharding_rules,
    get_fsdp_excluded_subtrees,
    get_fsdp_execution_order,
    get_fsdp_wrap_modules,
)


def _load_expert_parallel():
    """Return the model's MoE EP factories lazily."""
    from hyper_parallel.models.deepseek_v41.adapter.distributed import (  # pylint: disable=C0415
        moe_engram_expert_parallel,
    )

    return moe_engram_expert_parallel


def _load_validation_spec():
    """Return model-owned parity and self-consistency declarations lazily."""
    from hyper_parallel.models.deepseek_v41.adapter.validation.model_validation_spec import (  # pylint: disable=C0415
        get_validation_spec,
    )

    return get_validation_spec()


def _load_encoder_parallel_spec():
    """Load DeepSeek construction rules and its model-bound bridge factory lazily."""
    from hyper_parallel.models.deepseek_v41.adapter.distributed.encoder_parallel import (  # pylint: disable=C0415
        get_deepseek_v41_encoder_parallel_spec,
    )

    return get_deepseek_v41_encoder_parallel_spec()


def _load_loss():
    """Return the V4.1 model-integrated output-loss adapter."""
    from hyper_parallel.models.deepseek_v41.adapter import chunk_loss  # pylint: disable=C0415

    return chunk_loss


def _load_pipeline():
    """Load the model-owned stage protocol without importing the model eagerly."""
    from hyper_parallel.models.deepseek_v41.adapter.pipeline import get_pipeline_spec  # pylint: disable=C0415

    return get_pipeline_spec()


def _replacements(model, context):
    """Provide CSA2 and requested Engram layouts unless overridden by the recipe."""
    # Resolve the canonical class after model construction to avoid a spec/model import cycle.
    from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (  # pylint: disable=import-outside-toplevel
        DeepseekV41Attention, DeepseekV41Engram,
    )

    requests = [ModuleReplacementRequest(
        match=("model.layers.*.self_attn",), target=CompressedSparseAttention2,
        module_type=DeepseekV41Attention,
    )]
    backend = getattr(getattr(model, "config", None), "engram_storage_backend", "device")
    needs_engram_binding = (
        context.get("vp") or context.get("cp")
        or (context.get("tp") and context.get("sequence_parallel")) or backend == "host"
    )
    if needs_engram_binding and any(isinstance(module, DeepseekV41Engram) for module in model.modules()):
        requests.append(ModuleReplacementRequest(
            match=("model.layers.*.engram",), target=Engram, module_type=DeepseekV41Engram,
            kwargs={"engram_storage_backend": backend},
        ))
    return tuple(requests)


MODEL_SPEC = ModelAdapterSpec(
    architecture="DeepseekV41ForCausalLM",
    model_type="deepseek_v41",
    replacements=_replacements,
    expert_parallel=_load_expert_parallel,
    external_state=build_deepseek_v41_external_state,
    sharding_rules=build_parameter_sharding_rules,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
    fsdp_execution_order=get_fsdp_execution_order,
    activation_checkpointing=configure_deepseek_v41_activation_checkpointing,
    validation=_load_validation_spec,
    encoder_parallel=_load_encoder_parallel_spec,
    loss=_load_loss,
    pipeline_parallel=_load_pipeline,
    microbatch_sum_metrics=("dspark_supervised_tokens",),
)

register_custom_model(
    "DeepseekV41ForCausalLM",
    "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41",
    "DeepseekV41ForCausalLM",
)
register_deepseek_v41_checkpoint_mapping()

__all__ = ["MODEL_SPEC"]
