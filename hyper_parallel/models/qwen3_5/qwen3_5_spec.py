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
"""Qwen3.5 native registration and training boundaries.

The shared objective and visual-ownership providers stay lazy so discovering
this family does not import trainer modules or backend kernels; the checkpoint,
loss, materialization and sharding entry points are plain functions the build
pipeline calls directly and are imported eagerly.
"""

from typing import Any

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.qwen3_5.components.checkpoint_export import export_text_checkpoint
from hyper_parallel.models.qwen3_5.components.materialization import register_rotary_materialization
from hyper_parallel.models.qwen3_5.components.replacements import load_replacements
from hyper_parallel.models.qwen3_5.components.sharding import build_parameter_sharding_rules
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


_MODEL_MODULE = "hyper_parallel.models.qwen3_5.modeling_qwen3_5"


def load_context_parallel() -> Any:
    """Return the model-owned packed decoder call adapter."""
    from hyper_parallel.models.qwen3_5.components import linear_attention_decoder  # pylint: disable=C0415
    return linear_attention_decoder


def load_text_loss() -> Any:
    """Load the chunked text objective without touching optional kernels."""
    from hyper_parallel.models.qwen3_5.components import chunk_loss  # pylint: disable=C0415
    return chunk_loss


def load_vlm_loss() -> Any:
    """Load the shared Qwen multimodal objective without eager optional imports."""
    from hyper_parallel.models.qwen3_5.components import vlm_chunk_loss  # pylint: disable=C0415
    return vlm_chunk_loss


def load_encoder_parallel() -> Any:
    """Reuse the shared Qwen visual ownership contract through a lazy provider."""
    from hyper_parallel.models.qwen3_5.components.encoder_parallel import (  # pylint: disable=C0415
        get_encoder_parallel_spec,
    )
    return get_encoder_parallel_spec()


def load_text_validation() -> Any:
    """Load decoder validation only for the integration validator."""
    from hyper_parallel.models.qwen3_5.validation import get_validation_spec  # pylint: disable=C0415
    return get_validation_spec(multimodal=False)


def load_vlm_validation() -> Any:
    """Include vision and connector probes for conditional generation."""
    from hyper_parallel.models.qwen3_5.validation import get_validation_spec  # pylint: disable=C0415
    return get_validation_spec(multimodal=True)


def _vlm_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Keep patch embedding and merger in the root mixed-precision scope."""
    # Patch embedding reads the projection dtype before entering the convolution.
    return [unit for unit in transformer_fsdp_plan(model) if unit.role not in ("patch_embed", "merger")]


MODEL_SPEC = ModelAdapterSpec(
    fsdp_plan=_vlm_fsdp_plan,
    architecture="Qwen3_5ForConditionalGeneration",
    model_type="qwen3_5",
    materialization=register_rotary_materialization,
    loss=load_vlm_loss,
    validation=load_vlm_validation,
    encoder_parallel=load_encoder_parallel,
    replacements=load_replacements,
    context_parallel=load_context_parallel,
    sharding_rules=build_parameter_sharding_rules,
)

# The text-only checkpoint keeps its own identity and export format, so it needs
# a second declaration. ``registry._FAMILY_DIR_ALIASES`` routes the
# ``qwen3_5_text`` lookup to this module, which registers both specs on import.
QWEN3_5_TEXT_SPEC = ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="Qwen3_5ForCausalLM",
    model_type="qwen3_5_text",
    checkpoint_export=export_text_checkpoint,
    materialization=register_rotary_materialization,
    loss=load_text_loss,
    validation=load_text_validation,
    replacements=load_replacements,
    context_parallel=load_context_parallel,
    sharding_rules=build_parameter_sharding_rules,
)

# Both architectures normalize to the same family alias (``qwen35``), and the
# registry keeps the first alias owner, so the multimodal spec has to be
# registered before the text-only one — the same order the pre-native adapter
# used. The registry re-registers ``MODEL_SPEC`` after importing this module;
# that call is idempotent because it receives the same object.
register_model_adapter(MODEL_SPEC)
register_model_adapter(QWEN3_5_TEXT_SPEC)
register_custom_model("Qwen3_5ForCausalLM", _MODEL_MODULE, "Qwen35ForCausalLM")
register_custom_model("Qwen3_5ForConditionalGeneration", _MODEL_MODULE, "Qwen35ForConditionalGeneration")
