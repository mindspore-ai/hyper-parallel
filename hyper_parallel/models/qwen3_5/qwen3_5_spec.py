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

from __future__ import annotations

from functools import partial
from typing import Any

import torch

from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.qwen3_5.checkpoint_mapping import export_text_checkpoint
from hyper_parallel.models.qwen3_5.components.initialization import hf_initialization_context
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


_MODEL_MODULE = "hyper_parallel.models.qwen3_5.modeling_qwen3_5"


def register_hf_rotary_buffers(model: torch.nn.Module) -> None:
    """Preserve HF text and vision frequencies when loading Dense or MoE checkpoints."""
    if getattr(model, "_hp_owns_rotary_buffers", False):
        return
    backbone = getattr(model, "model", model)
    text = getattr(backbone, "language_model", backbone)
    vision = getattr(backbone, "visual", None)
    for rotary in (getattr(text, "rotary_emb", None), getattr(vision, "rotary_pos_emb", None)):
        if rotary is None:
            continue
        reference = rotary
        if rotary.inv_freq.is_meta:
            with torch.device("cpu"):
                if hasattr(rotary, "config"):
                    reference = type(rotary)(rotary.config)
                else:
                    # Older HF vision towers construct axial RoPE from dim and theta.
                    reference = type(rotary)(rotary.dim, rotary.theta)
        for name, value in reference.named_buffers(recurse=False):
            register_rebuildable_buffer(rotary, name, value=value.to(dtype=getattr(rotary, name).dtype))


def build_parameter_sharding_rules() -> list[tuple[list[str] | str, Any]]:
    """Return GDN parameter roles not covered by generic naming rules."""
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        ("in_proj_qkv", ParamRole.FUSED_QKV),
        (["in_proj_z", "in_proj_b", "in_proj_a", "conv1d"], ParamRole.COLWISE),
        (["A_log", "dt_bias"], ParamRole.COLWISE),
        ("out_proj", ParamRole.ROWWISE),
    ]


def _vlm_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Keep patch embedding and merger in the root mixed-precision scope."""
    # Patch embedding reads the projection dtype before entering the convolution.
    return [unit for unit in transformer_fsdp_plan(model) if unit.role not in ("patch_embed", "merger")]


def load_context_parallel() -> Any:
    """Return the model-owned packed decoder call adapter."""
    from hyper_parallel.models.qwen3_5 import modeling_qwen3_5  # pylint: disable=C0415
    return modeling_qwen3_5


def load_chunk_loss() -> Any:
    """Load the text and image-text chunked objective without touching optional kernels."""
    from hyper_parallel.models.qwen3_5.components import chunk_loss  # pylint: disable=C0415
    return chunk_loss


def load_encoder_parallel() -> Any:
    """Reuse the shared Qwen visual ownership contract through a lazy provider."""
    from hyper_parallel.models.qwen3_5.components.encoder_parallel import (  # pylint: disable=C0415
        get_encoder_parallel_spec,
    )
    return get_encoder_parallel_spec()


MODEL_SPEC = ModelAdapterSpec(
    fsdp_plan=_vlm_fsdp_plan,
    architecture="Qwen3_5ForConditionalGeneration",
    model_type="qwen3_5",
    initialization_context=hf_initialization_context,
    materialization=register_hf_rotary_buffers,
    loss=load_chunk_loss,
    lego=partial(bind_routed_vision, module_paths=("model.visual",)),
    encoder_parallel=load_encoder_parallel,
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
    initialization_context=hf_initialization_context,
    checkpoint_export=export_text_checkpoint,
    materialization=register_hf_rotary_buffers,
    loss=load_chunk_loss,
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
