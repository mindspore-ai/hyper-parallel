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
"""Qwen3-Omni architecture identity and distributed capabilities."""

import torch

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def _load_stock_model_patches():
    """Apply the family's stock-Transformers fixes to the loaded classes."""

    from hyper_parallel.models.qwen3_omni.adapter.model_patches import (  # pylint: disable=C0415
        apply_stock_model_patches,
    )
    apply_stock_model_patches()


def _load_replacements():
    """Return the family's replacement-factory module (lazy provider).

    Declarative registration only: the runtime path is the recipe's
    ``plan_overrides`` (uncommenting the sparse-MoE override in
    ``recipes/train.yaml`` applies the replacement at build time).
    """

    from hyper_parallel.models.qwen3_omni.adapter.conversion import (  # pylint: disable=C0415
        module_replacement,
    )
    return module_replacement


def _load_materialization(model):
    """Register the family's derived positional-buffer rebuilds on ``model``."""

    from hyper_parallel.models.qwen3_omni.adapter.materialization import (  # pylint: disable=C0415
        register_omni_derived_buffer_materialization,
    )
    register_omni_derived_buffer_materialization(model)


def _load_sharding_rules():
    """Return the family's planner naming-rule overrides (lazy provider)."""

    from hyper_parallel.models.qwen3_omni.adapter.policies.sharding import (  # pylint: disable=C0415
        build_parameter_sharding_rules,
    )
    return build_parameter_sharding_rules()


def _load_encoder_parallel_spec():
    """Declare the planner-isolated modality subtrees (lazy provider).

    The planner consumes only ``isolated_subtrees`` — the omni modality
    periphery (audio tower / vision tower / talker codec stack / waveform
    decoder) gets an explicit whole-subtree all-Replicate spec instead of
    template derivation, so every trainable parameter carries an explicit
    layout (F4b). The encoder-parallel *runtime* is not implemented for
    this family; enabling the trainer feature fails fast.
    """

    from hyper_parallel.models.qwen3_omni.adapter.encoder_parallel import (  # pylint: disable=C0415
        get_qwen3_omni_encoder_parallel_spec,
    )
    return get_qwen3_omni_encoder_parallel_spec()


def _load_fsdp_wrap_modules(model):
    """Declare the vision tower's FSDP2 child units on ``model``.

    The omni ``visual`` branch (patch embed / blocks / merger) lives outside
    the HF decoder-container convention; declare its projection modules as
    explicit FSDP units so their all-gather hooks fire on their own
    ``__call__`` (a merger iterates an internal ``ModuleList`` by hand, so
    wrapping the grandchildren would register hooks that never fire and
    leave parameters sharded at compute time).
    """

    # ``model.visual`` exists only on the bare thinker; the conditional-
    # generation wrapper nests it under ``thinker``.
    prefix = "visual"
    visual = getattr(model, "visual", None)
    if visual is None:
        thinker = getattr(model, "thinker", None)
        visual = getattr(thinker, "visual", None) if thinker is not None else None
        prefix = "thinker.visual"
    if visual is None:
        return []
    fqns = []
    for name in ("patch_embed", "merger"):
        child = getattr(visual, name, None)
        if isinstance(child, torch.nn.Module) and not isinstance(child, torch.nn.ModuleList):
            fqns.append(f"{prefix}.{name}")
    return fqns


# Custom-model registration: the family's modeling source for codegen and
# the non-codegen custom dispatch path. ``hyper_parallel/models/qwen3_omni/
# modeling_qwen3_omni.py`` is the stock Transformers 4.57.1 qwen3_omni_moe
# modeling with the four stock defects that break NPU training fixed inline
# (training forward, packed audio, patch-embed Conv3d workaround, deepstack
# 2-D masks) — see that module's docstring. The codegen resolver picks this
# as the source for the ``generated/`` bundle (priority 2 in
# ``resolve_hf_source``), and ``get_is_hf_model`` flips the non-``force_hf``
# default to custom dispatch so the fixed modeling is what gets built.
register_custom_model(
    "Qwen3OmniMoeForConditionalGeneration",
    "hyper_parallel.models.qwen3_omni.modeling_qwen3_omni",
    "Qwen3OmniMoeForConditionalGeneration",
)

QWEN3_OMNI_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="Qwen3OmniMoeForConditionalGeneration",
    model_type="qwen3_omni_moe",
    replacements=_load_replacements,
    materialization=_load_materialization,
    stock_model_patches=_load_stock_model_patches,
    fsdp_wrap_modules=_load_fsdp_wrap_modules,
    sharding_rules=_load_sharding_rules,
    encoder_parallel=_load_encoder_parallel_spec,
)

register_model_adapter(QWEN3_OMNI_ADAPTER_SPEC)
