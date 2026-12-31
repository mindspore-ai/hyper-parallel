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
"""K3 declarations using public computation families and a model-owned temporal vision family."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.checkpoint.load_groups import build_load_targets, resolve_checkpoint_index
from hyper_parallel.components.checkpoint.weight_conversion import revert_weight_conversion
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.initialization import InitializationPolicy
from hyper_parallel.models.kimi_k3.components.encoder_parallel import get_kimi_k3_encoder_parallel_spec
from hyper_parallel.models.kimi_k3.pipeline import get_pipeline_spec
from hyper_parallel.models.module_build import model_weight_mapping
from hyper_parallel.models.registry import is_registered_custom_model, register_custom_model

_MTP_PREFIX = "language_model.mtp."


def _initialization(model: nn.Module) -> InitializationPolicy | None:
    """The text std applies to all linear layers, including the projector and MTP."""
    if not is_registered_custom_model(model):
        return None
    return InitializationPolicy(weight_std=model.config.text_config.initializer_range)


def _fsdp_plan(model: nn.Module) -> list[FSDPUnitSpec]:
    """Keep the common wrapping and prefetch order on every pipeline stage."""
    plan = transformer_fsdp_plan(model)
    if model.mtp_weight:
        # The optional block is outside model.layers. Never prefetch it from an unlabeled trunk.
        scope = "language_model.mtp"
        roles = {"self_attn": "attention", "block_sparse_moe.gate": "router",
                 "block_sparse_moe.experts": "experts", "block_sparse_moe.shared_experts": "shared_experts"}
        paths = {name.replace("._checkpoint_wrapped_module", ""): name for name, _ in model.named_modules()}
        for child, role in roles.items():
            path = f"{scope}.mtp_block.{child}"
            if path in paths:
                plan.append(FSDPUnitSpec(paths[path], role, scope))
    partition = getattr(model, "_hp_pipeline_partition", None)
    if partition is None:
        return plan
    if partition.preprocess_replica:
        # MPipe executes vision outside the decoder FSDP root. Give the final norm
        # its own unshard boundary alongside the patch embedding and vision blocks.
        index = next(i for i, unit in enumerate(plan) if unit.fqn == "mm_projector")
        plan.insert(index, FSDPUnitSpec("vision_tower.encoder.final_layernorm", "encoder_norm", plan[index].scope))
    # PipelineStage defers gradient finalization and rejects fused FSDP communication.
    return [replace(unit, comm_fusion=False) if unit.comm_fusion else unit for unit in plan]


def initialize_from_hf_backbone(model: nn.Module, path: str) -> None:
    """Load a trainable HF backbone into a freshly initialized K3 with MTP, before optimizer creation.

    Args:
        model: Materialized K3 with an initialized prediction block.
        path: Backbone-only safetensors file or directory in K3 source layout.
    """
    if not model.mtp_weight:
        raise ValueError("Initialize a K3 model with MTP enabled before loading the backbone")
    targets = build_load_targets(model)
    branch = frozenset(key for key in targets if key.startswith(_MTP_PREFIX))
    if not branch or any(value.is_meta for value in targets.values()):
        raise ValueError("Materialize and initialize K3 before loading the backbone")
    if any(key.startswith(_MTP_PREFIX) for key in resolve_checkpoint_index(path).keys()):
        raise ValueError("Expected a backbone-only checkpoint. Restore joint training with DCP")
    loader = HuggingFaceCheckpointer(loader="dcp", weights_mapping=model_weight_mapping(model))
    loader.load(path, {"model": model}, strict_model=True, external_target_fqns=branch)


def export_hf_backbone(model: nn.Module, state_dict: dict[str, Tensor]) -> tuple[Any, dict[str, Tensor]]:
    """Return a source-compatible config and backbone tensors without mutating training state."""
    config = deepcopy(model.config)
    config.text_config.num_nextn_predict_layers = 0
    for field in ("mtp_loss_scaling_factor", "mtp_loss_chunk_size"):
        if hasattr(config.text_config, field):
            delattr(config.text_config, field)
    return config, export_checkpoint(model, state_dict, True)[0]


def export_checkpoint(
    model: nn.Module, state_dict: dict[str, Tensor], save_original_format: bool | None,
) -> tuple[dict[str, Tensor], bool | None]:
    """Reverse the same scoped mappings used for direct construction and HF loading."""
    if save_original_format is False or not getattr(model, "_weight_conversions", None):
        return state_dict, save_original_format
    if model.mtp_weight:
        if save_original_format is None:
            raise ValueError("Use DCP to retain K3 MTP or explicitly request backbone-only HF export")
        state_dict = {key: value for key, value in state_dict.items() if not key.startswith(_MTP_PREFIX)}
    return revert_weight_conversion(model, state_dict), False


MODEL_SPEC = ModelAdapterSpec(
    architecture="KimiK3ForConditionalGeneration",
    model_type="kimi_k3",
    initialization=_initialization,
    pipeline_parallel=get_pipeline_spec,
    encoder_parallel=get_kimi_k3_encoder_parallel_spec,
    checkpoint_export=export_checkpoint,
    fsdp_plan=_fsdp_plan,
)
register_custom_model(
    "KimiK3ForConditionalGeneration", "hyper_parallel.models.kimi_k3.modeling_kimi_k3", "KimiK3ForConditionalGeneration"
)
