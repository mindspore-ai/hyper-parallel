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
"""Qwen4 Exp module parity and distributed gradient probes."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpModel,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
)

from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import build_model
from hyper_parallel.models.qwen4_exp.components.encoder_parallel import vision_attention_consistency
from hyper_parallel.models.validation_spec import (
    DataValidationSpec,
    ModelValidationSpec,
    ModuleParityCase,
    ParameterProbeSpec,
    StateInvariantSpec,
    TopologyConstraint,
)
from hyper_parallel.trainer.config.parallelism import (
    normalize_distributed_setup_overrides,
)
from hyper_parallel.trainer.config.parser import load_training_config

_MODEL_DIR = Path(__file__).resolve().parents[1]
_CONFIG = Path(__file__).resolve().parent / "config_precision.json"
_RECIPE = _MODEL_DIR / "recipe" / "qwen4_exp.yaml"


class _ReferenceBackbone(nn.Module):
    """Expose backbone activations independently of the training facade."""

    def __init__(self, config: Any) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.native = Qwen4ExpModel(config)

    def forward(self, **kwargs: Any) -> Any:
        """Execute the HF vision and text model."""
        parameters = {}
        config = self.native.config.text_config
        for name, weight in self.native.named_parameters():
            if name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.conv1d.weight")):
                groups = weight.unflatten(0, (config.linear_num_key_heads, -1))
                sections = (
                    config.linear_key_head_dim,
                    config.linear_key_head_dim,
                    config.linear_num_value_heads // config.linear_num_key_heads * config.linear_value_head_dim,
                )
                parameters[name] = torch.cat([rows.flatten(0, 1) for rows in groups.split(sections, dim=1)])
        return functional_call(self.native, parameters, (), kwargs)


class _ReferenceDraft(nn.Module):
    """Compose the published MTP fusion equation with independent HF decoder layers."""

    def __init__(self, config: Any) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.config = config
        width = config.hidden_size
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(config.hc_count * width, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(width, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(width, width, bias=False)
        self.fc_hidden = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer(config, 0)])
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        next_embeddings: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> Any:
        """Fuse each residual stream separately, then apply the draft block and mixer.

        Args:
            hidden_states: Input activations with features on the last dimension.
            next_embeddings: Teacher-forced embeddings of the next token.
            position_ids: Global text or multimodal rotary position indices.
            attention_mask: Padding or causal visibility mask.
        """
        streams = self.pre_fc_norm_hidden(hidden_states).chunk(self.config.hc_count, dim=-1)
        embedding = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        fused = torch.cat([
            F.linear(stream, self.fc_hidden.weight) + embedding for stream in streams  # pylint: disable=not-callable
        ], dim=-1)
        decoded = self.layers[0](fused, self.rotary_emb(fused, position_ids), attention_mask=attention_mask)
        return self.hyper_connection_mixer(decoded)


def _config(context: Any) -> Any:
    config = Qwen4ExpConfig.from_pretrained(context.manifest.reference_path or _CONFIG, local_files_only=True)
    config._attn_implementation = "sdpa"  # pylint: disable=protected-access
    config._experts_implementation = "eager"  # pylint: disable=protected-access
    return config


def build_validation_model(
    config_path: str = str(_CONFIG), recipe: str = str(_RECIPE),
) -> nn.Module:
    """Construct the training tree with a draft layer for module parity.

    Args:
        config_path: Local HF config file or directory.
        recipe: Trainer YAML providing the model construction options.
    """
    setup = DistributedSetup()
    normalize_distributed_setup_overrides(setup, load_training_config(recipe))
    return build_model(config_path, mtp_loss_weight=0.1, model_init_dtype="float32", distributed_setup=setup)


def _candidate(context: Any) -> nn.Module:
    torch.manual_seed(42)
    model = build_validation_model(
        str(context.manifest.reference_path or _CONFIG),
        str(context.manifest.launcher_config_path or _RECIPE),
    )
    return model.to(device=context.device, dtype=getattr(torch, context.dtype))


def _reference_backbone(context: Any) -> nn.Module:
    return _ReferenceBackbone(_config(context)).to(device=context.device, dtype=getattr(torch, context.dtype))


def _reference_draft(context: Any) -> nn.Module:
    config = deepcopy(_config(context).text_config)
    config.num_hidden_layers = 1
    config.layer_types = ["indexed_attention"]
    config.ple_layer_ids = []
    config.rope_parameters["rope_theta"] = config.mtp["rope_theta"]
    reference = _ReferenceDraft(config)
    return reference.to(device=context.device, dtype=getattr(torch, context.dtype))


def _copy_native(reference: nn.Module, candidate: nn.Module, _context: Any) -> dict[str, str]:
    reference.native.load_state_dict(candidate.state_dict(), strict=True)
    return {name: f"native.{name}" for name, _ in candidate.named_parameters()}


def _copy_draft(reference: nn.Module, candidate: nn.Module, _context: Any) -> None:
    reference.load_state_dict(candidate.state_dict(), strict=True)


def _backbone_inputs(context: Any) -> dict[str, Any]:
    config = _config(context)
    vision = config.vision_config
    media = [config.vision_start_token_id, config.image_token_id, config.vision_end_token_id]
    ids = torch.tensor([[11, *media, 12, 13, 14, 23, 24, 25, 23, 24]], device=context.device)
    side = vision.spatial_merge_size
    width = vision.in_channels * vision.temporal_patch_size * vision.patch_size ** 2
    pixels = torch.linspace(0, 1, side * side * width, device=context.device, dtype=getattr(torch, context.dtype))
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "pixel_values": pixels.reshape(-1, width).requires_grad_(),
        "image_grid_thw": torch.tensor([[1, side, side]], device=context.device),
        "mm_token_type_ids": ids.eq(config.image_token_id).int(),
        "use_cache": False,
    }


def _draft_inputs(context: Any) -> tuple[Any, ...]:
    config = _config(context).text_config
    dtype = getattr(torch, context.dtype)
    width = config.hidden_size
    streams = config.hc_count * width
    hidden = torch.linspace(-1, 1, 12 * streams, device=context.device, dtype=dtype).reshape(1, 12, streams)
    embedding = torch.linspace(1, -1, 12 * width, device=context.device, dtype=dtype).reshape(1, 12, width)
    positions = torch.arange(12, device=context.device).view(1, 1, -1).expand(3, -1, -1)
    mask = torch.ones(1, 1, 12, 12, device=context.device, dtype=torch.bool).tril()
    return hidden.requires_grad_(), embedding.requires_grad_(), positions, mask


def _roles(model: Any, _context: Any) -> dict[str, Any] | None:
    text = model.model.language_model
    config = text.config
    actual = [layer.layer_type for layer in text.layers]
    actual_ple = [idx + 1 for idx, layer in enumerate(text.layers) if layer.ple is not None]
    if actual != config.layer_types or actual_ple != config.ple_layer_ids:
        return {"decoder_roles": actual, "ple_layers": actual_ple}
    draft_layers = len(model.mtp.layers) if hasattr(model, "mtp") else 0
    vision_layers = len(model.model.visual.blocks)
    if vision_layers != model.config.vision_config.depth or draft_layers != int(bool(model.mtp_weight)):
        return {"vision_blocks": len(model.model.visual.blocks), "draft_layers": draft_layers}
    return None


def get_validation_spec() -> ModelValidationSpec:
    """Declare parity for the backbone and draft plus runtime module coverage."""
    media = ("pixel_values", "image_grid_thw", "mm_token_type_ids")
    return ModelValidationSpec(
        module_cases=(
            ModuleParityCase(
                "native_multimodal_backbone",
                "model",
                _candidate,
                _reference_backbone,
                _backbone_inputs,
                _copy_native,
                objective=lambda output: output.last_hidden_state.float().square().mean(),
                required_dtypes=("float32", "bfloat16"),
            ),
            ModuleParityCase(
                "draft_fusion_qsa_moe",
                "mtp",
                _candidate,
                _reference_draft,
                _draft_inputs,
                _copy_draft,
                objective=lambda output: output.float().square().mean(),
                required_dtypes=("float32", "bfloat16"),
            ),
        ),
        data=DataValidationSpec(
            required_forward_fields=("input_ids", "attention_mask", "labels"),
            cp_replicated_forward_fields=("input_ids", "attention_mask", "labels", *media),
            modality_fields=media,
            modality_parameter_patterns=("model.visual.patch_embed.proj.weight", "model.visual.merger.*"),
            labels_are_shifted=False,
        ),
        state_invariants=(
            StateInvariantSpec("released_layer_roles", _roles, phase="structure"),
            StateInvariantSpec("vision_attention_replacement_consistency", vision_attention_consistency,
                               phase="structure"),
        ),
        parameter_probes=tuple(
            ParameterProbeSpec(match)
            for match in (
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.*.ple.ple_embedding.ngram_embedding.weight",
                "model.language_model.layers.*.self_attn.q_proj.weight",
                "model.language_model.layers.*.mlp.experts.gate_up_proj",
                "model.language_model.layers.*.attn_hyper_connection.input_mix_weight_down.weight",
                "model.visual.patch_embed.proj.weight",
                "model.visual.merger.linear_fc2.weight",
                "mtp.fc_hidden.weight",
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.mlp.experts.gate_up_proj",
            )
        ),
        topology_constraints=(
            TopologyConstraint(
                "tp_pp_one", lambda topo: topo["tp"] == topo.get("pp", 1) == 1, "Qwen4 Exp recipe requires TP1 and PP1"
            ),
        ),
    )
