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
"""Independent Transformers parity checks and Qwen3.5 training observables."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention, Qwen3_5GatedDeltaNet, Qwen3_5VisionAttention, Qwen3_5VisionConfig,
)

from hyper_parallel.distributed.encoder_parallel.attention import EncoderAttentionContext, activate_encoder_attention
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderSegment, EncoderWorkItem
from hyper_parallel.models.qwen3_5.components.encoder_parallel import QwenEncoderAttention
from hyper_parallel.models.qwen3_5.components.validation_inputs import project_input_identity
from hyper_parallel.models.qwen3_5.modeling_qwen3_5 import Qwen35DecoderLayer
from hyper_parallel.models.validation_spec import (
    CheckpointValidationSpec, DataValidationSpec, ModelValidationSpec, ModuleParityCase,
    ParameterProbeSpec, StateInvariantSpec, TopologyConstraint,
)


def _config() -> Qwen3_5TextConfig:
    config = Qwen3_5TextConfig(
        hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32,
        linear_value_head_dim=32, layer_types=["linear_attention", "full_attention"],
    )
    config._attn_implementation = "eager"  # pylint: disable=protected-access
    return config


def _candidate(context: Any, *, index: int) -> nn.Module:
    del context
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(35)
        layer = Qwen35DecoderLayer(_config(), index)
    return layer.linear_attn if index == 0 else layer.self_attn


class _Reference(nn.Module):
    """Run HF math with differentiable views of the native grouped parameters."""

    def __init__(self, context: Any, *, index: int) -> None:
        super().__init__()
        self.index = index
        self.grouped = _candidate(context, index=index)
        source = Qwen3_5GatedDeltaNet if index == 0 else Qwen3_5Attention
        self.source = source(_config(), index).requires_grad_(False)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> Any:
        """Undo the tiny fixture's row grouping without detaching gradients."""
        weights = dict(self.grouped.named_parameters())
        if self.index == 0:
            for key in ("in_proj_qkv.weight", "conv1d.weight"):
                weight = weights[key]
                parts = weight.reshape(2, 128, *weight.shape[1:]).split((32, 32, 64), dim=1)
                weights[key] = torch.cat([part.flatten(0, 1) for part in parts])
        else:
            grouped = weights.pop("linear_qkv.weight").reshape(2, 192, 128)
            query, key, value, gate = grouped.split((64, 32, 32, 64), dim=1)
            weights["q_proj.weight"] = torch.stack((query.reshape(4, 32, 128),
                                                    gate.reshape(4, 32, 128)), dim=1).flatten(0, 2)
            weights["k_proj.weight"] = key.flatten(0, 1)
            weights["v_proj.weight"] = value.flatten(0, 1)
            for name in ("q_norm.weight", "k_norm.weight"):
                weights[name] = weights[name] - 1
        result = torch.func.functional_call(self.source, weights, (hidden_states,), kwargs, strict=True)
        return result if self.index == 0 else (result[0], None)


def _copy_weights(reference: _Reference, candidate: nn.Module, context: Any) -> dict[str, str]:
    dtype = getattr(torch, context.dtype)
    reference.to(device=context.device, dtype=dtype)
    candidate.to(device=context.device, dtype=dtype)
    reference.grouped.load_state_dict(candidate.state_dict())
    return {name: "grouped." + name for name, _ in candidate.named_parameters()}


def _inputs(context: Any, *, index: int) -> dict[str, Any]:
    """Build deterministic decoder args and kwargs for the selected layer index."""
    generator = torch.Generator().manual_seed(35)
    dtype = getattr(torch, context.dtype)
    hidden = torch.randn(1, 128, 128, generator=generator).to(context.device, dtype)
    kwargs = {}
    if index == 1:
        phase = torch.randn(1, 128, 4, generator=generator).repeat(1, 1, 2).to(context.device)
        mask = torch.full((128, 128), torch.finfo(dtype).min, dtype=dtype, device=context.device).triu(1)
        kwargs = {"position_embeddings": (phase.cos().to(dtype), phase.sin().to(dtype)),
                  "attention_mask": mask[None, None]}
    return {"args": (hidden.requires_grad_(),), "kwargs": kwargs}


class _ImageAttention(QwenEncoderAttention):
    """Exercise the encoder path on two image segments without collective setup."""

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor | None = None,
                position_embeddings: tuple | None = None, max_seqlen: int | None = None,
                **kwargs: Any) -> torch.Tensor:
        """Run independent spatial attention for each image in the fixture."""
        segments = []
        for index, (start, length) in enumerate(((0, 4), (4, 8))):
            item = EncoderWorkItem(index, 0, length, length // 4, start // 4, length // 4,
                                   start, start + length, {})
            segments.append(EncoderSegment(item, 0, length, length, start))
        context = EncoderAttentionContext(
            segments=tuple(segments), cp_mesh=SimpleNamespace(size=lambda: 1),
            declared_heads=dict.fromkeys(("query", "key", "value"), self.num_heads),
            expected=frozenset((self.module_fqn,)),
        )
        with activate_encoder_attention(context):
            result = super().forward(hidden_states, cu_seqlens=cu_seqlens,
                                     position_embeddings=position_embeddings,
                                     max_seqlen=max_seqlen, **kwargs)
        context.assert_exactly_once()
        return result


def _vision_reference(context: Any) -> nn.Module:
    del context
    config = Qwen3_5VisionConfig(hidden_size=128, num_heads=4, depth=1)
    config._attn_implementation = "eager"  # pylint: disable=protected-access
    return Qwen3_5VisionAttention(config)


def _vision_candidate(context: Any) -> nn.Module:
    return _ImageAttention(_vision_reference(context), "model.visual.blocks.0.attn")


def _vision_weights(reference: nn.Module, candidate: nn.Module, context: Any) -> None:
    for module in (reference, candidate):
        module.to(device=context.device, dtype=getattr(torch, context.dtype))
    candidate.load_state_dict(reference.state_dict())


def _vision_inputs(context: Any) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(35)
    hidden = torch.randn(12, 128, generator=generator).to(context.device, getattr(torch, context.dtype))
    phase = torch.randn(12, 16, generator=generator).repeat(1, 2).to(context.device)
    return {"args": (hidden.requires_grad_(),), "kwargs": {
        "cu_seqlens": torch.tensor([0, 4, 12], dtype=torch.int32, device=context.device),
        "position_embeddings": (phase.cos(), phase.sin()),
    }}


def _structure(model: nn.Module, context: Any) -> dict[str, Any]:
    """Verify decoder layer kinds, projection presence, and embedding ties."""
    del context
    decoder = getattr(model.model, "language_model", model.model)
    kinds = decoder.config.layer_types
    if len(decoder.layers) != len(kinds):
        raise ValueError("Qwen3.5 decoder depth differs from its configuration")
    for kind, layer in zip(kinds, decoder.layers):
        mixer = "linear_attn" if kind == "linear_attention" else "self_attn"
        if getattr(layer, mixer, None) is None:
            raise ValueError(f"Qwen3.5 layer missing {mixer}")
    tied = decoder.embed_tokens.weight is model.lm_head.weight
    if decoder.config.tie_word_embeddings and not tied:
        raise ValueError("Qwen3.5 lost shared embedding and LM head ownership")
    return {"linear_layers": kinds.count("linear_attention"), "layers": len(kinds), "tied": tied}


def _topology(case: Mapping[str, Any]) -> bool:
    return all(case.get(axis, 1) == 1 for axis in ("tp", "ep", "pp")) and case.get("cp", 1) in (1, 2)


def get_validation_spec(*, multimodal: bool) -> ModelValidationSpec:
    """Declare the hybrid decoder checks and optional image training probes.

    Args:
        multimodal: Select the conditional-generation parameter namespace.
    """
    prefix = "model.language_model." if multimodal else "model."
    probes = [ParameterProbeSpec(prefix + "embed_tokens.weight")]
    for leaf in ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight", "linear_attn.A_log",
                 "linear_attn.dt_bias", "self_attn.linear_qkv.weight", "mlp.down_proj.weight"):
        probes.append(ParameterProbeSpec(prefix + "layers.*." + leaf))
    if multimodal:
        probes.extend(ParameterProbeSpec("model.visual." + leaf) for leaf in (
            "patch_embed.proj.weight", "blocks.*.attn.qkv.weight", "merger.*.weight",
        ))
    cases = tuple(
        ModuleParityCase(
            name, "<root>", partial(_candidate, index=index), partial(_Reference, index=index),
            partial(_inputs, index=index), _copy_weights, required_parameter_patterns=(pattern,),
            required_dtypes=("float32", "bfloat16"),
        )
        for index, (name, pattern) in enumerate((("gdn", "conv1d.weight"), ("gated_gqa", "linear_qkv.weight")))
    )
    if multimodal:
        cases += (ModuleParityCase(
            "image_attention", "<root>", _vision_candidate, _vision_reference, _vision_inputs, _vision_weights,
            required_parameter_patterns=("qkv.weight", "proj.weight"), required_dtypes=("float32", "bfloat16"),
        ),)
    return ModelValidationSpec(
        module_cases=cases, parameter_probes=tuple(probes),
        state_invariants=(StateInvariantSpec("decoder_structure", _structure, phase="structure"),),
        checkpoint=CheckpointValidationSpec(inference_only_source_patterns=("mtp.*", "model.mtp.*")),
        data=DataValidationSpec(
            required_forward_fields=("input_ids",),
            input_identity_projection=project_input_identity if multimodal else None,
            modality_fields=("pixel_values", "image_grid_thw") if multimodal else (),
            modality_parameter_patterns=("model.visual.*",) if multimodal else (),
            cp_replicated_forward_fields=("image_grid_thw", "vlm_cp_inputs") if multimodal else (),
        ),
        topology_constraints=(TopologyConstraint("Qwen3.5 validation crop", _topology,
                                                  "Use TP1, EP1, PP1 and CP1 or CP2 for the validation crop."),),
    )
