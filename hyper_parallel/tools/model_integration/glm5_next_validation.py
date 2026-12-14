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
"""Structure probes and fixed-input parity for the GLM training entry."""

from __future__ import annotations

from collections.abc import Mapping
from inspect import unwrap
from typing import Any
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.glm5_next import modeling_glm5_next as hf

from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention import (
    KimiDeltaAttentionModule,
)
from hyper_parallel.models._transformers import HyperAutoModelForImageTextToText
from hyper_parallel.models.glm5_next.modeling_glm5_next import load_config
from hyper_parallel.models.validation_spec import (
    CheckpointValidationSpec,
    DataValidationSpec,
    ModelValidationSpec,
    ModuleParityCase,
    ParameterProbeSpec,
    StateInvariantSpec,
    TopologyConstraint,
)


class _HfPackedKDA(hf.Glm5NextTextLinearAttention):
    """Evaluate each packed document using the unchanged HF recurrent model."""

    def forward(self, hidden_states: torch.Tensor, *, cu_seq_lens: tuple[int, ...]) -> torch.Tensor:
        """Use independent native forwards for the declared document intervals.

        Args:
            hidden_states: Concatenated representations of the packed documents.
            cu_seq_lens: Cumulative offsets for splitting the independent source calls.
        """
        with patch.object(hf, "chunk_kimi_delta_attention", unwrap(hf.recurrent_kimi_delta_attention)):
            forward = super().forward
            parts = [forward(hidden_states[:, lo:hi])
                     for lo, hi in zip(cu_seq_lens, cu_seq_lens[1:])]
        return torch.cat(parts, dim=1)


class _HfNoPE(hf.Glm5NextTextAttention):
    """Use HF's unabsorbed attention implementation as the GLM NoPE oracle."""

    def forward(
        self, hidden_states: torch.Tensor, *, cu_seq_lens: tuple[int, ...],
    ) -> tuple[torch.Tensor, None, None]:
        """Expose the native output tensor for the same unpadded interval.

        Args:
            hidden_states: Input representations for one document.
            cu_seq_lens: Cumulative offsets of the unpadded document.
        """
        if cu_seq_lens != (0, hidden_states.shape[1]):
            raise ValueError("HF NoPE parity expects one unpadded document")
        mask = torch.ones_like(hidden_states[..., 0], dtype=torch.bool)
        return super().forward(hidden_states, attention_mask=mask)[0], None, None


def _config_path(context: Any) -> str:
    return context.manifest.model["builder"]["config_path"]


def build_model(config_path: str, mtp_weight: float = 0.1) -> nn.Module:
    """Build the recipe architecture on the current device for local validation.

    Args:
        config_path: Local validation config.
        mtp_weight: Weight for the additional prediction layer.
    """
    config = load_config(config_path, mtp_weight=mtp_weight)
    return HyperAutoModelForImageTextToText.from_config(
        config, attn_implementation="eager", torch_dtype="float32", model_init_dtype="float32",
        freeze_config="model.visual*",
    )


def _candidate(context: Any) -> nn.Module:
    # HF's inference attention has no training-only indexer distillation objective.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        return build_model(_config_path(context), mtp_weight=0.0)


def _reference_kda(context: Any) -> nn.Module:
    return _HfPackedKDA(load_config(_config_path(context)).text_config, 0)


def _reference_nope(context: Any) -> nn.Module:
    return _HfNoPE(load_config(_config_path(context)).text_config, 3)


def _copy_weights(reference: nn.Module, candidate: nn.Module, context: Any) -> None:
    dtype = getattr(torch, context.dtype)
    # Use the actual HF initialization, including inverse-softplus decay biases.
    candidate.to(device=context.device, dtype=dtype)
    reference.to(device=context.device, dtype=dtype)
    reference.load_state_dict(candidate.state_dict())


def _parity_inputs(context: Any, *, packed: bool) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(117)
    length = 67
    config = load_config(_config_path(context)).text_config
    width = getattr(config, "hidden_size")
    value = torch.randn(1, length, width, generator=generator).to(context.device, getattr(torch, context.dtype))
    offsets = (0, 65, length) if packed else (0, length)
    return {"args": (value.requires_grad_(),), "kwargs": {"cu_seq_lens": offsets}}


def _kda_inputs(context: Any) -> dict[str, Any]:
    return _parity_inputs(context, packed=True)


def _nope_inputs(context: Any) -> dict[str, Any]:
    return _parity_inputs(context, packed=False)


def _train_structure(model: nn.Module, context: Any) -> dict[str, Any] | None:
    del context
    layers = model.model.language_model.layers
    inventory = {
        "kda": sum(isinstance(layer.self_attn, KimiDeltaAttentionModule) for layer in layers),
        "nope": sum(isinstance(layer.self_attn, KPoolSparseAttentionModule) for layer in layers),
        "moe": sum(hasattr(layer.mlp, "experts") for layer in layers),
        "text_layers": len(layers),
        "vision_layers": len(model.model.visual.blocks),
    }
    config = model.config.text_config
    extra = int(bool(getattr(config, "mtp_weight", 0.0)))
    recurrent = config.layer_types.count("linear_attention")
    expected = {
        "kda": recurrent, "nope": config.num_hidden_layers - recurrent + extra,
        "moe": config.mlp_layer_types.count("sparse") + extra,
        "text_layers": config.num_hidden_layers + extra, "vision_layers": model.config.vision_config.depth,
    }
    return None if inventory == expected else {"actual": inventory, "expected": expected}


def _trainer_topology(case: Mapping[str, Any]) -> bool:
    return case.get("tp", 1) == case.get("pp", 1) == 1 and case.get("cp", 1) in (1, 2)


def get_validation_spec() -> ModelValidationSpec:
    """Return structural, parity and end-to-end observables for GLM-5.3-Flash."""
    layers = "model.language_model.layers."
    probes = (
        layers + "*.self_attn.q_proj.weight", layers + "*.self_attn.q_b_proj.weight",
        layers + "*.mlp.experts.down_proj", "lm_head.weight",
    )
    return ModelValidationSpec(
        module_cases=(
            ModuleParityCase("packed_kda", layers + "0.self_attn", _candidate, _reference_kda,
                             _kda_inputs, _copy_weights, required_parameter_patterns=("conv1d.weight",),
                             required_dtypes=("float32", "bfloat16")),
            ModuleParityCase("nope_kpool", layers + "3.self_attn", _candidate, _reference_nope,
                             _nope_inputs, _copy_weights, required_parameter_patterns=("kv_b_proj.weight",),
                             required_dtypes=("float32", "bfloat16")),
        ),
        parameter_probes=tuple(ParameterProbeSpec(match) for match in probes) + (
            ParameterProbeSpec(layers + "*.eh_proj.weight", required=False),
            ParameterProbeSpec(layers + "*.self_attn.indexer.index_kpool_compress_gate", required=False),
        ),
        state_invariants=(StateInvariantSpec("released_crop_roles", _train_structure, phase="structure"),),
        checkpoint=CheckpointValidationSpec(),
        data=DataValidationSpec(
            required_forward_fields=("input_ids", "shift_labels"),
            cp_replicated_forward_fields=("mtp_counts",),
            labels_are_shifted=True,
        ),
        topology_constraints=(TopologyConstraint("GLM CP head divisibility", _trainer_topology,
                                                  "Use TP1, PP1 and CP1/CP2 for the validation crop."),),
    )
