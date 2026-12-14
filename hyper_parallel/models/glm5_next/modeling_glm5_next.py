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
"""Native HF Glm5Next composition with compact sparse attention metadata."""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
from inspect import signature
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration as HFGlm5NextForConditionalGeneration,
    Glm5NextModel as HFGlm5NextModel, Glm5NextPreTrainedModel,
    Glm5NextTextModel as HFGlm5NextTextModel, Glm5NextTextForgetGate, Glm5NextTextMoE, Glm5NextVisionModel,
)

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.modules import GroupedExperts, KPoolSparseAttention
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import KPoolIndexer
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule, moe_token_unpermute,
)
from hyper_parallel.models.materialization import register_rebuildable_buffer

from . import TRAINING_ARCHITECTURE
from .components.linear_attention import GlmKimiDeltaAttention
from .components.mhc import Glm5NextFusedDecoderLayer
from .components.mtp import Glm5NextMTP

_HF_FORWARD = signature(HFGlm5NextForConditionalGeneration.forward)


def load_config(pretrained_model_name_or_path: str, *, linear_attention_backend: str = "eager",
                mhc_backend: str = "eager", indexer_loss_coeff: float = 0.0,
                mtp_weight: float = 0.0, kpool_layout: str = "expanded") -> Glm5NextConfig:
    """Load a local HF config and apply training options absent from its schema.

    Args:
        pretrained_model_name_or_path: Directory or JSON file containing the HF config.
        linear_attention_backend: Local KDA kernel used both with and without CP.
        mhc_backend: Hyper-connection implementation.
        kpool_layout: HF-style expanded KV or absorbed MLA for the sparse kernel.
        mtp_weight: Auxiliary prediction weight. Zero omits the extra decoder.
        indexer_loss_coeff: Weight of the sparse indexer distillation objective.
    """
    config = Glm5NextConfig.from_pretrained(pretrained_model_name_or_path, local_files_only=True)
    config.architectures = [TRAINING_ARCHITECTURE]
    config.text_config.linear_attention_backend = linear_attention_backend
    config.text_config.mhc_backend = mhc_backend
    config.text_config.kpool_layout = kpool_layout
    config.text_config.indexer_loss_coeff = indexer_loss_coeff
    config.text_config.mtp_weight = mtp_weight
    config.text_config.use_cache = False
    return config


def _restore_expert_tokens(values: torch.Tensor, indices: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """Keep FP32 routing decisions and match the fused backward's input dtypes."""
    return moe_token_unpermute(values.contiguous(), indices.int(), probs.to(values.dtype).contiguous())


class Glm5NextTextModel(HFGlm5NextTextModel):
    """Keep the HF decoder and forward document boundaries to the attention family."""

    def __init__(self, config: Any) -> None:
        """Build the HF layer tree, optionally binding fused mHC equations."""
        super().__init__(config)
        config.use_cache = False
        config.linear_attention_backend = getattr(config, "linear_attention_backend", "eager")
        config.kpool_layout = getattr(config, "kpool_layout", "expanded")
        for layer in self.layers:
            if layer.block_type == "linear_attention":
                layer.self_attn = GlmKimiDeltaAttention(module=layer.self_attn, backend=config.linear_attention_backend)
            else:
                layer.self_attn = KPoolSparseAttention(
                    module=layer.self_attn, indexer_loss_coeff=getattr(config, "indexer_loss_coeff", 0.0),
                )
        backend = getattr(config, "mhc_backend", "eager")
        if backend not in ("eager", "cann"):
            raise ValueError("GLM mhc_backend must be eager or cann")
        if backend == "cann":
            self.layers = nn.ModuleList(Glm5NextFusedDecoderLayer(layer) for layer in self.layers)

        if getattr(config, "mtp_weight", 0.0):
            if getattr(config, "num_nextn_predict_layers", 1) != 1:
                raise ValueError("GLM MTP requires exactly one next-token prediction layer")
            self.layers.append(Glm5NextMTP(config))
            self.post_init()

        if getattr(config, "use_grouped_experts", True):
            for layer in self.layers:
                if isinstance(layer.mlp, Glm5NextTextMoE):
                    experts = GroupedExperts(module=layer.mlp.experts, context={"num_layers": config.num_hidden_layers})
                    experts.config = replace(experts.config, token_restore=_restore_expert_tokens)
                    layer.mlp.experts = experts

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Preserve HF's decay initialization after sharded meta materialization."""
        if isinstance(module, KPoolIndexer):
            module.index_kpool_compress_ape.zero_()
            module.index_kpool_compress_gate.fill_(1)
            return
        if isinstance(module, GroupedExpertsModule):
            module.gate_up_proj.normal_(std=self.config.initializer_range)
            module.down_proj.normal_(std=self.config.initializer_range)
            return
        if isinstance(module, Glm5NextTextForgetGate):
            if module.safe_gate_lower_bound is not None:
                module.A_log.zero_()
            else:
                module.A_log.uniform_(1.0, 16.0)
                decay = module.A_log.to_local() if hasattr(module.A_log, "to_local") else module.A_log
                decay.log_()
            module.dt_bias.uniform_(math.log(1e-3), math.log(1e-1))
            # These elementwise transforms need no collective. Apply them to the
            # local shard; expm1 has no Hyper DTensor dispatch registration.
            bias = module.dt_bias.to_local() if hasattr(module.dt_bias, "to_local") else module.dt_bias
            dt = bias.exp().clamp_min(1e-4)
            bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            return
        super()._init_weights(module)

    def forward(self, *args: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        """Bypass dense mask construction only for the integrated sparse text path."""
        boundaries = ("actual_seq_len", "cu_seq_lens", "cu_seq_lens_q", "cu_seq_lens_k")
        if any(kwargs.get(name) is not None for name in boundaries) and "linear_attention" in self.config.layer_types:
            raise ValueError("Packed recurrent-layer reset has not been integrated")
        if attention_mask is not None:
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
                raise ValueError("GLM training expects a two-dimensional token mask")
            torch._assert_async((attention_mask == 1).all(), "GLM training requires unpadded sequences")
        if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("Sparse training does not support KV cache")
        attention_mask = dict.fromkeys(self.config.layer_types)
        # These belong to the enclosing HF LM loss, not attention or its kernels.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        capture = kwargs.pop("mtp_states", None)
        outputs = super().forward(*args, attention_mask=attention_mask, **kwargs)
        if capture is not None:
            capture.update(hidden=outputs[0], embeddings=kwargs["inputs_embeds"])
        return outputs


class Glm5NextModel(HFGlm5NextModel):
    """Preserve the vision/text composition and specialize only the text decoder."""

    def __init__(self, config: Any) -> None:
        """Construct each HF submodel once, preserving checkpoint paths."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.visual = Glm5NextVisionModel._from_config(config.vision_config)
        rotary = self.visual.rotary_pos_emb
        with torch.device("cpu"):
            frequencies, _ = rotary.compute_axial_rope_parameters(config.vision_config)
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(rotary, name, value=frequencies)
        self.language_model = Glm5NextTextModel._from_config(config.text_config)
        self.post_init()


class Glm5NextForConditionalGeneration(HFGlm5NextForConditionalGeneration):
    """Retain the HF LM and multimodal forward; packed support currently covers text."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the native-model API.

        Args:
            config: Composite GLM configuration.
            **kwargs: Transformers construction options such as dtype.
        """
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Use the original HF parameter names and initialization lifecycle."""
        # Skip the stock constructor: it would allocate a second vision/text tree.
        Glm5NextPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        for name in ("linear_attention_backend", "mhc_backend", "indexer_loss_coeff", "mtp_weight", "kpool_layout"):
            if hasattr(config, name):
                setattr(config.text_config, name, getattr(config, name))
        self.mtp_weight = getattr(config.text_config, "mtp_weight", 0.0)
        if not math.isfinite(self.mtp_weight) or self.mtp_weight < 0:
            raise ValueError("mtp_weight must be finite and nonnegative")
        self.model = Glm5NextModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False,
                                 dtype=self.model.language_model.embed_tokens.weight.dtype)
        self.router_aux_loss_coef = config.text_config.router_aux_loss_coef
        self.num_experts = config.text_config.num_local_experts
        self.num_experts_per_tok = config.text_config.num_experts_per_tok
        self.post_init()

    @wraps(HFGlm5NextForConditionalGeneration.forward)
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Preserve the HF call and add one auxiliary loss only during labeled training."""
        next_ids = kwargs.pop("mtp_input_ids", None)
        targets = kwargs.pop("mtp_labels", None)
        counts = kwargs.pop("mtp_counts", None)
        if not self.training or not self.mtp_weight:
            return super().forward(*args, **kwargs)
        labels = kwargs.get("labels")
        if args and labels is None:
            labels = _HF_FORWARD.bind(self, *args, **kwargs).arguments.get("labels")
        if labels is None:
            return super().forward(*args, **kwargs)
        unsupported = ("actual_seq_len", "cu_seq_lens", "cu_seq_lens_q", "cu_seq_lens_k", "num_items_in_batch")
        if any(kwargs.get(key) is not None for key in unsupported):
            raise ValueError("GLM MTP expects continuous rows with token-weighted local loss")
        return_dict = kwargs.pop("return_dict", self.config.return_dict)
        # Capture only this invocation's final hidden state and fused input, without retaining all layers.
        states = {}
        outputs = super().forward(*args, **kwargs, mtp_states=states, return_dict=True)
        language = self.model.language_model
        shifted = kwargs.get("shift_labels")
        if all(value is None for value in (targets, next_ids, counts)):
            if getattr(language.layers[-1].self_attn, "cp_context", None) is not None:
                raise ValueError("GLM MTP under CP requires globally aligned Glm5NextBatch inputs")
            source, offset = (labels, 2) if shifted is None else (shifted, 1)
            targets = F.pad(source, (0, offset), value=-100)[:, offset:]
            next_embedding = F.pad(states["embeddings"][:, 1:], (0, 0, 0, 1))
            denominator = targets.ne(-100).sum().clamp_min(1)
        else:
            if any(value is None for value in (targets, next_ids, counts, shifted)):
                raise ValueError("Provide shift_labels, mtp_input_ids, mtp_labels and mtp_counts together")
            next_embedding = language.embed_tokens(next_ids)
            # Trainer weights each rank by its LM tokens. Convert that weight to a global MTP mean.
            lm_total, mtp_total = counts.float().clamp_min(1).unbind()
            denominator = shifted.ne(-100).sum().clamp_min(1) * mtp_total / lm_total
        prediction = language.layers[-1](states["hidden"], next_embedding)
        loss_sum = chunked_cross_entropy(prediction, targets.contiguous(), self.lm_head.weight, chunk_size=256)
        outputs.loss = outputs.loss + self.mtp_weight * loss_sum / denominator
        return outputs if return_dict else outputs.to_tuple()
