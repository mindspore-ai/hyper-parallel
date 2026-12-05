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
"""Kimi K2.6 model composition and post-media decoder CP input ownership."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.models.kimi_k25.modeling_kimi_k25 import (
    Kimi_K25ForConditionalGeneration as HFMultimodalModel,
    Kimi_K25Model as HFMultimodalCore,
    Kimi_K25PreTrainedModel,
    Kimi_K25VisionModel,
    Kimi_K25MultimodalProjection,
)
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Model
from hyper_parallel.models.kimi_k26.adapter import KIMI_MODEL_TYPES


def _cp_padding_mask(attention_mask: torch.Tensor | None, hidden: torch.Tensor) -> torch.Tensor:
    """Pass global token validity through HF without materializing a causal Q/K matrix."""
    batch, length = hidden.shape[:2]
    if attention_mask is None:
        return torch.ones((1, 1, 1, length), dtype=torch.bool, device=hidden.device)
    if (attention_mask.ndim != 2 or attention_mask.shape[0] not in (1, batch)
            or attention_mask.shape[1] != length):
        raise ValueError("Kimi CP requires a global padding mask shaped [1 or batch, sequence]")
    # HF preserves 4D masks instead of constructing a mask from the local Q length.
    # The singleton Q axis identifies padding; the MLA kernel still applies causality.
    return attention_mask.to(device=hidden.device, dtype=torch.bool)[:, None, None, :]


# HF leaves optional position-resize APIs unimplemented; retain the source contract.
class KimiLanguageModel(DeepseekV3Model):  # pylint: disable=abstract-method
    """Retain the HF decoder while owning its post-media sequence-partition call protocol."""

    cp_size = 1
    cp_rank = 0

    def bind_context_parallel(self, cp_size: int, cp_rank: int) -> None:
        """Bind decoder coordinates once without replacing any instance forward."""
        if (isinstance(cp_size, bool) or not isinstance(cp_size, int) or cp_size < 1
                or isinstance(cp_rank, bool) or not isinstance(cp_rank, int) or not 0 <= cp_rank < cp_size):
            raise ValueError("decoder CP coordinates require positive size and rank within that size")
        if self.cp_size != 1 and (self.cp_size, self.cp_rank) != (cp_size, cp_rank):
            raise ValueError("Kimi language model already has different CP coordinates")
        self.cp_size, self.cp_rank = cp_size, cp_rank

    def _run_language(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the HF-owned decoder after architecture input preparation."""
        return super().forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Partition fully fused media/text embeddings and preserve global positions and padding."""
        # HF forwards shared kwargs to both towers; visual geometry is consumed
        # exclusively by the complete visual family, never by decoder attention.
        kwargs.pop("vision_geometry", None)
        if self.cp_size == 1:
            return self._run_language(*args, **kwargs)
        if args:
            raise TypeError("Kimi CP language-model inputs must be supplied by keyword")
        hidden = kwargs.get("inputs_embeds")
        if hidden is None:
            raise RuntimeError("Kimi CP requires inputs_embeds after the complete media scatter")
        length = hidden.shape[1]
        if length % self.cp_size:
            raise ValueError("Kimi padded sequence length must be divisible by cp_size")
        if (kwargs.get("past_key_values") is not None or kwargs.get("cache") is not None
                or kwargs.get("use_cache")):
            raise ValueError("Kimi CP training does not accept KV cache")
        local_length = length // self.cp_size
        start = self.cp_rank * local_length
        prepared = dict(kwargs)
        prepared["inputs_embeds"] = hidden[:, start:start + local_length]
        positions = kwargs.get("position_ids")
        if positions is None:
            positions = torch.arange(length, device=hidden.device).unsqueeze(0).expand(hidden.shape[0], -1)
        elif (positions.ndim != 2 or positions.shape[0] not in (1, hidden.shape[0])
              or positions.shape[1] != length):
            raise ValueError("Kimi CP position_ids must cover the full fused sequence as [1 or batch, sequence]")
        prepared["position_ids"] = positions[:, start:start + local_length]
        prepared["attention_mask"] = _cp_padding_mask(kwargs.get("attention_mask"), hidden)
        prepared.pop("input_ids", None)
        prepared.pop("past_key_values", None)
        prepared["cache"], prepared["use_cache"] = None, False
        return self._run_language(**prepared)


class KimiMultimodalModel(HFMultimodalCore):  # pylint: disable=abstract-method
    """Compose native vision, decoder and projection without installing forward callbacks."""

    def __init__(self, config: Any) -> None:  # pylint: disable=super-init-not-called
        """Construct each source boundary once in the source initialization order."""
        # Build each child once; the full HF parent would construct a second decoder.
        Kimi_K25PreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        if config.text_config.model_type != "deepseek_v3":
            raise ValueError("Kimi K2.6 native composition requires a DeepseekV3 text configuration")
        self.vision_tower = Kimi_K25VisionModel._from_config(config.vision_config)
        self.language_model = KimiLanguageModel._from_config(config.text_config)
        self.mm_projector = Kimi_K25MultimodalProjection(config)
        self.post_init()

    def forward(self, *args: Any, kimi_cp_coordinates: tuple[int, int] | None = None, **kwargs: Any) -> Any:
        """Bind batch coordinates before running complete media fusion and text sharding."""
        if kimi_cp_coordinates is not None:
            self.language_model.bind_context_parallel(*kimi_cp_coordinates)
        return super().forward(*args, **kwargs)


def bind_context_parallel(model: nn.Module, mesh_context: Any) -> None:
    """Bind the architecture's decoder CP coordinates without rewriting its methods."""
    size, rank = mesh_context.cp_size, mesh_context.cp_rank
    if size == 1:
        return
    if getattr(getattr(model, "config", None), "model_type", None) not in KIMI_MODEL_TYPES:
        raise TypeError(f"Kimi CP requires config.model_type in {KIMI_MODEL_TYPES}")
    language = getattr(getattr(model, "model", None), "language_model", None)
    if not isinstance(language, KimiLanguageModel):
        raise TypeError("Kimi CP requires owned model.model.language_model; build the registered native model")
    language.bind_context_parallel(size, rank)


class KimiK25ForConditionalGeneration(HFMultimodalModel):  # pylint: disable=abstract-method
    """Keep the HF head and forward while constructing the owned decoder boundary."""

    def __init__(self, config: Any) -> None:  # pylint: disable=super-init-not-called
        """Construct each child once, retaining the source parameter names and initialization."""
        # Initialize the shared base so the complete HF child tree is not built twice.
        Kimi_K25PreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = KimiMultimodalModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> KimiK25ForConditionalGeneration:
        """Implement the registered custom-model construction protocol."""
        return cls._from_config(config, **kwargs)
