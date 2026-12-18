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
"""Pluggable SigLIP2 multimodal shell for the 12B PlaceHolder language backbone.

Text backbone contract required by :class:`PlaceHolderVLModel`:
- ``get_input_embeddings()`` returning the token embedding module.
- ``forward(input_ids=None, inputs_embeds=..., position_ids=..., attention_mask=..., **kwargs)``
  accepting merged 3D ``inputs_embeds`` of shape ``[B, S, hidden_size]``; any cMHC
  multi-stream expansion (e.g. ``num_residual_streams=4``) must occur inside
  ``language_model.forward`` *after* receiving ``inputs_embeds``.
- ``self.gradient_checkpointing = False`` and decoder blocks stored in ``self.layers``
  (``nn.ModuleList``) for HyperParallel activation-checkpoint discovery.
- Optional MTP module must consume the shifted merged ``inputs_embeds`` supplied by
  :class:`PlaceHolderForConditionalGeneration` rather than re-embedding raw ``input_ids``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils import _pytree

from hyper_parallel.components.modules.vision import (
    PluggableVisionModule,
    build_vision_module,
    merge_visual_embeddings,
)
from hyper_parallel.models.place_holder.configuration_place_holder_vl import PlaceHolderVLConfig


_TEXT_BACKBONE_FACTORY: Callable[[Any], nn.Module] | None = None
_MTP_BACKBONE_FACTORY: Callable[[Any], nn.Module] | None = None


def register_place_holder_text_backbone(factory: Callable[[Any], nn.Module] | None) -> None:
    """Register (or clear with ``None``) the 12B text backbone constructor."""
    global _TEXT_BACKBONE_FACTORY  # pylint: disable=global-statement
    _TEXT_BACKBONE_FACTORY = factory


def register_place_holder_mtp_backbone(factory: Callable[[Any], nn.Module] | None) -> None:
    """Register (or clear with ``None``) the optional 12B NextN/MTP head constructor."""
    global _MTP_BACKBONE_FACTORY  # pylint: disable=global-statement
    _MTP_BACKBONE_FACTORY = factory


class PlaceHolderVLOutput(OrderedDict):
    """HF-ModelOutput-compatible container traversable by ``tree_flatten`` (FSDP2 / Trainer)."""

    def __init__(
        self,
        *,
        loss: Tensor | None = None,
        logits: Tensor | None = None,
        last_hidden_state: Tensor | None = None,
        mtp_loss: Tensor | None = None,
    ) -> None:
        super().__init__()
        self["loss"] = loss
        self["logits"] = logits
        self["last_hidden_state"] = last_hidden_state
        self["mtp_loss"] = mtp_loss

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("loss", "logits", "last_hidden_state", "mtp_loss"):
            self[name] = value
        else:
            super().__setattr__(name, value)


_pytree.register_pytree_node(
    PlaceHolderVLOutput,
    lambda out: ([out["loss"], out["logits"], out["last_hidden_state"], out["mtp_loss"]], None),
    lambda values, _: PlaceHolderVLOutput(
        loss=values[0],
        logits=values[1],
        last_hidden_state=values[2],
        mtp_loss=values[3],
    ),
)


def _extract_last_hidden_state(text_output: Any) -> Tensor:
    """Read ``last_hidden_state`` from a Tensor, tuple, or ModelOutput-like object."""
    if isinstance(text_output, Tensor):
        return text_output
    if hasattr(text_output, "last_hidden_state"):
        return text_output.last_hidden_state
    if isinstance(text_output, tuple) and text_output:
        return text_output[0]
    raise TypeError(f"unsupported PlaceHolder text backbone output type: {type(text_output).__name__}")


class PlaceHolderVLModel(nn.Module):
    """Composite 12B multimodal backbone mounting ``self.visual`` before ``self.language_model``."""

    def __init__(
        self,
        config: PlaceHolderVLConfig,
        *,
        text_model_factory: Callable[[Any], nn.Module] | None = None,
    ) -> None:
        """Build the optional pluggable vision composite and the 12B language backbone."""
        super().__init__()
        self.config = config
        factory = text_model_factory or _TEXT_BACKBONE_FACTORY
        if factory is None:
            raise RuntimeError(
                "PlaceHolderVLModel requires a 12B text backbone factory registered via "
                "register_place_holder_text_backbone(...) or passed as text_model_factory"
            )

        # Register visual before language_model so FSDP prefetch and flattened checkpoint layer
        # numbering place vision layers [0..L_vis-1] ahead of text layers [L_vis..].
        if config.vision_config is not None:
            self.visual: PluggableVisionModule | None = build_vision_module(
                config.vision_config,
                llm_hidden_size=int(config.text_config.hidden_size),
            )
        else:
            self.visual = None
        self.language_model = factory(config.text_config)

    def get_input_embeddings(self) -> nn.Module:
        """Expose the language model token embedding table."""
        return self.language_model.get_input_embeddings()

    def _should_force_dummy_vision(self) -> bool:
        """Keep autograd connected on all-empty batches when language is frozen and vision trains."""
        if self.visual is None:
            return False
        return (
            self.visual.has_trainable_params()
            and not any(param.requires_grad for param in self.language_model.parameters())
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        pixel_values: Tensor | None = None,
        image_grid_hw: Tensor | None = None,
        encoder_parallel_plan: Any | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        """Encode images, merge visual rows into ``inputs_embeds``, and run the 12B decoder.

        Returns:
            Tuple ``(last_hidden_state, merged_inputs_embeds)``.
        """
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("either input_ids or inputs_embeds must be provided")
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if self.visual is None:
            if pixel_values is not None or image_grid_hw is not None:
                raise ValueError("pixel_values/image_grid_hw supplied to text-only PlaceHolderVLModel")
            merged_embeds = inputs_embeds
        else:
            vis_out = self.visual(
                pixel_values,
                image_grid_hw,
                encoder_parallel_plan=encoder_parallel_plan,
                force_dummy_on_empty=self._should_force_dummy_vision(),
            )
            if input_ids is not None:
                merged_embeds = merge_visual_embeddings(
                    inputs_embeds,
                    input_ids,
                    vis_out.features,
                    self.config.image_token_id,
                    grad_anchor=vis_out.grad_anchor,
                )
            elif vis_out.grad_anchor is not None:
                merged_embeds = inputs_embeds + vis_out.grad_anchor.to(dtype=inputs_embeds.dtype) * 0.0
            else:
                merged_embeds = inputs_embeds

        if position_ids is None:
            batch_size, seq_len = merged_embeds.shape[:2]
            position_ids = (
                torch.arange(seq_len, dtype=torch.long, device=merged_embeds.device)
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        text_output = self.language_model(
            input_ids=None,
            inputs_embeds=merged_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        return _extract_last_hidden_state(text_output), merged_embeds


class PlaceHolderForConditionalGeneration(nn.Module):
    """Conditional-generation wrapper combining 12B :class:`PlaceHolderVLModel` with ``lm_head``."""

    def __init__(
        self,
        config: PlaceHolderVLConfig,
        *,
        text_model_factory: Callable[[Any], nn.Module] | None = None,
        mtp_factory: Callable[[Any], nn.Module] | None = None,
    ) -> None:
        """Construct the composite model, LM head, and optional MTP predictor."""
        super().__init__()
        self.config = config
        self.model = PlaceHolderVLModel(config, text_model_factory=text_model_factory)
        self.lm_head = nn.Linear(
            int(config.text_config.hidden_size),
            int(config.text_config.vocab_size),
            bias=False,
        )
        resolved_mtp_factory = mtp_factory or _MTP_BACKBONE_FACTORY
        num_mtp = int(getattr(config.text_config, "num_nextn_predict_layers", 0) or 0)
        self.mtp: nn.Module | None = (
            resolved_mtp_factory(config.text_config)
            if num_mtp > 0 and resolved_mtp_factory is not None
            else None
        )
        self.init_weights()

    @classmethod
    def from_config(
        cls,
        config: PlaceHolderVLConfig | Any,
        *,
        text_model_factory: Callable[[Any], nn.Module] | None = None,
        mtp_factory: Callable[[Any], nn.Module] | None = None,
        **kwargs: Any,
    ) -> "PlaceHolderForConditionalGeneration":
        """Instantiate from a :class:`PlaceHolderVLConfig` or compatible config mapping."""
        del kwargs
        resolved = config if isinstance(config, PlaceHolderVLConfig) else PlaceHolderVLConfig.from_dict(
            config.to_dict() if hasattr(config, "to_dict") else dict(config)
        )
        return cls(resolved, text_model_factory=text_model_factory, mtp_factory=mtp_factory)

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize vision module and LM head while respecting text backbone init."""
        if self.model.visual is not None:
            self.model.visual.init_weights()
        std = float(getattr(self.config.text_config, "initializer_range", 0.02))
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def get_input_embeddings(self) -> nn.Module:
        """Expose token embeddings for framework utilities."""
        return self.model.get_input_embeddings()

    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        pixel_values: Tensor | None = None,
        image_grid_hw: Tensor | None = None,
        encoder_parallel_plan: Any | None = None,
        **kwargs: Any,
    ) -> PlaceHolderVLOutput:
        """Run forward pass, causal LM FP32 cross-entropy loss, and optional MTP loss."""
        hidden_states, merged_embeds = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_hw=image_grid_hw,
            encoder_parallel_plan=encoder_parallel_plan,
            **kwargs,
        )
        logits = self.lm_head(hidden_states.to(dtype=self.lm_head.weight.dtype))
        loss: Tensor | None = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].float().reshape(-1, logits.shape[-1])
            shift_labels = labels[..., 1:].reshape(-1)
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

        mtp_loss: Tensor | None = None
        if self.mtp is not None and labels is not None:
            # Pass fused visual-text embeddings rather than raw input_ids so image tokens are preserved.
            mtp_loss = self.mtp(
                hidden_states=hidden_states,
                merged_inputs_embeds=merged_embeds,
                labels=labels,
                lm_head=self.lm_head,
            )
            if mtp_loss is not None and loss is not None:
                loss = loss + mtp_loss.float()

        return PlaceHolderVLOutput(
            loss=loss,
            logits=logits,
            last_hidden_state=hidden_states,
            mtp_loss=mtp_loss,
        )


__all__ = [
    "PlaceHolderForConditionalGeneration",
    "PlaceHolderVLModel",
    "PlaceHolderVLOutput",
    "register_place_holder_mtp_backbone",
    "register_place_holder_text_backbone",
]
