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
"""Pinned remote Kimi architecture construction with the current HF weight-tying lifecycle."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_outputs import CausalLMOutputWithPast

from hyper_parallel.models.kimi_k3.components.quantile_balancing import (
    KimiQuantileBalancer,
    commit_kimi_quantile_balancing,
)
from hyper_parallel.models.kimi_k3.packed_runtime import use_router_padding_mask
from hyper_parallel.models.kimi_k3.source_compat import (
    initialize_sharded_embedding,
    kimi_fla_source_import_compat,
    prepare_attention_residual_protocol,
    prepare_model_import,
    prepare_training_mask_protocol,
    prepare_training_initialization,
    configure_attention_residual_backend,
)


class KimiK3ModelFactory:
    """Construct the released architecture while retaining model-owned lifecycle compatibility."""

    @staticmethod
    def from_config(config: Any, **kwargs: Any) -> nn.Module:
        """Resolve pinned local modeling source and preserve HF's weight-tying arguments.

        This changes construction metadata only. The released architecture owns
        multimodal fusion, language/vision execution and its ordinary outputs.
        """
        prepare_model_import()
        mapping = getattr(config, "auto_map", {})
        source_reference = mapping.get("AutoModelForCausalLM") or mapping.get("AutoModel")
        if not source_reference:
            raise ValueError("Kimi K3 config must declare its pinned modeling source")
        with kimi_fla_source_import_compat():
            source_class = get_class_from_dynamic_module(
                source_reference, config._name_or_path, local_files_only=True
            )

        prepare_training_initialization(source_class)
        prepare_training_mask_protocol(source_class)
        prepare_attention_residual_protocol(source_class)

        class KimiK3ForConditionalGeneration(source_class):
            """Keep current HF construction lifecycle around the released architecture."""

            def _init_weights(self, module: nn.Module) -> None:
                """Initialize training-only bare state omitted by the released inference initializer."""
                std = getattr(self.config, "initializer_range", self.config.text_config.initializer_range)
                if initialize_sharded_embedding(module, std):
                    return
                super()._init_weights(module)
                if type(module).__name__ == "KimiDeltaAttention":
                    with torch.no_grad():
                        module.A_log.copy_(module.A_log.uniform_(1, 16).log())
                        module.dt_bias.zero_()
                elif type(module).__name__ == "KimiRMSNorm":
                    nn.init.ones_(module.weight)
                elif type(module).__name__ == "Learnable2DInterpPosEmbDivided_fixed":
                    nn.init.normal_(module.weight)
                elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
                    module.reset_parameters()

            def forward(
                self,
                *args: Any,
                shift_labels: torch.Tensor | None = None,
                router_padding_mask: torch.Tensor | None = None,
                packed_sequence_info: Any = None,
                cu_seq_lens_q: tuple[int, ...] | None = None,
                cu_seq_lens_k: tuple[int, ...] | None = None,
                image_feature_indices: torch.Tensor | None = None,
                **kwargs: Any,
            ) -> Any:
                """Forward Trainer targets and packed metadata to their source consumers."""
                if shift_labels is None and packed_sequence_info is None:
                    grid = kwargs.get("grid_thws")
                    if grid is not None:
                        kwargs["grid_thws"] = grid.cpu()
                    return super().forward(*args, **kwargs)
                if args:
                    raise ValueError("Prepared K3 batches require keyword token inputs")
                if image_feature_indices is not None:
                    kwargs["inputs_embeds"] = self._embed_packed_media(kwargs, image_feature_indices)
                elif kwargs.get("pixel_values") is not None:
                    raise ValueError("Prepared K3 images require packed image feature indices")
                return self._forward_prepared(
                    shift_labels, packed_sequence_info, cu_seq_lens_q, cu_seq_lens_k, kwargs, router_padding_mask,
                )

            def _forward_prepared(self, shift_labels: Any, sequence_info: Any, query_lengths: Any,
                                  key_lengths: Any, inputs: dict[str, Any],
                                  padding: torch.Tensor | None) -> CausalLMOutputWithPast:
                """Run the source decoder, family LM head and shifted-target objective."""
                labels = inputs.pop("labels", None)
                inputs.pop("return_dict", None)
                if shift_labels is None and labels is not None:
                    shift_labels = F.pad(labels[..., 1:], (0, 1), value=-100)
                    if sequence_info is not None:
                        if sequence_info.start or sequence_info.end != sequence_info.global_offsets[-1]:
                            raise ValueError("CP requires shift_labels aligned before sequence sharding")
                        ends = [offset - 1 for offset in sequence_info.global_offsets[1:]]
                        shift_labels[..., ends] = -100
                if sequence_info is not None:
                    # The collator isolates any alignment padding as a separate document.
                    attention_mask = inputs.pop("attention_mask", None)
                    if padding is None and attention_mask is not None and attention_mask.ndim == 2:
                        padding = ~attention_mask.bool()
                    inputs.update(packed_sequence_info=sequence_info, cu_seq_lens_q=query_lengths,
                                  cu_seq_lens_k=key_lengths)
                with use_router_padding_mask(padding):
                    body = self.language_model.model(**inputs)
                logits = self.language_model.lm_head(body.last_hidden_state)
                loss = None
                if shift_labels is not None:
                    num_targets = shift_labels.ne(-100).sum().clamp_min(1)
                    loss = self.loss_function(
                        logits, labels, self.config.text_config.vocab_size,
                        shift_labels=shift_labels, num_items_in_batch=num_targets,
                    )
                return CausalLMOutputWithPast(
                    logits=logits, loss=loss, past_key_values=body.past_key_values,
                    hidden_states=body.hidden_states, attentions=body.attentions,
                )

            def _embed_packed_media(self, inputs: dict[str, Any], feature_indices: torch.Tensor) -> torch.Tensor:
                """Insert projected image rows into the local decoder token slice."""
                ids = inputs.pop("input_ids")
                embeds = self.get_input_embeddings()(ids)
                grid = inputs.pop("image_grid_thw", None)
                pixels = inputs.pop("pixel_values", None)
                inputs.pop("image_token_starts", None)
                inputs.pop("image_batch_indices", None)
                if grid is None:
                    # Match the visual FSDP collectives on ranks receiving a text-only VLM batch.
                    vision = self.config.vision_config
                    height, width = vision.merge_kernel_size
                    grid = torch.tensor([[1, height, width]], device="cpu")
                    pixels = embeds.new_zeros((height * width, 3, vision.patch_size, vision.patch_size))
                features = torch.cat(self.mm_projector(self._extract_image_features(pixels, grid.cpu())), dim=0)
                feature_indices = feature_indices.to(features.device)
                visual = features.index_select(0, feature_indices.clamp_min(0)).view_as(embeds)
                return torch.where(feature_indices.view(1, -1, 1) >= 0, visual.to(embeds.dtype), embeds)

            def after_optimizer_step(self) -> None:
                """Apply QB after the Trainer has completed the model update."""
                commit_kimi_quantile_balancing(self)

            def training_state_dict(self) -> dict[str, Any]:
                """Save QB counters at the Trainer's completed-step checkpoint boundary."""
                return {name: module.quantile_balancer.update_count for name, module in self.named_modules()
                        if isinstance(getattr(module, "quantile_balancer", None), KimiQuantileBalancer)}

            def load_training_state_dict(self, state: dict[str, Any]) -> None:
                """Restore QB counters after loading the checkpointed router biases."""
                if set(state) != set(self.training_state_dict()):
                    raise ValueError("K3 QB checkpoint does not match the decoder layers")
                for name, count in state.items():
                    self.get_submodule(name).quantile_balancer.load_state_dict(
                        {"update_count": count, "required_bias_histogram": None},
                    )

            def tie_weights(self, *args: Any, **options: Any) -> Any:
                """Delegate current HF tying options to the actual causal language model."""
                return self.language_model.tie_weights(*args, **options)

        kwargs.pop("trust_remote_code", None)
        attention = kwargs.get("attn_implementation", "eager")
        result = KimiK3ForConditionalGeneration._from_config(config, **kwargs)
        result.language_model.config._hp_k3_training = True
        result.language_model.config._attn_implementation = attention
        result.language_model.model._use_flash_attention_2 = attention == "flash_attention_2"
        configure_attention_residual_backend(result, config)
        return result
