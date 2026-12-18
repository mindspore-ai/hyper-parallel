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
"""Unit tests for 3-way independent modality freezing (vision, projector, language)."""

from __future__ import annotations

import itertools
import unittest

import torch
from torch import nn

from hyper_parallel.components.modules.vision import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
    compute_image_token_count,
    get_default_vlm_freeze_groups,
)
from hyper_parallel.models.freezing import apply_parameter_freezing
from hyper_parallel.models.place_holder import (
    PlaceHolderForConditionalGeneration,
    PlaceHolderVLConfig,
)


class _ToyTextBackbone(nn.Module):
    """Minimal text decoder satisfying the PlaceHolderVLModel backbone contract."""

    def __init__(self, text_config) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(text_config.vocab_size, text_config.hidden_size)
        self.layers = nn.ModuleList([
            nn.Linear(text_config.hidden_size, text_config.hidden_size)
            for _ in range(text_config.num_hidden_layers)
        ])

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, **kwargs):
        del input_ids, attention_mask, position_ids, kwargs
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = hidden + torch.tanh(layer(hidden))
        return hidden


def _build_toy_vlm() -> PlaceHolderForConditionalGeneration:
    cfg = PlaceHolderVLConfig(
        text_config={
            "hidden_size": 24,
            "vocab_size": 64,
            "num_hidden_layers": 2,
            "initializer_range": 0.02,
        },
        vision_config=Siglip2VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=4,
            position_embedding_size=4,
            attention_backend="sdpa",
            sync_empty_vision_rank=False,
            projector=PerceptionProjectorConfig(
                spatial_merge_size=2,
                mlp_hidden_size=20,
                output_hidden_size=24,
                use_image_newline=True,
            ),
        ),
        image_token_id=63,
    )
    return PlaceHolderForConditionalGeneration(cfg, text_model_factory=_ToyTextBackbone)


class TestModalityFreezeConfig(unittest.TestCase):
    """Verify all 8 (vision, projector, language) freeze combinations and validation errors."""

    def test_all_eight_freeze_combinations(self):
        """Check requires_grad, gradient flow, and all-frozen rejection across all 8 states."""
        for freeze_vis, freeze_proj, freeze_lang in itertools.product((False, True), repeat=3):
            model = _build_toy_vlm()
            groups = get_default_vlm_freeze_groups(model)
            freeze_map = {
                "vision": freeze_vis,
                "projector": freeze_proj,
                "language": freeze_lang,
            }
            if freeze_vis and freeze_proj and freeze_lang:
                with self.assertRaises(ValueError):
                    apply_parameter_freezing(model, freeze_map, freeze_groups_override=groups)
                continue

            apply_parameter_freezing(model, freeze_map, freeze_groups_override=groups)
            model.train(True)

            # Verify exact requires_grad flags per modality.
            self.assertEqual(
                all(not p.requires_grad for p in model.model.visual.vision_tower.parameters()),
                freeze_vis,
            )
            self.assertEqual(
                all(not p.requires_grad for p in model.model.visual.projector.parameters()),
                freeze_proj,
            )
            lang_params = list(model.model.language_model.parameters()) + list(model.lm_head.parameters())
            self.assertEqual(all(not p.requires_grad for p in lang_params), freeze_lang)

            # Run a multimodal forward/backward step and confirm grads only appear on unfrozen groups.
            grid = [(4, 4)]
            vis_tokens = compute_image_token_count(4, 4, 2, use_image_newline=True)
            seq_len = vis_tokens + 4
            input_ids = torch.randint(0, 60, (1, seq_len))
            input_ids[0, 1:1 + vis_tokens] = 63
            labels = torch.randint(0, 60, (1, seq_len))
            labels[0, 1:1 + vis_tokens] = -100
            pixels = torch.randn(16, 3, 4, 4)

            out = model(input_ids=input_ids, labels=labels, pixel_values=pixels, image_grid_hw=grid)
            self.assertTrue(out.loss.requires_grad)
            out.loss.backward()

            vis_has_grad = any(p.grad is not None for p in model.model.visual.vision_tower.parameters())
            proj_has_grad = any(p.grad is not None for p in model.model.visual.projector.parameters())
            lang_has_grad = any(p.grad is not None for p in lang_params)
            self.assertEqual(vis_has_grad, not freeze_vis)
            self.assertEqual(proj_has_grad, not freeze_proj)
            self.assertEqual(lang_has_grad, not freeze_lang)

    def test_stage1_empty_text_only_batch_keeps_backward_valid(self):
        """Stage 1 (frozen vision + frozen language) with zero images still runs backward safely."""
        model = _build_toy_vlm()
        groups = get_default_vlm_freeze_groups(model)
        apply_parameter_freezing(
            model,
            {"vision": True, "projector": False, "language": True},
            freeze_groups_override=groups,
        )
        input_ids = torch.randint(0, 60, (1, 8))
        labels = torch.randint(0, 60, (1, 8))
        out = model(input_ids=input_ids, labels=labels, pixel_values=None, image_grid_hw=None)
        self.assertTrue(out.loss.requires_grad)
        out.loss.backward()
        for param in model.model.visual.projector.parameters():
            self.assertIsNotNone(param.grad)
            self.assertEqual(param.grad.abs().max().item(), 0.0)

    def test_glob_backwards_compatibility_and_validation_errors(self):
        """Verify legacy glob freezing still works and malformed group configs raise loudly."""
        model = _build_toy_vlm()
        apply_parameter_freezing(model, "model.visual*")
        self.assertTrue(all(not p.requires_grad for p in model.model.visual.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.model.language_model.parameters()))

        model2 = _build_toy_vlm()
        groups = get_default_vlm_freeze_groups(model2)
        with self.assertRaises(ValueError):
            apply_parameter_freezing(model2, {"vit": True}, freeze_groups_override=groups)
        with self.assertRaises(TypeError):
            apply_parameter_freezing(model2, {"vision": "yes"}, freeze_groups_override=groups)
        with self.assertRaises(ValueError):
            apply_parameter_freezing(model2, ["nonexistent.module*"])


if __name__ == "__main__":
    unittest.main()
