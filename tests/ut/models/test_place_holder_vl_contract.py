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
"""Unit tests for 12B PlaceHolder VL shell, cMHC/MTP contracts, and adapter spec policies."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules.vision import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
    compute_image_token_count,
)
from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
from hyper_parallel.models.place_holder import (
    PlaceHolderForConditionalGeneration,
    PlaceHolderVLConfig,
)
from hyper_parallel.models.place_holder.place_holder_spec import (
    MODEL_SPEC,
    configure_activation_checkpointing,
    get_freeze_groups,
    get_fsdp_excluded_subtrees,
    get_fsdp_execution_order,
    get_fsdp_wrap_modules,
    model_sharding,
)
from hyper_parallel.models.registry import resolve_model_adapter


class _MockCmhcTextBackbone(nn.Module):
    """Mock 12B text backbone validating 3D input before 4-stream cMHC expansion."""

    def __init__(self, text_config) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.num_streams = int(getattr(text_config, "num_residual_streams", 4))
        self.hidden_size = int(text_config.hidden_size)
        self.embed_tokens = nn.Embedding(int(text_config.vocab_size), self.hidden_size)
        self.layers = nn.ModuleList([
            nn.Linear(self.hidden_size, self.hidden_size)
            for _ in range(int(text_config.num_hidden_layers))
        ])
        self.seen_input_ndim: int | None = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, **kwargs):
        del input_ids, attention_mask, position_ids, kwargs
        self.seen_input_ndim = inputs_embeds.ndim
        # Expand 1 stream -> 4 cMHC residual streams AFTER visual merge.
        streams = inputs_embeds.unsqueeze(2).expand(-1, -1, self.num_streams, -1).clone()
        for layer in self.layers:
            collapsed = streams.mean(dim=2)
            update = torch.tanh(layer(collapsed)).unsqueeze(2)
            streams = streams + update
        return streams.mean(dim=2)


class _MockMtpHead(nn.Module):
    """Mock NextN head verifying it consumes fused visual-text embeddings."""

    def __init__(self, text_config) -> None:
        super().__init__()
        self.proj = nn.Linear(int(text_config.hidden_size) * 2, int(text_config.hidden_size), bias=False)
        self.received_merged_embeds = False

    def forward(self, *, hidden_states, merged_inputs_embeds, labels, lm_head):
        self.received_merged_embeds = merged_inputs_embeds.ndim == 3
        fused = torch.cat([hidden_states[:, :-1], merged_inputs_embeds[:, 1:]], dim=-1)
        logits = lm_head(self.proj(fused))
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )


class TestPlaceHolderVLContract(unittest.TestCase):
    """Verify 12B shell construction, cMHC/MTP invariants, FSDP/AC policies, and registry lookup."""

    def _make_config(self, *, with_vision: bool = True) -> PlaceHolderVLConfig:
        text_cfg = {
            "hidden_size": 32,
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "num_residual_streams": 4,
            "cmhc_enable": True,
            "num_nextn_predict_layers": 1,
            "tie_word_embeddings": False,
        }
        vis_cfg = (
            Siglip2VisionConfig(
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
                    mlp_hidden_size=24,
                    output_hidden_size=32,
                    use_image_newline=True,
                ),
            )
            if with_vision
            else None
        )
        return PlaceHolderVLConfig(text_config=text_cfg, vision_config=vis_cfg, image_token_id=127)

    def test_cmhc_and_mtp_forward_and_policies(self):
        """Verify 3D merge before cMHC, MTP fused-embed handoff, FSDP units, AC, and registry."""
        cfg = self._make_config(with_vision=True)
        model = PlaceHolderForConditionalGeneration(
            cfg,
            text_model_factory=_MockCmhcTextBackbone,
            mtp_factory=_MockMtpHead,
        )

        # Auto-discovered adapter spec matches MODEL_SPEC.
        resolved = resolve_model_adapter(model)
        self.assertIs(resolved, MODEL_SPEC)

        vis_tokens = compute_image_token_count(4, 4, 2, use_image_newline=True)
        input_ids = torch.randint(0, 120, (1, vis_tokens + 4))
        input_ids[0, 1:1 + vis_tokens] = 127
        labels = torch.randint(0, 120, (1, vis_tokens + 4))
        labels[0, 1:1 + vis_tokens] = -100
        pixels = torch.randn(16, 3, 4, 4)

        out = model(input_ids=input_ids, labels=labels, pixel_values=pixels, image_grid_hw=[(4, 4)])
        self.assertEqual(model.model.language_model.seen_input_ndim, 3)
        self.assertTrue(model.mtp.received_merged_embeds)
        self.assertIsNotNone(out.loss)
        self.assertIsNotNone(out.mtp_loss)
        out.loss.backward()

        # Disjoint FSDP units + visual-first order + excluded subtree.
        wrap_units = get_fsdp_wrap_modules(model)
        self.assertEqual(
            wrap_units,
            (
                "model.visual.vision_tower.embeddings",
                "model.visual.vision_tower.encoder.layers.0",
                "model.visual.vision_tower.encoder.layers.1",
                "model.visual.vision_tower.post_layernorm",
                "model.visual.projector",
            ),
        )
        self.assertEqual(get_fsdp_excluded_subtrees(model), ("model.visual",))
        all_units = ("model.language_model.layers.0", "model.language_model.layers.1") + wrap_units
        self.assertEqual(
            get_fsdp_execution_order(model, all_units),
            wrap_units + ("model.language_model.layers.0", "model.language_model.layers.1"),
        )

        # Freeze groups include mtp under language.
        groups = get_freeze_groups(model)
        self.assertEqual(groups["vision"], ("model.visual.vision_tower",))
        self.assertEqual(groups["projector"], ("model.visual.projector",))
        self.assertEqual(groups["language"], ("model.language_model", "lm_head", "mtp"))

        # Activation checkpoint hook forces early_stop=False on wrapped vision layers.
        layers = model.model.visual.vision_tower.encoder.layers
        layers[0] = checkpoint_wrapper(layers[0], early_stop=True)
        configure_activation_checkpointing(model)
        self.assertFalse(layers[0].checkpoint_kwargs["early_stop"])

        # Sharding enforces FSDP-only (rejects TP/CP/EP/PP > 1).
        spec_ok = model_sharding(model=model, context=SimpleNamespace(axis_sizes={"tp": 1, "cp": 1, "ep": 1, "pp": 1}))
        self.assertIn("", spec_ok)
        with self.assertRaises(ValueError):
            model_sharding(model=model, context=SimpleNamespace(axis_sizes={"tp": 2, "cp": 1, "ep": 1, "pp": 1}))

    def test_pure_text_degradation(self):
        """When vision_config is None, model degrades to pure text and rejects image inputs."""
        cfg = self._make_config(with_vision=False)
        model = PlaceHolderForConditionalGeneration(cfg, text_model_factory=_MockCmhcTextBackbone)
        self.assertIsNone(model.model.visual)
        self.assertEqual(get_fsdp_wrap_modules(model), ())
        self.assertEqual(list(get_freeze_groups(model).keys()), ["language"])

        input_ids = torch.randint(0, 120, (1, 8))
        labels = torch.randint(0, 120, (1, 8))
        out = model(input_ids=input_ids, labels=labels)
        self.assertIsNotNone(out.loss)

        with self.assertRaises(ValueError):
            model(input_ids=input_ids, pixel_values=torch.randn(4, 3, 4, 4), image_grid_hw=[(2, 2)])


if __name__ == "__main__":
    unittest.main()
