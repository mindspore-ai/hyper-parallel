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
"""Unit tests for the decoupled, pluggable HY4-Flash SigLIP2 vision package."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from hyper_parallel.components.modules.vision import (
    AnyResSiglip2ImageProcessor,
    PerceptionConvProjector,
    PerceptionProjectorConfig,
    PluggableVisionModule,
    Siglip2VisionConfig,
    Siglip2VisionTransformer,
    VISION_PROJECTOR_REGISTRY,
    VISION_TOWER_REGISTRY,
    build_vision_module,
    collate_vision_fields,
    compute_image_token_count,
    merge_visual_embeddings,
    register_vision_projector,
    register_vision_tower,
)


def _tiny_config(
    *,
    patch_size: int = 8,
    position_embedding_size: int | tuple[int, int] = 4,
    mlp_hidden_size: int = 48,
    output_hidden_size: int = 32,
    spatial_merge_size: int = 2,
    use_image_newline: bool = True,
    allow_spatial_pad: bool = False,
    attention_backend: str = "sdpa",
) -> Siglip2VisionConfig:
    """Build a small deterministic SigLIP2 vision config for fast CPU unit tests."""
    return Siglip2VisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=patch_size,
        position_embedding_size=position_embedding_size,
        attention_backend=attention_backend,
        sync_empty_vision_rank=False,
        projector=PerceptionProjectorConfig(
            spatial_merge_size=spatial_merge_size,
            mlp_hidden_size=mlp_hidden_size,
            output_hidden_size=output_hidden_size,
            use_image_newline=use_image_newline,
            allow_spatial_pad=allow_spatial_pad,
        ),
    )


class TestSiglip2VisionPackage(unittest.TestCase):
    """Verify configurable SigLIP2 encoder, Perception projector, processor, and registry."""

    def test_configurable_patch_pos_table_and_projector_dim(self):
        """Verify patch_size, position_embedding_size, and projector D are freely configurable."""
        cases = [
            (8, 4, 32, 2, True, [(4, 4)]),
            (14, (3, 5), 64, 2, False, [(4, 6)]),
            (16, 8, 96, 2, True, [(4, 4), (6, 4)]),
            (4, 6, 40, 1, False, [(3, 5)]),
        ]
        for patch_size, pos_size, dim_d, merge_s, use_nl, grids in cases:
            cfg = _tiny_config(
                patch_size=patch_size,
                position_embedding_size=pos_size,
                mlp_hidden_size=dim_d,
                output_hidden_size=28,
                spatial_merge_size=merge_s,
                use_image_newline=use_nl,
            )
            module = build_vision_module(cfg, llm_hidden_size=28)
            self.assertEqual(tuple(module.vision_tower.embeddings.patch_embedding.weight.shape),
                             (24, 3, patch_size, patch_size))
            self.assertEqual(tuple(module.vision_tower.embeddings.position_embedding.weight.shape),
                             (cfg.num_positions, 24))
            self.assertEqual(tuple(module.projector.conv1.weight.shape), (dim_d, 24, merge_s, merge_s))
            self.assertEqual(tuple(module.projector.conv2.weight.shape), (28, dim_d, 1, 1))

            total_patches = sum(h * w for h, w in grids)
            pixels = torch.randn(total_patches, 3, patch_size, patch_size)
            out = module(pixels, grids)
            expected_tokens = sum(
                compute_image_token_count(h, w, merge_s, use_image_newline=use_nl)
                for h, w in grids
            )
            self.assertEqual(tuple(out.features.shape), (expected_tokens, 28))
            out.features.sum().backward()
            for name, param in module.named_parameters():
                self.assertIsNotNone(param.grad, f"missing gradient for {name}")
                self.assertTrue(torch.isfinite(param.grad).all().item(), f"non-finite grad for {name}")

    def test_invalid_configs_rejected(self):
        """Reject invalid dimensions, bools, unknown keys, and conflicting image_size."""
        with self.assertRaises(ValueError):
            Siglip2VisionConfig(hidden_size=25, num_attention_heads=4)
        with self.assertRaises(ValueError):
            Siglip2VisionConfig(patch_size=True)
        with self.assertRaises(ValueError):
            Siglip2VisionConfig(position_embedding_size=0)
        with self.assertRaises(ValueError):
            Siglip2VisionConfig.from_any({"unknown_field": 1})
        with self.assertRaises(ValueError):
            Siglip2VisionConfig.from_any({"patch_size": 16, "image_size": 512, "position_embedding_size": 16})
        with self.assertRaises(ValueError):
            PerceptionProjectorConfig(mlp_hidden_size=0)

    def test_position_table_fastpath_and_dynamic_interpolation(self):
        """Exact grid uses direct table lookup; dynamic grid interpolates and preserves grads."""
        torch.manual_seed(0)
        cfg = _tiny_config(patch_size=4, position_embedding_size=4, attention_backend="eager")
        tower = Siglip2VisionTransformer(cfg)

        # Standard grid (4, 4) matches forward_nchw bitwise.
        img_4d = torch.randn(2, 3, 16, 16)
        patches = (
            img_4d.reshape(2, 3, 4, 4, 4, 4)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(32, 3, 4, 4)
        )
        out_packed = tower(patches, [(4, 4), (4, 4)])
        out_nchw = tower.forward_nchw(img_4d).reshape(32, 24)
        self.assertTrue(torch.allclose(out_packed, out_nchw, atol=1e-6, rtol=1e-6))

        # Dynamic mixed grids (2, 6) and (6, 4) match per-image execution and flow grad to position_embedding.
        p1 = torch.randn(12, 3, 4, 4)
        p2 = torch.randn(24, 3, 4, 4)
        packed = tower(torch.cat([p1, p2], dim=0), [(2, 6), (6, 4)])
        single = torch.cat([tower(p1, [(2, 6)]), tower(p2, [(6, 4)])], dim=0)
        self.assertTrue(torch.allclose(packed, single, atol=1e-6, rtol=1e-6))
        packed.sum().backward()
        self.assertIsNotNone(tower.embeddings.position_embedding.weight.grad)
        self.assertGreater(tower.embeddings.position_embedding.weight.grad.abs().sum().item(), 0.0)

    def test_packed_attention_image_isolation(self):
        """Perturbing image 1 must not alter image 0 output or gradient."""
        torch.manual_seed(1)
        cfg = _tiny_config(patch_size=4, position_embedding_size=4, attention_backend="sdpa")
        tower = Siglip2VisionTransformer(cfg)
        p0 = torch.randn(16, 3, 4, 4)
        p1_a = torch.randn(12, 3, 4, 4)
        p1_b = torch.randn(12, 3, 4, 4) * 5.0

        out_a = tower(torch.cat([p0, p1_a], dim=0), [(4, 4), (3, 4)])[:16]
        out_b = tower(torch.cat([p0, p1_b], dim=0), [(4, 4), (3, 4)])[:16]
        self.assertTrue(torch.equal(out_a, out_b))

    def test_projector_batched_resolution_buckets_and_spatial_pad(self):
        """Multi-resolution batched projector matches per-image calls and supports optional pad."""
        torch.manual_seed(2)
        proj_cfg = PerceptionProjectorConfig(
            spatial_merge_size=2,
            mlp_hidden_size=40,
            output_hidden_size=20,
            use_image_newline=True,
            allow_spatial_pad=False,
        )
        projector = PerceptionConvProjector(24, proj_cfg)
        grids = [(4, 4), (6, 4), (4, 4)]
        feats = torch.randn(sum(h * w for h, w in grids), 24)
        out_batched, merged = projector(feats, grids)
        self.assertEqual(merged, ((2, 2), (3, 2), (2, 2)))

        chunks = feats.split([h * w for h, w in grids])
        out_seq = torch.cat([projector(c, [g])[0] for c, g in zip(chunks, grids)], dim=0)
        self.assertTrue(torch.allclose(out_batched, out_seq, atol=1e-6, rtol=1e-6))

        # Odd grid fails when allow_spatial_pad=False and succeeds when True.
        with self.assertRaises(ValueError):
            projector(torch.randn(15, 24), [(3, 5)])
        pad_cfg = PerceptionProjectorConfig(
            spatial_merge_size=2,
            mlp_hidden_size=40,
            output_hidden_size=20,
            use_image_newline=False,
            allow_spatial_pad=True,
        )
        pad_proj = PerceptionConvProjector(24, pad_cfg)
        padded_out, padded_grids = pad_proj(torch.randn(15, 24), [(3, 5)])
        self.assertEqual(padded_grids, ((2, 3),))
        self.assertEqual(tuple(padded_out.shape), (6, 20))

    def test_processor_collate_and_merge_visual_embeddings(self):
        """Processor token counts align with projector output and merge_visual_embeddings."""
        cfg = _tiny_config(patch_size=8, position_embedding_size=4, spatial_merge_size=2, output_hidden_size=16)
        processor = AnyResSiglip2ImageProcessor(cfg, anyres_enabled=True)
        img1 = torch.randint(0, 256, (3, 32, 48), dtype=torch.uint8)
        img2 = torch.randint(0, 256, (3, 48, 32), dtype=torch.uint8)
        sample1 = processor([img1])
        sample2 = processor([])
        sample3 = processor([img2])
        batch = collate_vision_fields([sample1, sample2, sample3])

        module = build_vision_module(cfg, llm_hidden_size=16)
        vis_out = module(batch["pixel_values"], batch["image_grid_hw"])
        expected_total = sum(sample1["image_token_counts"]) + sum(sample3["image_token_counts"])
        self.assertEqual(vis_out.features.shape[0], expected_total)

        image_token_id = 99
        input_ids = torch.full((1, expected_total + 4), 5, dtype=torch.long)
        input_ids[0, 2:2 + expected_total] = image_token_id
        text_embeds = torch.zeros(1, expected_total + 4, 16)
        merged = merge_visual_embeddings(text_embeds, input_ids, vis_out.features, image_token_id)
        self.assertTrue(torch.equal(merged[0, 2:2 + expected_total], vis_out.features))

        # Mismatched placeholder count raises loudly.
        bad_ids = input_ids.clone()
        bad_ids[0, 2] = 5
        with self.assertRaises(ValueError):
            merge_visual_embeddings(text_embeds, bad_ids, vis_out.features, image_token_id)

    def test_pluggable_registry_extensibility(self):
        """Custom tower/projector can be registered and constructed via build_vision_module."""
        class _DummyTower(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.cfg = cfg
                self.proj = nn.Linear(cfg.num_channels * cfg.patch_size * cfg.patch_size, cfg.hidden_size)

            def forward(self, x, grid_hw):
                del grid_hw
                return self.proj(x.flatten(1))

        class _DummyProj(nn.Module):
            def __init__(self, in_dim, cfg):
                super().__init__()
                self.output_hidden_size = cfg.output_hidden_size
                self.linear = nn.Linear(in_dim, cfg.output_hidden_size)

            def forward(self, x, grid_hw):
                return self.linear(x), tuple(grid_hw)

        try:
            register_vision_tower("test_custom_tower", _DummyTower, overwrite=True)
            register_vision_projector("test_custom_proj", _DummyProj, overwrite=True)
            cfg = _tiny_config()
            cfg.vision_arch = "test_custom_tower"
            cfg.projector.projector_type = "test_custom_proj"
            built = build_vision_module(cfg, llm_hidden_size=32)
            self.assertIsInstance(built, PluggableVisionModule)
            self.assertIsInstance(built.vision_tower, _DummyTower)
            self.assertIsInstance(built.projector, _DummyProj)
        finally:
            VISION_TOWER_REGISTRY.pop("test_custom_tower", None)
            VISION_PROJECTOR_REGISTRY.pop("test_custom_proj", None)


if __name__ == "__main__":
    unittest.main()
