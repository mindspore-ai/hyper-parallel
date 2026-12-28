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
"""CPU contracts for PanGu 200BVL A5."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.pangu_vl.attention import rotate, text_angles
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.modeling_pangu_vl import (
    PanguVLForConditionalGeneration,
    load_model,
    packed_loss,
)
from hyper_parallel.models.pangu_vl.recipe import a5
from hyper_parallel.models.registry import get_model_adapter


class TestPanguVL(unittest.TestCase):
    """Exercise architecture, packed batches, shared gradients and visual input."""

    def test_full_meta(self) -> None:
        """Verify the asymmetric layer numbering and full table layout."""
        self.assertEqual(get_model_adapter("pangu_vl").architecture, PanguVLForConditionalGeneration.__name__)
        with torch.device("meta"):
            model = PanguVLForConditionalGeneration(PanguVLConfig())
        self.assertEqual(len(model.layers), 41)
        self.assertEqual(len(model.visual.layers), 24)
        self.assertEqual([i for i, layer in enumerate(model.layers) if not layer.routed], [0, 1, 2, 40])
        self.assertEqual([i for i, layer in enumerate(model.layers) if layer.memory is not None], [1, 15])
        self.assertEqual(model.layers[1].memory.embed.weight.size(1), 160)
        self.assertEqual(model.layers[1].memory.embed.weight.size(0), 249631104)
        self.assertEqual([layer.self_attn.layer for layer in model.layers if layer.self_attn.save_latent], [5, 13, 21])
        self.assertEqual(model.layers[39].self_attn.source, 21)
        self.assertEqual(model.layers[40].self_attn.window, 127)
        self.assertFalse(model.layers[40].multistream)

    @patch("hyper_parallel.models.build_options.IS_NPU_AVAILABLE", False)
    @patch("hyper_parallel.models.build_options.IS_CUDA_AVAILABLE", False)
    def test_multimodal_step(self) -> None:
        """Run both heads through HyperAutoModel with modality-specific counts."""
        model = load_model(tiny=True, torch_dtype=torch.float32, attn_implementation="eager")
        block = model.layers[1]
        torch.testing.assert_close(block.post[0].weight, torch.full((32,), 0.04364))
        torch.testing.assert_close(block.post[1].weight, torch.full((32,), 0.03086))
        self.assertAlmostEqual(block.mlp.experts.down_proj.std().item(), 0.001383, delta=0.0002)
        ids = torch.arange(8)[None]
        mask = ids == 2
        output = model(
            ids, labels=ids.masked_fill(mask, -100), visual_mask=mask,
            position_ids=ids[..., None].expand(-1, -1, 3), pixel_values=torch.randn(1, 4, 24),
            patch_positions=torch.tensor([[[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]]),
            media_ids=torch.zeros(1, 4, dtype=torch.long),
        )
        self.assertEqual(output.logits.shape, (1, 8, 64))
        self.assertEqual(output.mtp_logits.shape, output.logits.shape)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        for param in (model.visual.patch.weight, model.prev_proj.weight, model.layers[1].memory.embed.weight,
                      model.layers[2].self_attn.gates.weight, model.layers[1].mlp.experts.down_proj):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)
        moe = model.layers[1].mlp
        torch.testing.assert_close(moe.counts.sum(1), torch.tensor([14., 2.]))
        torch.optim.SGD(model.parameters(), lr=1e-3, foreach=False).step()
        model.update_router_bias()
        self.assertEqual(moe.counts.sum().item(), 0)
        self.assertGreater(moe.router.bias_vl.abs().sum().item(), 0)

    def test_shared_latent_gradients(self) -> None:
        """Backpropagate from a consumer without a residual path to its source."""
        model = PanguVLForConditionalGeneration(PanguVLConfig.tiny())
        cache = {}
        hidden = torch.randn(1, 4, 32)
        angles = torch.zeros(1, 4, 4)
        distance = (torch.arange(4)[:, None] - torch.arange(4))[None]
        source = model.layers[1].self_attn
        source(hidden, angles, distance, cache)
        model.layers[2].self_attn(hidden, angles, distance, cache).sum().backward()
        self.assertGreater(source.kv_down.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(source.kv_up.weight.grad)

    @torch.no_grad()
    def test_document_isolation(self) -> None:
        """A packed prefix cannot change the standalone suffix for either head."""
        model = PanguVLForConditionalGeneration(PanguVLConfig.tiny()).eval()
        ids = torch.arange(8)[None]
        packed = model(ids, segment_starts=ids % 4 == 0)
        suffix = model(ids[:, 4:])
        torch.testing.assert_close(packed.logits[:, 4:], suffix.logits)
        torch.testing.assert_close(packed.mtp_logits[:, 4:], suffix.mtp_logits)

    def test_invalid_inputs(self) -> None:
        """Reject conflicting attention roles and mismatched visual groups."""
        with self.assertRaisesRegex(ValueError, "CLA"):
            PanguVLConfig(cla_pairs=((9, 1),))
        model = PanguVLForConditionalGeneration(PanguVLConfig.tiny())
        ids = torch.arange(4)[None]
        with self.assertRaisesRegex(ValueError, "placeholder"):
            model(ids, pixel_values=torch.zeros(1, 4, 24), visual_mask=ids < 2, position_ids=ids,
                  patch_positions=torch.zeros(1, 4, 3), media_ids=torch.zeros(1, 4))

    def test_packed_weights(self) -> None:
        """Length-one documents and all-ignored batches contribute no loss."""
        logits = torch.zeros(1, 6, 2)
        logits[0, 0, 0] = 2
        labels = torch.zeros(1, 6, dtype=torch.long)
        docs = torch.tensor([[0, 0, 1, 1, 1, 1]])
        expected = (torch.log1p(torch.exp(torch.tensor(-2.))) + 3 ** 0.5 * torch.log(torch.tensor(2.))) / (1 + 3 ** 0.5)
        torch.testing.assert_close(packed_loss(logits, labels, docs, 1), expected)
        self.assertEqual(packed_loss(logits, labels - 100, docs, 1).item(), 0)
        self.assertEqual(packed_loss(logits, labels, torch.arange(6)[None], 2).item(), 0)

    def test_config_roundtrip(self) -> None:
        """Keep layer mappings usable after serialization to JSON."""
        original = PanguVLConfig.tiny()
        restored = PanguVLConfig.from_dict(original.to_dict())
        self.assertEqual(dict(restored.cla_pairs), dict(original.cla_pairs))
        self.assertEqual(restored.architectures, original.architectures)

    @patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu"))
    def test_native_checkpoint(self, _device: object) -> None:
        """Reload native weights including the per-modality expert biases."""
        model = PanguVLForConditionalGeneration(PanguVLConfig.tiny())
        model.layers[1].mlp.router.bias_vl[0] = 0.125
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = load_model(directory, local_files_only=True, model_init_dtype="float32")
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)

    @patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu"))
    def test_bfloat16(self, _device: object) -> None:
        """Check reduced precision forward/backward including active vision and both heads."""
        model = load_model(tiny=True, model_init_dtype="bfloat16")
        ids = torch.arange(8)[None]
        output = model(ids, labels=ids, visual_mask=ids == 2, position_ids=ids[..., None].expand(-1, -1, 3),
                       pixel_values=torch.randn(1, 4, 24), patch_positions=torch.ones(1, 4, 3),
                       media_ids=torch.zeros(1, 4, dtype=torch.long))
        output.loss.backward()
        self.assertEqual(output.logits.dtype, torch.float32)
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(model.layers[1].mlp.router.bias_vl.dtype, torch.float32)
        self.assertTrue(torch.isfinite(output.loss))
        for parameter in model.parameters():
            if not parameter.requires_grad:
                continue
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    @patch("hyper_parallel.components.quantization.functional.strategy_factory.validate_npu_gmm_runtime", lambda: None)
    def test_precision_targets(self) -> None:
        """Check recipe selection, checkpoint compatibility and non-quantized branches."""
        with torch.device("meta"):
            config = PanguVLConfig.aligned()
            base = PanguVLForConditionalGeneration(config)
            for recipe in ("mxfp8", "fp8_block_2d", "fp8_block_2d_fused"):
                model = PanguVLForConditionalGeneration(config, precision_recipe=recipe)
                self.assertEqual(model.state_dict().keys(), base.state_dict().keys())
                block = model.layers[1]
                self.assertEqual(block.mlp.experts.quantizer.recipe, recipe.removesuffix("_fused"))
                self.assertEqual(block.mlp.experts.config.routing_weight_mode, "before_fc2")
                self.assertIs(type(model.lm_head), torch.nn.Linear)
                self.assertIsNot(type(block.self_attn.q_down), torch.nn.Linear)
                self.assertIsNot(type(block.self_attn.kv_down), torch.nn.Linear)
                self.assertIs(type(block.self_attn.q_up), torch.nn.Linear)
                self.assertIs(type(block.self_attn.kv_up), torch.nn.Linear)
                self.assertIs(type(model.layers[2].self_attn.kv_down), torch.nn.Linear)
                self.assertIs(type(model.layers[2].self_attn.local_up), torch.nn.Linear)
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                PanguVLForConditionalGeneration(config, precision_recipe="invalid")

    def test_mega_policy(self) -> None:
        """Require EP and retain the native executor when applying FP8."""
        config = PanguVLConfig.tiny()
        config.megakernel = True
        with torch.device("meta"):
            with self.assertRaisesRegex(ValueError, "EP > 1"):
                PanguVLForConditionalGeneration(config)
            with self.assertRaisesRegex(ValueError, "EP > 1"):
                PanguVLForConditionalGeneration(config, precision_recipe="mxfp8")
            config = PanguVLConfig.aligned()
            config.megakernel = True
            for recipe in ("mxfp8", "fp8_block_2d", "fp8_block_2d_fused"):
                model = PanguVLForConditionalGeneration(config, precision_recipe=recipe, context={"ep_size": 2})
                for block in model.layers:
                    self.assertEqual(block.recompute_attention_only, block.routed)
                    if block.routed:
                        self.assertEqual(block.mlp.experts._runtime.quantizer.recipe, recipe.removesuffix("_fused"))

    @patch("torch.utils.checkpoint.DefaultDeviceType.get_device_type", return_value="cpu")
    def test_attention_only_replay(self, _device: object) -> None:
        """An expert dispatch must not be replayed by an attention checkpoint."""
        config = PanguVLConfig.tiny()
        config.recompute_blocks = True
        model = PanguVLForConditionalGeneration(config)
        block = model.layers[1]
        block.recompute_attention_only = True
        calls = []
        block.mlp.register_forward_pre_hook(lambda *_: calls.append("moe"))
        block.self_attn.register_forward_pre_hook(lambda *_: calls.append("attention"))
        ids = torch.arange(8)[None]
        model(ids, labels=ids).loss.backward()
        self.assertEqual(calls.count("moe"), 1)
        self.assertEqual(calls.count("attention"), 2)
        self.assertGreater(block.mlp.experts.down_proj.grad.abs().sum().item(), 0)

    @patch("torch.utils.checkpoint.DefaultDeviceType.get_device_type", return_value="cpu")
    def test_chunked_training(self, _device: object) -> None:
        """Compare losses and gradients across chunk, document and sliding-window boundaries."""
        config = PanguVLConfig.tiny()
        model = PanguVLForConditionalGeneration(config)
        ids = torch.arange(13)[None]
        starts = ids == 7
        labels = ids.masked_fill(ids == 9, -100)
        expected = model(ids, labels=labels, segment_starts=starts)
        expected.loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        model.config.query_chunk_size = 4
        for block in model.layers:
            block.recompute = True
            if block.routed:
                block.mlp.counts.zero_()
        actual = model(ids, labels=labels, segment_starts=starts, loss_chunk_size=5)
        self.assertIsNone(actual.logits)
        self.assertIsNone(actual.mtp_logits)
        torch.testing.assert_close(actual.loss, expected.loss)
        actual.loss.backward()
        self.assertEqual(model.layers[1].mlp.counts.sum().item(), ids.numel() * config.top_k)
        for name, p in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(p.grad, gradients[name], rtol=1e-3, atol=1e-5)

    def test_scale_presets(self) -> None:
        """Guard complementary coverage of width and depth in the eight-device runs."""
        full = PanguVLConfig()
        narrow = PanguVLConfig.reduced_width()
        shallow = PanguVLConfig.reduced_depth()
        for config in (shallow, narrow):
            for field in ("num_experts", "top_k", "max_position_embeddings", "vision_layers"):
                self.assertEqual(getattr(config, field), getattr(full, field))
        for field in ("hidden_size", "num_attention_heads", "expert_size", "vocab_size", "vision_width"):
            self.assertEqual(getattr(shallow, field), getattr(full, field))
        for field in ("num_hidden_layers", "cla_pairs", "swa_layers", "windows", "engram_indices", "dense_indices"):
            self.assertEqual(getattr(narrow, field), getattr(full, field))

    def test_compact(self) -> None:
        """Preserve Top8 and hash IDs while shrinking expert count and table width."""
        config = PanguVLConfig.eight_layers(compact=True)
        self.assertEqual((config.num_experts, config.top_k, config.head_width), (32, 8, 20))
        self.assertEqual(config.bucket_size, 4093)
        with self.assertRaises(ValueError):
            PanguVLConfig.eight_layers(narrow=True, compact=True)

    def test_a5_recipes(self) -> None:
        """Verify per-rank storage, model depth and DP layout for all A5 jobs."""
        for world, depth, ep, routed, memories, top_k, dense, expert, vp, table in [
            (8, 10, 8, 6, 1, 2, 8, 1, 8, 1),
            (64, 41, 32, 37, 2, 2, 64, 1, 64, 1),
            (256, 41, 32, 37, 2, 8, 32, 8, 64, 2),
        ]:
            with self.subTest(world=world):
                path = Path(a5.__file__).with_name(f"a5_{world}p.yaml")
                recipe = a5.A5Recipe(**yaml.safe_load(path.read_text(encoding="utf-8")))
                mesh = recipe.setup().mesh_context
                with patch("hyper_parallel.distributed.mesh.init_device_mesh", LogicalDeviceMesh):
                    mesh.build_meshs("npu", world)
                expected = (2, 1, 32) if world == 64 else (expert, ep)
                self.assertEqual(mesh.fsdp_non_moe_mesh.mesh_shape, (world // dense, dense, 1))
                self.assertEqual(mesh.fsdp_moe_mesh.mesh_shape, expected)
                vocab_shape = (2, 2, 64) if world == 256 else (1, world)
                self.assertEqual(mesh.fsdp_vocab_mesh.mesh_shape, vocab_shape)
                config = recipe.model_config()
                self.assertEqual((recipe.world_size, mesh.dp_size, mesh.cp_size), (world, world // 8, 8))
                self.assertEqual((mesh.ep_size, mesh.edp_shard_size, mesh.dp_shard_size), (ep, expert, dense))
                self.assertEqual((mesh.vp_size, mesh.vdp_shard_size), (vp, table))
                self.assertEqual((config.num_experts, config.top_k), (ep * 8, top_k))
                self.assertTrue(config.recompute_blocks and config.use_sink_fa)
                with torch.device("meta"):
                    model = PanguVLForConditionalGeneration(config)
                self.assertEqual(len(model.layers), depth)
                self.assertEqual(sum(layer.routed for layer in model.layers), routed)
                self.assertEqual(sum(layer.memory is not None for layer in model.layers), memories)
                for layer in model.layers:
                    if layer.routed:
                        down = layer.mlp.experts.down_proj
                        self.assertEqual(down.chunk(ep)[0].shape, (8, 3584, 1792))
                        self.assertEqual(down.chunk(ep * expert)[0].size(0), recipe.stored_experts)
                    if layer.memory is not None:
                        self.assertEqual(layer.memory.embed.weight.shape, (249631104, 160))
                with self.assertRaisesRegex(ValueError, "evenly divide"):
                    replace(recipe, edp_shard_size=3)
                with self.assertRaisesRegex(ValueError, "eight local experts"):
                    replace(recipe, num_experts=ep * 4)

    def test_ten_layers(self) -> None:
        """Match retained layer shapes against the full model, except for expert count and routing."""
        with torch.device("meta"):
            full = PanguVLForConditionalGeneration(PanguVLConfig())
            model = PanguVLForConditionalGeneration(PanguVLConfig.ten_layers())
            small = PanguVLForConditionalGeneration(PanguVLConfig.ten_layers(small_table=True))
        self.assertEqual(len(model.layers), 10)
        self.assertEqual(len(model.visual.layers), 24)
        self.assertEqual(model.config.max_position_embeddings, 16384)
        self.assertEqual([i for i, block in enumerate(model.layers) if block.routed], list(range(3, 9)))
        self.assertEqual(model.layers[8].self_attn.source, 5)
        self.assertTrue(model.layers[4].self_attn.save_latent)
        self.assertEqual(model.layers[1].memory.embed.weight.shape, (249631104, 160))
        self.assertEqual(small.layers[1].memory.embed.weight.shape, (100608, 160))
        self.assertEqual(small.layers[1].memory.wkv.weight.shape, model.layers[1].memory.wkv.weight.shape)
        for block in model.layers[3:9]:
            self.assertEqual(block.mlp.experts.down_proj.shape, (64, 3584, 1792))
            self.assertEqual(block.mlp.experts.config.top_k, 2)
            self.assertEqual(block.mlp.router.weight.shape, (64, 3584))
        for block, original in zip(model.layers, [*full.layers[:9], full.layers[-1]], strict=True):
            expected = dict(original.named_parameters())
            for name, param in block.named_parameters():
                if not name.startswith(("mlp.experts.", "mlp.router.")):
                    self.assertEqual(param.shape, expected[name].shape, name)

    def test_eight_layers(self) -> None:
        """Check the pruned layer roles and retained full-width projections."""
        with torch.device("meta"):
            model = PanguVLForConditionalGeneration(PanguVLConfig.eight_layers())
        self.assertEqual(len(model.layers), 8)
        self.assertEqual([i for i, block in enumerate(model.layers) if block.routed], [3, 4, 5, 6])
        self.assertEqual(model.layers[6].self_attn.source, 5)
        self.assertEqual(model.layers[3].mlp.experts.down_proj.shape, (256, 3584, 1792))
        self.assertEqual(model.layers[1].memory.embed.weight.size(1), 160)
        self.assertFalse(model.layers[-1].multistream)

    @patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu"))
    def test_explicit_config(self, _device: object) -> None:
        """Build from a selected preset and preserve the recompute policy across serialization."""
        config = PanguVLConfig.eight_layers()
        restored = PanguVLConfig.from_dict(config.to_dict())
        self.assertTrue(restored.recompute_blocks)
        self.assertEqual(restored.num_hidden_layers, 8)
        model = load_model(config=PanguVLConfig.tiny(), model_init_dtype="float32")
        self.assertEqual(model.config.hidden_size, 32)
        with self.assertRaisesRegex(ValueError, "either tiny"):
            load_model(config=config, tiny=True)

    def test_window_fa_prefix(self) -> None:
        """Keep the CP halo in KV and drop the matching dummy query outputs."""
        config = PanguVLConfig.tiny()
        attn = PanguVLForConditionalGeneration(config).layers[0].self_attn
        attn.cp_group = SimpleNamespace(rank=lambda: 1)
        query = torch.randn(1, 8, 2, 16, requires_grad=True)
        latent = torch.randn(1, 16, 8), torch.randn(1, 16, 8)
        angles = torch.zeros(1, 16, 4)
        mask = torch.ones((8, 8), dtype=torch.bool).triu(1)

        def fused(q, k, v, heads, layout, **kwargs):
            self.assertEqual(q.shape, (12, 2, 16))
            self.assertEqual(q.shape, k.shape)
            self.assertEqual(q.shape, v.shape)
            self.assertEqual(kwargs["pre_tokens"], 3)
            self.assertEqual(kwargs["actual_seq_qlen"], kwargs["actual_seq_kvlen"])
            self.assertEqual(kwargs["sparse_mode"], 4)
            torch.testing.assert_close(q[:4], torch.zeros_like(q[:4]))
            return (q,)

        with patch.dict("sys.modules", {"torch_npu": SimpleNamespace(npu_fusion_attention_v2=fused)}):
            output = attn._attend(query, latent, attn.kv_up, attn.sink, angles, mask, 3)
        torch.testing.assert_close(output, query)
        output.sum().backward()
        torch.testing.assert_close(query.grad, torch.ones_like(query))

    def test_language_rotary_precision(self) -> None:
        """Construct frequencies first and round trigonometric terms before BF16 rotation."""
        ids = torch.tensor([0, 42, 16383])
        angles = text_angles(ids.view(1, -1, 1).expand(-1, -1, 3), (12, 10, 10))
        freq = 1.0 / (300000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        expected = torch.outer(ids.float(), freq)[None, :, None]
        x = torch.linspace(-2, 2, 192).view(1, 3, 1, 64).bfloat16()
        first, second = x.chunk(2, -1)
        cosine = expected.cos().bfloat16()
        sine = expected.sin().bfloat16()
        rotated = torch.cat((first * cosine - second * sine, first * sine + second * cosine), -1)
        torch.testing.assert_close(rotate(x, angles), rotated, atol=0, rtol=0)

    def test_centered_z_loss(self) -> None:
        """A uniform constant logit has log-mean-exp equal to that constant."""
        config = PanguVLConfig.tiny()
        mlp = PanguVLForConditionalGeneration(config).layers[1].mlp
        hidden = torch.ones(1, 8, config.hidden_size)
        for value in (0.0, 2.0):
            with torch.no_grad():
                mlp.router.weight.fill_(value / config.hidden_size)
            _, aux = mlp(hidden, torch.zeros(1, 8, dtype=torch.bool))
            self.assertAlmostEqual(aux.item(), 0.0002 + 1e-6 * value ** 2, places=9)
            grad, = torch.autograd.grad(aux, mlp.router.weight)
            self.assertAlmostEqual(grad[:, 0].sum().item(), 2e-6 * value, places=9)

    def test_fixed_router(self) -> None:
        """The profiler switch balances IDs without changing the learned weights."""
        config = PanguVLConfig.tiny()
        self.assertFalse(config.fix_router)
        config.fix_router = True
        model = PanguVLForConditionalGeneration(config)
        hidden = torch.randn(1, 8, config.hidden_size)
        for block in model.layers:
            if not block.routed:
                continue
            router = block.mlp.router
            self.assertTrue(router.fix_router)
            _, weights, ids = router(hidden)
            counts = ids.flatten().bincount()
            self.assertEqual(counts.numel(), config.num_experts)
            self.assertTrue(torch.all(counts == ids.numel() // config.num_experts))
            router.fix_router = False
            _, expected, _ = router(hidden)
            torch.testing.assert_close(weights, expected)
