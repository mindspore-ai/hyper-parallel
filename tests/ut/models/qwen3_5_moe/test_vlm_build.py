# Copyright 2026-2027 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3.5-MoE VLM builds on the installed Transformers rotary contract."""

import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForConditionalGeneration,
)

from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.models import qwen3_5_moe
from hyper_parallel.models._transformers.model_builder import _to_empty_preserving_nonpersistent_buffers
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.qwen3_5.components import chunk_loss, vision_parallel
from hyper_parallel.models.qwen3_5.components.vision_parallel import build_hf_qwen_vlm, placeholder_vision_anchor
from hyper_parallel.models.qwen3_5.data import batch
from hyper_parallel.models.qwen3_5.data.batch import (
    QwenHFVLMParallelBatch,
    qwen_hf_sdpa_cp_wrapper,
    tail_alignment,
)
from hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec import QWEN3_5_MOE_SPEC
from hyper_parallel.models.replacement import apply_module_replacements, compile_module_replacements
from hyper_parallel.trainer.config.parallelism import entries_to_module_replacements
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.config.resolver import ConfigResolutionError

IMAGE_TOKEN_ID = 4
VISION_START_TOKEN_ID = 5
VISION_END_TOKEN_ID = 6


def _tiny_vlm_config() -> Qwen3_5MoeConfig:
    """Return a tiny text/vision model that still exercises both rotary paths."""
    return Qwen3_5MoeConfig.from_dict({
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "use_cache": False,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
        },
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": 7,
        "vision_start_token_id": VISION_START_TOKEN_ID,
        "vision_end_token_id": VISION_END_TOKEN_ID,
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    })


class Qwen35MoeVlmBuildTest(unittest.TestCase):
    """The build adapter must survive the vision rotary materialization contract."""

    @torch.random.fork_rng(devices=[])
    def test_vlm_optimization_recipe(self) -> None:
        """Exercise the recipe and compare text and image training for its CPU-compatible replacements."""
        recipe = str(Path(qwen3_5_moe.__file__).parent / "recipe" / "qwen3_5_moe_vlm.yaml")
        args = [recipe, "--training.global_batch_size=8", "--fsdp_config.dp_shard_size=8", "--accelerator.ep_size=8"]
        default = parse_training_args(args)
        args.append("--training.enable_vl40_optimization=true")
        enabled = parse_training_args(args)
        with self.assertRaises(ConfigResolutionError):
            parse_training_args([*args, "--accelerator.ep_size=1"])
        self.assertFalse(default.training.enable_vl40_optimization)
        self.assertEqual(enabled.training.seed, default.training.seed)
        for field in ("dataset", "dataloader", "accelerator"):
            self.assertEqual(enabled.to_dict()[field], default.to_dict()[field])

        torch.manual_seed(0)
        config = _tiny_vlm_config()
        config._attn_implementation = "sdpa"
        reference = Qwen3_5MoeForConditionalGeneration(config)
        model = deepcopy(reference)
        model.config.update(enabled.model.config_overrides)
        units = QWEN3_5_MOE_SPEC.fsdp_plan(model)
        parents = [u.fqn for u in units if u.role == "decoder_layer"]
        self.assertEqual(len(parents), len(model.model.language_model.layers))
        self.assertEqual([u.fqn for u in units if u.role == "experts"], [f"{p}.mlp.experts" for p in parents])

        original = [rule.match for rule in default.plan_overrides]
        rules = [rule for rule in enabled.plan_overrides if rule.match not in original]
        self.assertTrue(rules)
        plan = compile_module_replacements(model, entries_to_module_replacements(rules))
        apply_module_replacements(model, plan)
        image = {
            "pixel_values": torch.randn(4, 3 * 16 * 16),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 0, 1, 0, 0, 0]]),
        }
        multimodal = [1, VISION_START_TOKEN_ID, IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, 10, 11]
        for tokens, inputs in (([1, 10, 11], {}), (multimodal, image)):
            ids = torch.tensor([tokens])
            losses = []
            for net in (reference, model):
                net.zero_grad(set_to_none=True)
                loss = net(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, **inputs).loss
                loss.backward()
                losses.append(loss.detach())
            torch.testing.assert_close(*losses)
            torch.testing.assert_close({k: p.grad for k, p in model.named_parameters()},
                                       {k: p.grad for k, p in reference.named_parameters()})

    def test_meta_rotary_buffers_match_initialized_model(self) -> None:
        """Full meta loading must restore exact non-persistent RoPE frequencies."""
        reference = Qwen3_5MoeForConditionalGeneration(_tiny_vlm_config())
        with torch.device("meta"):
            model = Qwen3_5MoeForConditionalGeneration(_tiny_vlm_config())
        QWEN3_5_MOE_SPEC.materialization(model)
        expected = {k: v for k, v in reference.named_buffers() if k.endswith("inv_freq")}
        self.assertTrue(expected)
        device = torch.device("cpu")
        _to_empty_preserving_nonpersistent_buffers(model, device)
        actual = dict(model.named_buffers())
        for name in expected:
            actual[name].fill_(float("nan"))
        rebuild_materialized_state(model, MaterializationContext(reason="pretrained", device=device))
        actual = dict(model.named_buffers())
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    def test_vision_rotary_buffers_are_rebuilt(self) -> None:
        """Materialization reconstructs axial vision rope from its config."""
        config = _tiny_vlm_config()
        with TemporaryDirectory() as model_dir:
            torch.manual_seed(0)
            Qwen3_5MoeForConditionalGeneration(config).save_pretrained(model_dir)

            model = build_hf_qwen_vlm(model_dir)

            rotary = model.model.visual.rotary_pos_emb
            self.assertIsInstance(rotary.inv_freq, torch.Tensor)
            self.assertGreater(rotary.inv_freq.numel(), 0)
            self.assertTrue(torch.isfinite(rotary.inv_freq).all())

    def test_forward_with_one_image(self) -> None:
        """A single merged image token reaches the decoder without shape drift."""
        config = _tiny_vlm_config()
        with TemporaryDirectory() as model_dir:
            torch.manual_seed(0)
            Qwen3_5MoeForConditionalGeneration(config).save_pretrained(model_dir)

            model = build_hf_qwen_vlm(model_dir)
            model.eval()
            device = next(model.parameters()).device
            # Patch 16 with merge 2 turns a 32x32 image into one decoder row.
            pixel_values = torch.randn(4, 3 * 1 * 16 * 16, device=device)
            image_grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
            input_ids = torch.tensor(
                [[1, VISION_START_TOKEN_ID, IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, 10, 11]], device=device,
            )
            attention_mask = torch.ones_like(input_ids)
            mm_token_type_ids = torch.tensor([[0, 0, 1, 0, 0, 0]], device=device)

            with torch.no_grad():
                output = model(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                )

            self.assertEqual(tuple(output.logits.shape), (1, 6, config.text_config.vocab_size))
            self.assertTrue(torch.isfinite(output.logits).all())


class TestQwenVLMPlaceholderVision(unittest.TestCase):
    """Text-only DP ranks still execute the vision tower so its FSDP collectives stay aligned."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build one tiny VLM shared by the placeholder-vision checks."""
        tmp = tempfile.mkdtemp(prefix="qwen_vlm_placeholder_")
        cls.addClassCleanup(shutil.rmtree, tmp, True)
        torch.manual_seed(0)
        Qwen3_5MoeForConditionalGeneration(_tiny_vlm_config()).save_pretrained(tmp)
        cls.model = build_hf_qwen_vlm(tmp)
        cls.model.train()

    def _vision_grads_are_zero(self) -> bool:
        grads = [param.grad for param in self.model.model.visual.parameters() if param.grad is not None]
        return bool(grads) and all(float(grad.abs().max()) == 0.0 for grad in grads)

    def test_placeholder_anchor_is_zero_with_zero_gradient(self) -> None:
        """The anchor keeps loss value and gradient at zero while running the tower."""
        self.model.zero_grad(set_to_none=True)
        anchor = placeholder_vision_anchor(self.model)
        self.assertIsNotNone(anchor)
        self.assertEqual(float(anchor.detach()), 0.0)
        self.assertTrue(anchor.requires_grad)
        anchor.backward()
        self.assertTrue(self._vision_grads_are_zero())

    def test_text_only_forward_runs_placeholder_vision_under_dp(self) -> None:
        """A text-only batch on a multi-rank job executes the vision tower once via the hook."""
        self.model.zero_grad(set_to_none=True)
        calls = []
        handle = self.model.model.visual.register_forward_hook(lambda *_args: calls.append(1))
        device = next(self.model.parameters()).device
        ids = torch.tensor([[1, 2, 3, 5, 6, 7]], device=device)
        try:
            with mock.patch.object(vision_parallel.dist, "is_initialized", return_value=True), \
                    mock.patch.object(vision_parallel.dist, "get_world_size", return_value=2):
                output = self.model(input_ids=ids, labels=ids)
            self.assertEqual(len(calls), 1)
            self.assertTrue(torch.isfinite(output.loss))
            output.loss.backward()
            self.assertTrue(self._vision_grads_are_zero())
            calls.clear()
            self.model.zero_grad(set_to_none=True)
            output = self.model(input_ids=ids, labels=ids)
            self.assertEqual(calls, [])
        finally:
            handle.remove()

    def test_cp_image_shard_uses_shared_chunk_loss(self) -> None:
        """The HF image path uses the shared loss with targets already shifted across CP."""
        self.assertIs(QWEN3_5_MOE_SPEC.loss(), chunk_loss)
        device = next(self.model.parameters()).device
        ids = torch.tensor([[1, VISION_START_TOKEN_ID, IMAGE_TOKEN_ID, VISION_END_TOKEN_ID, 8, 9]], device=device)
        targets = ids[:, 1:4].contiguous()
        geometry = batch.QwenVLMCPInputs(0, 3, ids, torch.ones_like(ids), None, targets, 2)
        inputs = {
            "input_ids": ids[:, :3],
            "vlm_cp_inputs": geometry,
            "pixel_values": torch.randn(4, 3 * 16 * 16, device=device),
            "image_grid_thw": torch.tensor([[1, 2, 2]], device=device),
        }
        expected = self.model(**inputs).loss.detach()
        chunked = self.model(**inputs, chunk_loss_targets=targets, chunk_loss_mask=None,
                             chunk_loss_ignore_index=-100, chunk_loss_chunk_size=2)
        self.assertEqual(chunked.valid_token_count.item(), 3)
        torch.testing.assert_close(chunked.loss_sum / chunked.valid_token_count, expected)

    def test_cp_text_shard_keeps_zero_vision_gradient(self) -> None:
        """An empty-supervision CP slice must still join vision backward exactly once."""
        self.model.zero_grad(set_to_none=True)
        ids = torch.tensor([[1, 2, 3, 8, 9, 10]], device=next(self.model.parameters()).device)
        geometry = batch.QwenVLMCPInputs(
            3, 6, ids, torch.ones_like(ids), None, torch.full_like(ids[:, 3:], -100), 2,
        )
        with mock.patch.object(vision_parallel.dist, "is_initialized", return_value=True), \
                mock.patch.object(vision_parallel.dist, "get_world_size", return_value=2), \
                mock.patch.object(vision_parallel, "placeholder_vision_anchor", wraps=placeholder_vision_anchor) as anchor:
            output = self.model(input_ids=ids[:, 3:], vlm_cp_inputs=geometry)
        anchor.assert_called_once_with(self.model)
        self.assertEqual(output.loss.item(), 0.0)
        output.loss.backward()
        self.assertTrue(self._vision_grads_are_zero())


class TestQwenVLMTailAlignment(unittest.TestCase):
    """The tail alignment grows with the CP degree so each rank owns whole GDN chunks."""

    def test_alignment_grows_with_cp_degree(self) -> None:
        """The recipe's 128 stays for CP up to 2 and is raised to 64 tokens per rank beyond that."""
        self.assertEqual([tail_alignment(128, cp) for cp in (1, 2, 4, 8)], [128, 128, 256, 512])

    def test_alignment_keeps_a_larger_configured_value(self) -> None:
        """A configured alignment above the CP minimum is kept when it stays divisible."""
        self.assertEqual(tail_alignment(1024, 4), 1024)

    def test_alignment_rejects_non_divisible_and_invalid_values(self) -> None:
        """Values that cannot give every rank whole chunks, or are not positive, are rejected."""
        with self.assertRaises(ValueError):
            tail_alignment(300, 4)
        with self.assertRaises(ValueError):
            tail_alignment(0, 1)

    def test_sdpa_wrapper_dispatches_on_kv_heads(self) -> None:
        """Pure Ulysses is used while the CP degree divides the KV heads, Hybrid CP beyond that."""
        calls = []
        module = SimpleNamespace(config=SimpleNamespace(num_key_value_heads=2))
        mesh = SimpleNamespace(size=lambda: 1)

        def fake_hybrid(*_args):
            calls.append(("hybrid", _args[-1]))
            return "hybrid"

        def fake_ulysses(*_args):
            calls.append(("ulysses",))
            return "ulysses"

        with mock.patch.object(batch, "sdpa_hf_hybrid_cp_wrapper", fake_hybrid), \
                mock.patch.object(batch, "sdpa_hf_ulysses_cp_wrapper", fake_ulysses):
            for cp_size in (2, 4, 8):
                mesh.size = lambda cp_size=cp_size: cp_size
                self.assertEqual(qwen_hf_sdpa_cp_wrapper(module, None, None, mesh, None), calls[-1][0])
        self.assertEqual(calls, [("ulysses",), ("hybrid", 2), ("hybrid", 2)])

    def test_cp4_keeps_global_shift_and_conversation_boundaries(self) -> None:
        """Turn delimiters share a row and each CP shard sees the next global label."""
        ids = torch.arange(130).reshape(1, -1)
        source = {"input_ids": ids, "labels": ids.clone(),
                  "cu_seq_lens": torch.tensor([0, 129, 130], dtype=torch.int32)}
        targets = []
        for rank in range(4):
            mesh = SimpleNamespace(cp_size=4, cp_rank=rank, tp_size=1, sequence_parallel=False)
            batcher = QwenHFVLMParallelBatch(
                mesh_context=mesh, device="cpu", sequence_alignment=128,
                dataloader_context=DataLoaderParallelContext(
                    distributed_enabled=True, cp_rank=rank, cp_world_size=4,
                ),
            )
            padded = batcher._pad(source)  # pylint: disable=protected-access
            self.assertEqual(padded["cu_seq_lens"].tolist(), [0, 256])
            model_inputs, loss_inputs = batcher(None, external_batch=source)
            self.assertEqual(tuple(model_inputs["input_ids"].shape), (1, 64))
            targets.append(loss_inputs["shift_labels"])
        shifted = torch.cat(targets, dim=1)
        torch.testing.assert_close(shifted[:, :129], ids[:, 1:])
        self.assertTrue(shifted[:, 129:].eq(-100).all())
        self.assertEqual(source["cu_seq_lens"].tolist(), [0, 129, 130])


if __name__ == "__main__":
    unittest.main()
