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
"""Direct Qwen4 construction, HF parity and checkpoint-layout regression tests."""

import inspect
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("transformers.models.qwen4_exp", reason="Requires the optional Qwen4 Exp HF architecture")

from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration as HFModel,
)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextSparseMoeBlock as HFMoE,
)

from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models import qwen4_exp
from hyper_parallel.models.qwen4_exp.adapter.moe import (
    Qwen4ExpTextSparseMoeBlock,
)
from hyper_parallel.models.qwen4_exp.adapter.validation import (
    _ReferenceDraft,
    build_validation_model,
)
from hyper_parallel.models.qwen4_exp.adapter.vision import (
    Qwen4ExpVisionPatchProjection,
)
from hyper_parallel.models.qwen4_exp.adapter.vlm import (
    Qwen4ExpForConditionalGeneration,
)
from hyper_parallel.trainer.config.parser import load_training_config

_CONFIG = Path(__file__).with_name("tiny_config.json")


def tiny_config() -> Qwen4ExpConfig:
    """Use all mathematical branches at small dimensions without external assets."""
    config = Qwen4ExpConfig.from_json_file(str(_CONFIG))
    config.text_config.dtype = "float32"
    config.vision_config.dtype = "float32"
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    return config


class TestDirectModel(unittest.TestCase):
    """Compare the HF-layout model and the materialized Trainer recipe."""

    def setUp(self) -> None:
        """Keep CPU tests deterministic and bounded."""
        # HyperAutoModel otherwise materializes on the host accelerator while the HF fixtures stay on CPU.
        device = patch(
            "hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu")
        )
        device.start()
        self.addCleanup(device.stop)
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def tearDown(self) -> None:
        """Restore the caller's CPU execution policy."""
        torch.set_num_threads(self.old_threads)

    def test_public_api(self) -> None:
        """Expose each HF model and accept its positional and keyword arguments."""
        self.assertEqual(set(qwen4_exp.__all__), set(hf.__all__))
        for name in hf.__all__:
            with self.subTest(model=name):
                candidate = inspect.signature(getattr(qwen4_exp, name).forward)
                reference = inspect.signature(getattr(hf, name).forward)
                self.assertEqual(list(candidate.parameters), list(reference.parameters))

    def test_causal_lm_embeddings_and_tuple(self) -> None:
        """Compare the text-only class, embedded inputs and tuple outputs with HF."""
        config = tiny_config().text_config
        candidate = qwen4_exp.Qwen4ExpForCausalLM(deepcopy(config))
        reference = hf.Qwen4ExpForCausalLM(config)
        reference.load_state_dict(candidate.state_dict(), strict=True)
        tokens = torch.arange(16).unsqueeze(0)
        expected = reference(tokens, labels=tokens, use_cache=False, return_dict=False)
        actual = candidate(
            inputs_embeds=candidate.get_input_embeddings()(tokens), ple_input_ids=tokens,
            labels=tokens, use_cache=False, return_dict=False,
        )
        self.assertIsInstance(actual, tuple)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_recipe_online_batch(self) -> None:
        """Keep media, positions and unshifted labels global before CP slices the fused embeddings."""
        config = load_training_config(Path(qwen4_exp.__file__).parent / "recipes" / "train.yaml")
        self.assertGreater(config.training.epochs * config.training.max_steps, 0)
        target = config.dataloader.get_batch
        self.assertTrue(issubclass(target.callable, OmniParallelBatch))
        ids = torch.tensor([[502, 500, 503, 10, 11, 12]])
        source = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "mm_token_type_ids": ids.eq(500).int(),
            "labels": torch.tensor([[-100, -100, -100, -100, 11, 12]]),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.ones(4, 1536),
        }
        for rank in range(2):
            context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
            batch = target.build(mesh_context=MeshContext(), dataloader_context=context, device="cpu")
            inputs, loss = batch(iter([source]))
            torch.testing.assert_close(inputs, source)
            torch.testing.assert_close(loss["labels"], source["labels"])

    def test_recipe_materialization(self) -> None:
        """Rebuild the recipe on meta twice and catch uninitialized router or draft weights."""
        recipe = Path(qwen4_exp.__file__).parent / "recipes" / "train.yaml"
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            first = build_validation_model(directory, str(recipe))
            torch.manual_seed(42)
            second = build_validation_model(directory, str(recipe))
        layers = first.model.language_model.layers
        self.assertIsInstance(layers[0].linear_attn, GatedDeltaNetModule)
        self.assertIn("run_local_core", vars(layers[0].linear_attn))
        self.assertIsInstance(layers[0].mlp.experts, GroupedExpertsModule)
        self.assertEqual(layers[0].linear_attn.norm.activation, "sigmoid")
        self.assertTrue(torch.isfinite(first.model.language_model.rotary_emb.inv_freq).all())
        for name, value in first.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(value, second.get_parameter(name), rtol=0, atol=0)
        tokens = torch.arange(16).unsqueeze(0)
        output = first(tokens, labels=tokens)
        output.loss.backward()
        self.assertTrue(torch.isfinite(output.loss))
        self.assertGreater(first.mtp.fc_hidden.weight.grad.norm().item(), 0)

    def test_multimodal_hf_forward_and_gradients(self) -> None:
        """Match independent HF logits, auxiliary loss and all backbone gradients."""
        config = tiny_config()
        candidate = Qwen4ExpForConditionalGeneration(deepcopy(config))
        reference = HFModel(deepcopy(config))
        reference.load_state_dict(candidate.state_dict(), strict=True)
        ids = torch.tensor([[10, 502, 500, 503, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]])
        mask = torch.ones_like(ids)
        mask[:, 0] = 0
        labels = ids.clone()
        labels[:, :4] = -100
        pixels = torch.linspace(0, 1, 6144).reshape(4, -1)
        options = {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": ids.eq(500).int(),
            "use_cache": False,
            "output_router_logits": True,
            "output_hidden_states": True,
        }
        expected, actual = reference(**options), candidate(**options)
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.aux_loss, expected.aux_loss, atol=2e-6, rtol=2e-5)
        self.assertEqual(len(actual.hidden_states), len(expected.hidden_states))
        for actual_hidden, expected_hidden in zip(actual.hidden_states, expected.hidden_states):
            torch.testing.assert_close(actual_hidden, expected_hidden, atol=2e-6, rtol=2e-5)
        expected.loss.backward()
        actual.loss.backward()
        for name, parameter in reference.named_parameters():
            gradient = candidate.get_parameter(name).grad
            with self.subTest(parameter=name):
                if parameter.grad is None:
                    self.assertIsNone(gradient)
                else:
                    self.assertIsNotNone(gradient)
                    torch.testing.assert_close(
                        gradient, parameter.grad, atol=3e-6, rtol=3e-4
                    )

    def test_mtp_matches_independent_draft(self) -> None:
        """Retain the HF draft equation and gradient through the explicit streams."""
        config = tiny_config()
        config.hp_mtp_loss_weight = 0.1
        model = Qwen4ExpForConditionalGeneration(config)
        reference = _ReferenceDraft(deepcopy(model.mtp.config))
        reference.load_state_dict(model.mtp.state_dict(), strict=True)
        hidden = torch.randn(1, 16, 256)
        embedding = torch.randn(1, 16, 64)
        positions = torch.arange(16).view(1, 1, -1).expand(3, -1, -1)
        mask = torch.ones(1, 1, 16, 16, dtype=torch.bool).tril()
        expected = reference(hidden, embedding, positions, mask)
        actual = model.mtp(hidden, embedding, positions, mask)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        expected.square().mean().backward()
        actual.square().mean().backward()
        for name, parameter in reference.named_parameters():
            with self.subTest(parameter=name):
                gradient = model.mtp.get_parameter(name).grad
                if parameter.grad is None:
                    self.assertIsNone(gradient)
                else:
                    torch.testing.assert_close(gradient, parameter.grad, atol=2e-6, rtol=3e-4)

    def test_bf16_expert_slot_order(self) -> None:
        """Match HF's slot-first expert rows and restore the original token-first route positions."""
        experts = Qwen4ExpTextSparseMoeBlock(tiny_config().text_config).experts
        hidden = torch.arange(3, dtype=torch.bfloat16).unsqueeze(1)
        routes = torch.tensor([[2, 1], [1, 0], [0, 2]])
        packed, ids, counts, _, inverse = experts.permute(hidden, routes, torch.ones_like(routes, dtype=hidden.dtype))
        torch.testing.assert_close(packed, hidden[[2, 1, 1, 0, 0, 2]], atol=0, rtol=0)
        torch.testing.assert_close(ids[inverse], routes.flatten(), atol=0, rtol=0)
        torch.testing.assert_close(packed[inverse], hidden.repeat_interleave(2, dim=0), atol=0, rtol=0)
        torch.testing.assert_close(counts, routes.flatten().bincount(minlength=experts.config.num_experts))

    def test_bf16_moe_shared_branch_gradients(self) -> None:
        """Preserve BF16 accumulation through shared, routed and router branches."""
        config = tiny_config().text_config
        reference = HFMoE(config).bfloat16()
        candidate = Qwen4ExpTextSparseMoeBlock(config).bfloat16()
        for parameter in reference.parameters():
            torch.nn.init.normal_(parameter, std=0.02)
        candidate.load_state_dict(reference.state_dict(), strict=True)
        hidden = torch.randn(1, 16, config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        other = hidden.detach().clone().requires_grad_()
        expected, actual = reference(hidden), candidate(other)
        gradient = torch.randn_like(expected)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(other.grad, hidden.grad, atol=0, rtol=0)
        for name, parameter in reference.named_parameters():
            with self.subTest(parameter=name):
                torch.testing.assert_close(candidate.get_parameter(name).grad, parameter.grad, atol=0, rtol=0)

    def test_saved_checkpoint_roundtrip(self) -> None:
        """Round-trip a Transformers checkpoint through the public model."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = Qwen4ExpForConditionalGeneration.from_pretrained(directory, local_files_only=True)
        self.assertEqual(model.state_dict().keys(), restored.state_dict().keys())
        for name, value in model.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)

    def test_cached_inference_is_explicitly_rejected(self) -> None:
        """Training components must not silently return incorrect cached decoding."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        with self.assertRaisesRegex(ValueError, "cache"):
            model(input_ids=torch.tensor([[10, 11]]), use_cache=True)

    def test_patch_projection_matches_conv3d(self) -> None:
        """Preserve complete-patch convolution outputs and input/parameter gradients."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                # Quantize identical weights, then use FP32 convolution as the accumulation oracle.
                reference = torch.nn.Conv3d(3, 64, (2, 16, 16), stride=(2, 16, 16)).to(dtype).float()
                candidate = Qwen4ExpVisionPatchProjection(3, 64, (2, 16, 16)).to(dtype)
                candidate.load_state_dict(reference.state_dict(), strict=True)
                patches = torch.randn(4, 3, 2, 16, 16, dtype=dtype, requires_grad=True)
                other = patches.detach().clone().requires_grad_()
                expected, actual = reference(patches.float()), candidate(other)
                gradient = torch.randn_like(actual) / actual.numel()
                expected.backward(gradient.float())
                actual.backward(gradient)
                pairs = [(actual, expected), (other.grad, patches.grad)]
                pairs.extend(
                    (candidate.get_parameter(name).grad, parameter.grad)
                    for name, parameter in reference.named_parameters()
                )
                for index, (value, oracle) in enumerate(pairs):
                    if dtype == torch.float32:
                        torch.testing.assert_close(value, oracle, atol=2e-6, rtol=2e-5)
                    else:
                        error = value.float() - oracle.float()
                        relative_error = error.norm() / oracle.float().norm().clamp_min(1e-12)
                        self.assertLessEqual(relative_error.item(), 0.004)
                        if index > 0:
                            self.assertLessEqual(error.abs().max().item(), 2e-4)
        with self.assertRaisesRegex(ValueError, "complete"):
            candidate(torch.zeros(1, 3, 2, 32, 16, dtype=dtype))
