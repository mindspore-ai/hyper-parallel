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
# pylint: disable=wrong-import-position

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

from hyper_parallel.components.checkpoint.huggingface_load_planner import (
    load_hf_checkpoint,
)
from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.encoder_parallel.runtime import decoder_input_layout
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models import HyperAutoModelForImageTextToText, qwen4_exp
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models.module_build import model_weight_mapping
from hyper_parallel.models.qwen4_exp.components.checkpoint import convert_gdn_state
from hyper_parallel.models.qwen4_exp.components.gated_delta_net import (
    Qwen4ExpCPGatedDeltaNet,
    Qwen4ExpTextGatedDeltaNet,
    build_gated_delta_net,
)
from hyper_parallel.models.qwen4_exp.components.moe import (
    Qwen4ExpTextSparseMoeBlock,
)
from hyper_parallel.models.qwen4_exp.components.vision import (
    Qwen4ExpVisionPatchProjection,
)
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
)
from hyper_parallel.models.qwen4_exp.qwen4_exp_spec import MODEL_SPEC
from hyper_parallel.models.qwen4_exp.validation import build_validation_model
from hyper_parallel.models.qwen4_exp.validation.validation import _ReferenceDraft
from hyper_parallel.trainer.config.parser import load_training_config
from tests.ut.auto_models.models.qwen4_exp.test_encoder_parallel import single_card_runtime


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
    """Exercise executable final modules without recipe replacements."""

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
                # Both public spellings are exercised below. HF 5.19 exposes the previous name.
                expected = list(reference.parameters)
                if "past_key_values" in expected and "cache" in candidate.parameters:
                    expected[expected.index("past_key_values")] = "cache"
                self.assertEqual(list(candidate.parameters), expected)

    def test_causal_lm_embeddings_and_tuple(self) -> None:
        """Compare the text-only class, embedded inputs and tuple outputs with HF."""
        config = tiny_config().text_config
        candidate = qwen4_exp.Qwen4ExpForCausalLM(deepcopy(config))
        reference = hf.Qwen4ExpForCausalLM(config)
        reference.load_state_dict(convert_gdn_state(candidate.state_dict(), config, to_hf=True), strict=True)
        tokens = torch.arange(16).unsqueeze(0)
        expected = reference(tokens, labels=tokens, use_cache=False, return_dict=False)
        actual = candidate(
            inputs_embeds=candidate.get_input_embeddings()(tokens), ple_input_ids=tokens,
            labels=tokens, use_cache=False, return_dict=False,
        )
        self.assertIsInstance(actual, tuple)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_direct_training_components(self) -> None:
        """No recipe or post-construction rewrites are needed for the final training tree."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        self.assertIsNone(MODEL_SPEC.replacements)
        self.assertIsInstance(model.model.visual.patch_embed.proj, Qwen4ExpVisionPatchProjection)
        for index, layer in enumerate(model.model.language_model.layers):
            if layer.layer_type == "linear_attention":
                attention = layer.linear_attn
                self.assertIsInstance(attention, Qwen4ExpTextGatedDeltaNet)
                self.assertEqual(attention.layer_idx, index)
                self.assertEqual(attention.norm.activation, "sigmoid")
                self.assertEqual(get_family_build_info(attention).origin, "direct")
                self.assertNotIn("run_local_core", vars(attention))

    def test_gdn_context_selects_ulysses(self) -> None:
        """Select the CP implementation before creating communication groups."""
        config = tiny_config().text_config
        attention = build_gated_delta_net(config, 1, context={"cp_size": 2})
        self.assertIsInstance(attention, Qwen4ExpCPGatedDeltaNet)
        self.assertEqual(attention.layer_idx, 1)
        self.assertIsNone(attention.ulysses_degree)
        self.assertEqual(get_family_build_info(attention).origin, "direct")
        self.assertIs(type(attention).run_local_core, Qwen4ExpTextGatedDeltaNet.run_local_core)
        with self.assertRaisesRegex(ValueError, "divide"):
            build_gated_delta_net(config, 1, context={"cp_size": 3})

    def test_cache_argument_compatibility(self) -> None:
        """Both Transformers keyword spellings must reach the training-only cache guard."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        ids = torch.arange(16).unsqueeze(0)
        for module in (model, model.model.language_model):
            with self.subTest(module=type(module).__name__):
                current = module(ids, cache=None, use_cache=False, return_dict=False)
                previous = module(ids, past_key_values=None, use_cache=False, return_dict=False)
                torch.testing.assert_close(current, previous, atol=0, rtol=0)
                for keyword in ("cache", "past_key_values"):
                    with self.assertRaisesRegex(ValueError, "use_cache=False"):
                        module(ids, **{keyword: object()}, use_cache=False)

    def test_recipe_online_batch(self) -> None:
        """Keep media, positions and unshifted labels global before CP slices the fused embeddings."""
        config = load_training_config(Path(qwen4_exp.__file__).parent / "recipe" / "qwen4_exp.yaml")
        self.assertFalse(config.plan_overrides)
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
        recipe = Path(qwen4_exp.__file__).parent / "recipe" / "qwen4_exp.yaml"
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            first = build_validation_model(directory, str(recipe))
            torch.manual_seed(42)
            second = build_validation_model(directory, str(recipe))
        layers = first.model.language_model.layers
        self.assertIsInstance(layers[0].linear_attn, GatedDeltaNetModule)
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

    def test_encoder_parallel_training(self) -> None:
        """Compare the recipe, transport, multimodal RoPE, PLE and MTP against ordinary training."""
        recipe = Path(qwen4_exp.__file__).parent / "recipe" / "train_encoder_parallel.yaml"
        config = load_training_config(recipe)
        with TemporaryDirectory() as directory:
            tiny_config().save_pretrained(directory)
            candidate = build_validation_model(directory, str(recipe))
            reference = build_validation_model(directory)
        reference.load_state_dict(candidate.state_dict(), strict=True)
        runtime = single_card_runtime(candidate, packed_attention=True, projector_mode="sharded_dispatch",
                                      balance_cost="encoder_flops")
        get_batch = config.dataloader.get_batch.build(
            mesh_context=MeshContext(), dataloader_context=DataLoaderParallelContext(), device="cpu")
        get_batch.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
        ids = torch.tensor([[10, 502, 500, 503, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]])
        source = dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone(),
                      pixel_values=torch.linspace(0, 1, 6144).reshape(4, -1),
                      image_grid_thw=torch.tensor([[1, 2, 2]]), mm_token_type_ids=ids.eq(500).int())
        source["labels"][:, :4] = -100
        inputs, _ = get_batch(iter([source.copy()]))
        self.assertNotIn("pixel_values", inputs)
        self.assertTrue(inputs["encoder_parallel_plan"].active)
        self.assertIn("image_grid_thw", inputs)
        expected = reference(**source, use_cache=False)
        actual = candidate(**inputs, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits)
        torch.testing.assert_close(actual.loss, expected.loss)
        actual.loss.backward()
        expected.loss.backward()
        for name, param in candidate.named_parameters():
            with self.subTest(name=name):
                torch.testing.assert_close(param.grad, reference.get_parameter(name).grad)
        mesh = init_device_mesh("cpu", (1, 1, 2), mesh_dim_names=("dp", "tp", "cp"),
                                rank_list=(0, 1), init_backend=False)
        sharding = ShardingPlanner().plan(candidate, mesh, tp_size=1, cp_size=2)
        self.assertIn("model.visual.blocks.0.attn", sharding.modules)
        runtime.mesh_context.cp_size = 2
        runtime.mesh_context.cp_rank = 1
        layout = decoder_input_layout(runtime, source)
        self.assertEqual((layout.global_start, layout.global_stop), (8, 16))
        with self.assertRaisesRegex(ValueError, "divisible"):
            decoder_input_layout(runtime, {"input_ids": ids[:, :-1]})
        text_ids = torch.arange(16).unsqueeze(0) + 10
        text = {"input_ids": text_ids, "attention_mask": torch.ones_like(text_ids), "labels": text_ids}
        runtime.mesh_context.cp_size = 1
        runtime.mesh_context.cp_rank = 0
        text_inputs, _ = get_batch(iter([text.copy()]))
        self.assertFalse(text_inputs["encoder_parallel_plan"].active)
        torch.testing.assert_close(candidate(**text_inputs).logits, reference(**text).logits)

    def test_multimodal_hf_forward_and_gradients(self) -> None:
        """Match independent HF logits, auxiliary loss and all backbone gradients."""
        config = tiny_config()
        candidate = Qwen4ExpForConditionalGeneration(deepcopy(config))
        reference = HFModel(deepcopy(config))
        source = convert_gdn_state(candidate.state_dict(), config.text_config, to_hf=True)
        reference.load_state_dict(source, strict=True)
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
        gradients = {name: parameter.grad for name, parameter in candidate.named_parameters()}
        gradients = convert_gdn_state(gradients, config.text_config, to_hf=True)
        for name, parameter in reference.named_parameters():
            gradient = gradients[name]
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
        """Load HF expert and PLE shards, then export the trained layout back to the unmodified HF class."""
        native = HFModel(tiny_config())
        expected = convert_gdn_state(native.state_dict(), native.config.text_config)
        with TemporaryDirectory() as directory, TemporaryDirectory() as exported:
            native.save_pretrained(directory)
            direct = Qwen4ExpForConditionalGeneration.from_pretrained(directory, local_files_only=True)
            torch.testing.assert_close(direct.state_dict(), expected, atol=0, rtol=0)
            model = HyperAutoModelForImageTextToText.from_pretrained(
                directory, model_init_dtype="float32", local_files_only=True
            )
            self.assertIsInstance(model, Qwen4ExpForConditionalGeneration)
            torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)
            self.assertTrue(CheckpointManager(model).save_pretrained(exported))
            restored = HFModel.from_pretrained(exported, local_files_only=True)
            torch.testing.assert_close(restored.state_dict(), native.state_dict(), atol=0, rtol=0)

    def test_model_owned_checkpoint_mapping(self) -> None:
        """Feature: Standalone checkpoint loading.
        Description: Pass the model's rules to the unmodified DCP reader.
        Expectation: GDN rows, experts and n-gram tables reproduce the original HF state.
        """
        native = HFModel(tiny_config())
        candidate = Qwen4ExpForConditionalGeneration(tiny_config())
        self.assertIs(type(candidate).config_class, Qwen4ExpConfig)
        self.assertIsInstance(candidate.config, Qwen4ExpConfig)
        self.assertIs(native.config_class, Qwen4ExpConfig)
        with TemporaryDirectory() as directory:
            native.save_pretrained(directory)
            load_hf_checkpoint(candidate, directory, weights_mapping=model_weight_mapping(candidate))
        restored = convert_gdn_state(candidate.state_dict(), candidate.config.text_config, to_hf=True)
        torch.testing.assert_close(restored, native.state_dict(), atol=0, rtol=0)

    def test_fresh_model_exports_hf_layout(self) -> None:
        """Export from scratch without relying on conversions cached during pretrained loading."""
        model = Qwen4ExpForConditionalGeneration(tiny_config())
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = HFModel.from_pretrained(directory, local_files_only=True)
            expected = convert_gdn_state(model.state_dict(), model.config.text_config, to_hf=True)
            torch.testing.assert_close(restored.state_dict(), expected, atol=0, rtol=0)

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
