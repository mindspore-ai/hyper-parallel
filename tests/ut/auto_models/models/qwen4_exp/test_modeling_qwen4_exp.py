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

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForConditionalGeneration,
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
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.qwen4_exp.checkpoint import GDNCheckpointLayout
from hyper_parallel.models.qwen4_exp.components.moe import Qwen4ExpTextSparseMoeBlock
from hyper_parallel.models.qwen4_exp.components.vision import (
    Qwen4ExpVisionPatchProjection,
)
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForTraining
from hyper_parallel.models.qwen4_exp.validation import _ReferenceDraft
from tests.common.mark_utils import arg_mark

_CONFIG = Path(__file__).with_name("tiny_config.json")


def tiny_config() -> Qwen4ExpConfig:
    """Use all mathematical branches at small dimensions without external assets."""
    config = Qwen4ExpConfig.from_json_file(str(_CONFIG))
    config.text_config.dtype = "float32"
    config.vision_config.dtype = "float32"
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    return config


def native_layout(name: str, value: torch.Tensor, config: Qwen4ExpConfig) -> torch.Tensor:
    """Restore source Q/K/V rows, including the corresponding gradient rows."""
    if name.endswith((".linear_attn.in_proj_qkv.weight", ".linear_attn.conv1d.weight")):
        return GDNCheckpointLayout(reverse=True).convert({"weight": value}, ["weight"], ["weight"], config=config)[
            "weight"
        ]
    return value


class TestDirectModel(unittest.TestCase):
    """Exercise executable final modules without recipe replacements."""

    def setUp(self) -> None:
        """Keep CPU tests deterministic and bounded."""
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def tearDown(self) -> None:
        """Restore the caller's CPU execution policy."""
        torch.set_num_threads(self.old_threads)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_direct_components_and_no_capture_hook(self) -> None:
        """Feature: Construct final modules on meta without installing dynamic forwards.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        with torch.device("meta"):
            model = Qwen4ExpForTraining(tiny_config())
        self.assertIsInstance(model.model.language_model.layers[0].linear_attn, GatedDeltaNetModule)
        self.assertIsInstance(model.model.language_model.layers[0].mlp.experts, GroupedExpertsModule)
        self.assertEqual(model.model.language_model.layers[0].linear_attn.norm.activation, "sigmoid")
        self.assertTrue(model.model.language_model.layers[0].linear_attn.qk_norm_in_fp32)
        self.assertFalse(model.model.language_model.hyper_connection_mixer._forward_pre_hooks)
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        for module in model.modules():
            if isinstance(module, (GatedDeltaNetModule, GroupedExpertsModule)):
                self.assertFalse(module._hp_reset_after_materialization)
        self.assertTrue(all("forward" not in vars(module) for module in model.modules()))

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_multimodal_hf_forward_and_gradients(self) -> None:
        """Feature: Match independent HF logits, auxiliary loss and all backbone gradients.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        config = tiny_config()
        config.hp_mtp_loss_weight = 0.0
        candidate = Qwen4ExpForTraining(deepcopy(config))
        reference = Qwen4ExpForConditionalGeneration(deepcopy(config))
        state = {
            name: native_layout(name, value, config)
            for name, value in candidate.state_dict().items()
            if not name.startswith("mtp.")
        }
        reference.load_state_dict(state, strict=True)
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
                        native_layout(name, gradient, config), parameter.grad, atol=3e-6, rtol=3e-4
                    )

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_mtp_matches_independent_draft(self) -> None:
        """Feature: Retain the HF draft equation and gradient through the explicit streams.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        model = Qwen4ExpForTraining(tiny_config())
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

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_checkpoint_layout_roundtrip(self) -> None:
        """Feature: Projection and depthwise-convolution row transformations are reversible.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        config = tiny_config()
        for shape in ((160, 64), (160, 1, 4)):
            with self.subTest(shape=shape):
                source = torch.arange(torch.tensor(shape).prod()).reshape(shape)
                operation = GDNCheckpointLayout()
                grouped = operation.convert({"w": source}, ["w"], ["w"], config=config)
                restored = operation.reverse_op.convert(grouped, ["w"], ["w"], config=config)
                torch.testing.assert_close(restored["w"], source, rtol=0, atol=0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_bf16_moe_shared_branch_gradients(self) -> None:
        """Feature: Preserve BF16 accumulation through shared, routed and router branches.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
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

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_saved_checkpoint_roundtrip(self) -> None:
        """Feature: Reload the public saved format without double-interleaving GDN rows.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        model = Qwen4ExpForTraining(tiny_config())
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = Qwen4ExpForTraining.from_pretrained(directory, local_files_only=True)
        self.assertEqual(model.state_dict().keys(), restored.state_dict().keys())
        for name, value in model.state_dict().items():
            with self.subTest(parameter=name):
                torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_cached_inference_is_explicitly_rejected(self) -> None:
        """Feature: Training components must not silently return incorrect cached decoding.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
        model = Qwen4ExpForTraining(tiny_config())
        with self.assertRaisesRegex(ValueError, "cache"):
            model(input_ids=torch.tensor([[10, 11]]), use_cache=True)

    @arg_mark(
        plat_marks=["cpu_linux", "cpu_macos", "cpu_windows"],
        level_mark="level0",
        card_mark="onecard",
        essential_mark="essential",
    )
    def test_patch_projection_matches_conv3d(self) -> None:
        """Feature: Preserve complete-patch convolution outputs and input/parameter gradients.
        Description: Exercise the stated contract with independent inputs or reference outputs.
        Expectation: All numerical and structural assertions pass.
        """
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
