# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Qwen3.5-MoE random initialization survives the builder's materialization pass."""

import inspect
import math
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM


def _tiny_config() -> Qwen3_5MoeTextConfig:
    """Return the smallest text configuration covering both layer types."""
    return Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
    )


class _MaterializedModelCase(unittest.TestCase):
    """Shared assertions over a model that went through the builder's pass."""

    def setUp(self) -> None:
        self.config = _tiny_config()
        self.model = Qwen3_5MoeForCausalLM(self.config)
        self.model.to_empty(device="cpu")
        _initialize_model_weights(self.model)

    def assert_std(self, tensor: torch.Tensor, expected: float) -> None:
        """Assert a tensor follows the requested normal initialization."""
        self.assertAlmostEqual(tensor.std().item(), expected, delta=expected * 0.2)

    def test_gdn_projections_and_convolution_follow_initializer_range(self) -> None:
        std = self.config.initializer_range
        gdn = self.model.model.layers[0].linear_attn
        # A family reset would leave kaiming-uniform values (~0.1-0.3) here.
        self.assert_std(gdn.in_proj_qkv.weight, std)
        self.assert_std(gdn.out_proj.weight, std)
        self.assert_std(gdn.conv1d.weight, std)

    def test_gdn_state_matches_the_released_initialization(self) -> None:
        gdn = self.model.model.layers[0].linear_attn
        torch.testing.assert_close(gdn.dt_bias, torch.ones_like(gdn.dt_bias))
        torch.testing.assert_close(gdn.norm.weight, torch.ones_like(gdn.norm.weight))
        low, high = math.log(0.01), math.log(16.0)
        self.assertTrue(bool(((gdn.A_log >= low) & (gdn.A_log <= high)).all()))

    def test_gqa_projections_and_norms(self) -> None:
        std = self.config.initializer_range
        gqa = self.model.model.layers[1].self_attn
        self.assert_std(gqa.linear_qkv.weight, std)
        self.assert_std(gqa.o_proj.weight, std)
        # q_norm/k_norm are offset RMSNorms, whose identity is zero.
        for norm in (gqa.q_norm, gqa.k_norm):
            torch.testing.assert_close(norm.weight, torch.zeros_like(norm.weight))

    def test_experts_use_initializer_range_without_depth_scaling(self) -> None:
        std = self.config.initializer_range
        experts = self.model.model.layers[0].mlp.experts
        # The family default scales down_proj by sqrt(2 * layers); the released
        # checkpoint initializes both projections with the same std.
        self.assert_std(experts.gate_up_proj, std)
        self.assert_std(experts.down_proj, std)

    def test_offset_rms_norm_starts_at_zero(self) -> None:
        norm = self.model.model.layers[0].input_layernorm
        torch.testing.assert_close(norm.weight, torch.zeros_like(norm.weight))


class TestConfigClass(unittest.TestCase):
    """Postponed annotations must not turn config_class into a string."""

    def test_config_class_is_the_text_config(self) -> None:
        self.assertIs(Qwen3_5MoeForCausalLM.config_class, Qwen3_5MoeTextConfig)


class TestInitWeightsBinding(unittest.TestCase):
    """Transformers calls ``self._init_weights(module)`` with exactly one module."""

    def test_init_weights_takes_one_module_argument(self) -> None:
        model = Qwen3_5MoeForCausalLM(_tiny_config())
        parameters = list(inspect.signature(model._init_weights).parameters)
        self.assertEqual(parameters, ["module"])


class TestInitWeightsAfterMaterialization(_MaterializedModelCase):
    """The to_empty → _initialize_model_weights path must keep our values."""

    def test_router_survives_rematerialization(self) -> None:
        """Feature: Native Qwen3.5-MoE initialization.
        Description: Allocate fresh storage after a prior model initialization and poison the router weights.
        Expectation: The Gate family still initializes every router.
        """
        self.model.to_empty(device="cpu")
        with torch.no_grad():
            for layer in self.model.model.layers:
                layer.mlp.gate.weight.fill_(float("nan"))
        experts = self.model.model.layers[0].mlp.experts
        with patch.object(experts, "reset_parameters", wraps=experts.reset_parameters) as reset:
            _initialize_model_weights(self.model)
        reset.assert_not_called()
        for layer in self.model.model.layers:
            weight = layer.mlp.gate.weight
            self.assertTrue(torch.isfinite(weight).all())
            self.assertGreater(weight.std().item(), 0.0)


class TestInitWeightsFromMetaBuild(_MaterializedModelCase):
    """The real meta build must reach the same initialized state."""

    def setUp(self) -> None:
        self.config = _tiny_config()
        with torch.device("meta"):
            self.model = Qwen3_5MoeForCausalLM(self.config)
        self.model.to_empty(device="cpu")
        _initialize_model_weights(self.model)


if __name__ == "__main__":
    unittest.main()
