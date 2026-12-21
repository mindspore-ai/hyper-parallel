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
"""CPU contracts for V4.1 direct construction through the public grouped-expert family."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import EPMegaGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41BuildOptions
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41MoE


def _cpu_grouped_matmul(inputs: torch.Tensor, weights: torch.Tensor, *, group_list: torch.Tensor) -> torch.Tensor:
    """Replace only the accelerator GEMM boundary with differentiable CPU matrix multiplication."""
    counts = torch.diff(group_list, prepend=group_list.new_zeros(1))
    expert_ids = torch.arange(counts.numel()).repeat_interleave(counts)
    return torch.bmm(inputs.unsqueeze(1), weights.index_select(0, expert_ids)).squeeze(1)


class TestV41MegaFamily(unittest.TestCase):
    """Check expert selection at the direct MoE construction boundary."""

    @staticmethod
    def _experts(ep_size: int, megakernel: bool) -> GroupedExpertsModule:
        config = DeepseekV4Config.from_dict({
            "hidden_size": 16, "moe_intermediate_size": 24, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "num_hidden_layers": 4, "swiglu_limit": 1.5,
        })
        options = DeepseekV41BuildOptions(use_mega_moe=megakernel)
        return DeepseekV41MoE(config, context={"ep_size": ep_size}, options=options).experts

    def test_direct_expert_selection(self) -> None:
        """Feature: DeepSeek-V4.1 expert families.
        Description: Construct the decoder MoE with each EP backend.
        Expectation: Each backend preserves the recipe dimensions, output routing and clamp.
        """
        for megakernel, expected in ((False, EPGroupedExperts), (True, EPMegaGroupedExperts)):
            with self.subTest(megakernel=megakernel):
                experts = self._experts(2, megakernel)
                self.assertIs(type(experts), expected)
                self.assertEqual(experts.config.top_k, 2)
                self.assertEqual(experts.config.num_layers, 4)
                self.assertEqual(experts.config.routing_weight_mode, "output")
                self.assertEqual(experts.config.swiglu_limit, 1.5)

    def test_mega_target_warns_and_falls_back_to_ordinary_gmm_for_ep_one(self) -> None:
        """Feature: DeepSeek-V4.1 expert families.
        Description: Select Mega with EP=1 and compare against ordinary grouped matmul.
        Expectation: Outputs and gradients match with identical weights.
        """
        ordinary = self._experts(1, False).double()
        with self.assertWarnsRegex(UserWarning, "EP=1 falls back"):
            fallback = self._experts(1, True).double()
        self.assertIs(type(fallback), GroupedExpertsModule)
        fallback.load_state_dict(ordinary.state_dict())
        hidden = (torch.randn(4, 16, dtype=torch.float64) * 20).requires_grad_()
        counts = torch.tensor([2, 1, 0, 1])
        prefix = "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts"
        with patch(prefix + ".grouped_matmul", side_effect=_cpu_grouped_matmul), \
                patch(prefix + ".swiglu", side_effect=AssertionError("clamped path used unclamped NPU SwiGLU")):
            actual = fallback.compute_experts(hidden, counts, fallback.gate_up_proj, fallback.down_proj)
            expected = ordinary.compute_experts(hidden, counts, ordinary.gate_up_proj, ordinary.down_proj)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual_grads = torch.autograd.grad(actual.sum(), (hidden, fallback.gate_up_proj, fallback.down_proj))
        expected_grads = torch.autograd.grad(expected.sum(), (hidden, ordinary.gate_up_proj, ordinary.down_proj))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
