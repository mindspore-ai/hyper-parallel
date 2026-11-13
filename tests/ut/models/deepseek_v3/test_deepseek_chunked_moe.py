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
"""DeepSeek routing, complete gradients and source checkpoint round trip."""
import copy
import unittest

import torch
from transformers import DeepseekV3Config

from hyper_parallel.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3MoE


class TestDeepseekChunkMoE(unittest.TestCase):
    """Use the native unchunked implementation for forward, routing and all gradient checks."""

    @staticmethod
    def _source(normalize=True):
        config = DeepseekV3Config.from_dict({
            "hidden_size": 16, "intermediate_size": 32, "moe_intermediate_size": 24, "n_routed_experts": 8,
            "n_shared_experts": 1, "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1,
            "norm_topk_prob": normalize, "routed_scaling_factor": 1.7,
        })
        module = DeepseekV3MoE(config)
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        module.gate.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.2, 8))
        return module

    def test_routing_and_complete_gradients(self) -> None:
        """Feature: Native DeepSeek-V3 grouped routing.
        Description: Compare bias-corrected routes with and without normalization over a short tail.
        Expectation: Routing, outputs, complete input and parameter gradients agree.
        """
        torch.manual_seed(913)
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                source = self._source(normalize)
                config = copy.deepcopy(source.config)
                config.moe_chunk_size, config.moe_chunk_overlap = 5, "both"
                config.moe_chunk_overlap_grad, config.moe_chunk_return_overlap = True, "shared"
                config.moe_chunk_cache_bytes = 4096
                candidate = DeepseekV3MoE(config)
                self.assertTrue(candidate.chunk_overlap_grad)
                self.assertEqual(candidate.chunk_return_overlap, "shared")
                self.assertEqual(candidate.chunk_cache_bytes, 4096)
                candidate.load_state_dict(source.state_dict(), strict=True)
                x = torch.randn(2, 7, 16, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                cotangent = torch.randn_like(x)
                _, scores, ids = source.gate(x)
                _, actual_scores, actual_ids = candidate.gate(other)
                torch.testing.assert_close(actual_ids, ids)
                torch.testing.assert_close(actual_scores, scores)
                expected = source(x)
                actual = candidate(other)
                expected.backward(cotangent)
                actual.backward(cotangent)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(other.grad, x.grad, rtol=2e-5, atol=2e-6)
                for name, parameter in source.named_parameters():
                    torch.testing.assert_close(candidate.get_parameter(name).grad, parameter.grad,
                                               rtol=2e-5, atol=2e-6, msg=name)
