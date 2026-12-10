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
"""Real-token compaction at the public MoE composition boundary."""

import copy
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch

from examples.torch.module_family.config import GateConfig
from hyper_parallel.components.modules.moe.moe import MoE
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from tests.common.grouped_experts_family import (
    cpu_grouped_matmul, cpu_swiglu, cpu_token_permute, cpu_token_unpermute,
)


class TestMoEPadding(unittest.TestCase):
    """Compare sparse execution with dense execution masked at the output."""

    def test_valid_rows_match_dense_output_and_all_gradients(self) -> None:
        """Feature: Skip real padding before expert dispatch and shared MLP.

        Description: Exercise mixed and empty batches with actual gate/expert modules.
        Expectation: Valid outputs/gradients match; expert inputs contain only real tokens.
        """
        torch.manual_seed(9)
        for valid in (torch.tensor([[1, 0, 1, 0]], dtype=torch.bool), torch.zeros(1, 4, dtype=torch.bool)):
            with self.subTest(valid=valid.tolist()), ExitStack() as stack:
                module = MoE(router_config=GateConfig(4, 4, 2, scoring_func="softmax", normalize_topk=False),
                             experts_config=GroupedExpertsConfig(4, 4, 8, num_layers=1))
                module.shared_experts = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.SiLU(),
                                                           torch.nn.Linear(8, 4))
                reference = copy.deepcopy(module)
                states = torch.randn(1, 4, 4, requires_grad=True)
                reference_states = states.detach().clone().requires_grad_()
                for name, implementation in (("moe_token_permute", cpu_token_permute),
                                             ("moe_token_unpermute", cpu_token_unpermute),
                                             ("grouped_matmul", cpu_grouped_matmul), ("npu_swiglu", cpu_swiglu)):
                    stack.enter_context(patch("hyper_parallel.components.modules.moe.grouped_experts."
                                              "grouped_experts." + name, side_effect=implementation))
                rows = []
                handle = module.experts.register_forward_pre_hook(
                    lambda owner, args: rows.append(args[0].reshape(-1, 4).shape[0]))
                stack.callback(handle.remove)
                actual = module(states, valid_token_mask=valid)
                expected = reference(reference_states, token_mask=valid).masked_fill(~valid[..., None], 0)
                torch.testing.assert_close(actual, expected)
                self.assertEqual(rows, [int(valid.sum())], f"padded rows reached experts: {rows}")
                actual.square().sum().backward()
                expected.square().sum().backward()
                torch.testing.assert_close(states.grad, reference_states.grad)
                for (name, parameter), (_, reference_parameter) in zip(module.named_parameters(),
                                                                       reference.named_parameters()):
                    self.assertIsNotNone(parameter.grad, f"missing gradient for {name} on empty input")
                    torch.testing.assert_close(parameter.grad, reference_parameter.grad)
