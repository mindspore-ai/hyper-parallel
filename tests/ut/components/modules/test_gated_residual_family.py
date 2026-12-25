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
"""Tests for the common Gated Residual family."""

from types import SimpleNamespace
import unittest

import torch

from hyper_parallel.components.modules import GatedResidual, GatedResidualModule
from hyper_parallel.components.ops import ops


class TestGatedResidualFamily(unittest.TestCase):
    """Check the config/source construction and the eager operator composition."""

    def setUp(self) -> None:
        self.config = SimpleNamespace(hidden_size=16, hc_count=4, hc_lowrank=8, rms_norm_eps=1e-6)

    def test_forward_contract_and_gradients(self) -> None:
        """Feature: config-built Gated Residual family.
        Description: Run the source-compatible mixer output contract.
        Expectation: Shapes and input/parameter gradients are connected.
        """
        module = GatedResidual(config=self.config)
        self.assertIsInstance(module, GatedResidualModule)
        hyper_input = torch.randn(2, 3, 64, requires_grad=True)
        mixed, returned_input, injection = module(hyper_input)
        self.assertEqual(mixed.shape, (2, 3, 16))
        self.assertIs(returned_input, hyper_input)
        self.assertEqual(injection.shape, (2, 3, 4))
        block_output = torch.randn(2, 3, 16, requires_grad=True)
        combined = module.combine(block_output, returned_input, injection)
        self.assertEqual(combined.shape, (2, 3, 64))
        expected = (
            returned_input.unflatten(-1, (4, 16))
            + block_output.unsqueeze(-2) * injection.unsqueeze(-1)
        ).flatten(-2)
        torch.testing.assert_close(combined, expected)
        (
            mixed.square().mean()
            + returned_input.square().mean()
            + injection.square().mean()
            + combined.square().mean()
        ).backward()
        self.assertIsNotNone(hyper_input.grad)
        self.assertIsNotNone(block_output.grad)
        for parameter in module.parameters():
            self.assertIsNotNone(parameter.grad)

    def test_mixer_only_and_source_adoption(self) -> None:
        """Feature: final mixer and source replacement forms.
        Description: Disable injection for the final mixer and adopt a matching source.
        Expectation: The output contract and source parameter identities are preserved.
        """
        source = GatedResidual(config=self.config, use_combine=False)
        replacement = GatedResidual(module=source)
        self.assertIs(replacement.input_mix_weight_down, source.input_mix_weight_down)
        self.assertFalse(replacement.use_combine)
        output = replacement(torch.randn(2, 3, 64))
        self.assertEqual(output.shape, (2, 3, 16))

    def test_process_selection_survives_replacement(self) -> None:
        """Both the original member and its replacement honor subsequent configuration changes."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        module = GatedResidual(config=self.config)
        replacement = GatedResidual(module=module)
        self.assertIs(replacement.input_mix_weight_down, module.input_mix_weight_down)
        x = torch.ones(2, 3, 64)
        for member in (module, replacement):
            ops.set_backends({"gated_residual": "ascendc"})
            with self.assertRaisesRegex(RuntimeError, "ascendc"):
                member(x)
            ops.set_backends({})
            member(x)
            self.assertEqual(ops.used_backends(), (("gated_residual", "standard", "native"),))
