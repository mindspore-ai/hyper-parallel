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
"""CPU checks for the Gated Residual functional dispatcher."""

import unittest

import torch

from hyper_parallel.components.functional import gated_residual


class TestGatedResidualFunctional(unittest.TestCase):
    """Validate the eager formula and backend selection without an NPU."""

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.x = torch.randn(2, 3, 64, requires_grad=True)
        self.w_down = (torch.randn(8, 64) * 0.1).requires_grad_()
        self.w_up = (torch.randn(64, 8) * 0.1).requires_grad_()
        self.w_gate = (torch.randn(4, 64) * 0.1).requires_grad_()
        self.gamma = (torch.randn(64) * 0.01).requires_grad_()

    def test_eager_forward_and_gradients(self) -> None:
        """Feature: eager Gated Residual functional API.
        Description: Evaluate both mixer and injection outputs and backpropagate.
        Expectation: Shapes are correct and every input edge receives a gradient.
        """
        mixed, injection = gated_residual(
            self.x,
            self.w_down,
            self.w_up,
            self.w_gate,
            channels=4,
            gamma=self.gamma,
            backend="eager",
        )
        self.assertEqual(mixed.shape, (2, 3, 16))
        self.assertEqual(injection.shape, (2, 3, 4))
        values = self.x.detach().float().unflatten(-1, (4, 16))
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        normalized = normalized.flatten(-2) * (1.0 + self.gamma.detach().float())
        down = torch.nn.functional.linear(normalized, self.w_down.detach().float())
        lowrank = torch.nn.functional.silu(down / 4)
        gate = torch.sigmoid(torch.nn.functional.linear(lowrank, self.w_up.detach().float()))
        expected_mixed = (gate.unflatten(-1, (4, 16)) * normalized.unflatten(-1, (4, 16))).mean(-2)
        expected_injection = 2.0 * torch.sigmoid(
            torch.nn.functional.linear(normalized, self.w_gate.detach().float()) / 4
        )
        torch.testing.assert_close(mixed.detach(), expected_mixed)
        torch.testing.assert_close(injection.detach(), expected_injection)
        (mixed.square().mean() + injection.square().mean()).backward()
        for tensor in (self.x, self.w_down, self.w_up, self.w_gate, self.gamma):
            self.assertIsNotNone(tensor.grad)

    def test_alias_and_mixer_only(self) -> None:
        """Feature: backend aliases and a mixer without write injection."""
        mixed, injection = gated_residual(
            self.x,
            self.w_down,
            self.w_up,
            channels=4,
            gamma=self.gamma,
            backend="torch",
        )
        self.assertEqual(mixed.shape, (2, 3, 16))
        self.assertIsNone(injection)

    def test_empty_tokens_keep_shapes(self) -> None:
        """Feature: empty token handling without launching a native kernel."""
        x = torch.empty(2, 0, 64, requires_grad=True)
        mixed, injection = gated_residual(
            x, self.w_down, self.w_up, self.w_gate, channels=4, gamma=self.gamma
        )
        self.assertEqual(mixed.shape, (2, 0, 16))
        self.assertEqual(injection.shape, (2, 0, 4))
        (mixed.sum() + injection.sum()).backward()
        self.assertIsNotNone(x.grad)

    def test_invalid_backend(self) -> None:
        """Feature: explicit backend dispatch."""
        with self.assertRaises(ValueError):
            gated_residual(self.x, self.w_down, self.w_up, backend="unknown")


if __name__ == "__main__":
    unittest.main()
