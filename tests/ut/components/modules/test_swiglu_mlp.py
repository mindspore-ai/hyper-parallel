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
"""Separate SwiGLU source ownership and Muon update parity."""

import copy
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components import functional
from hyper_parallel.components.modules.mlp import MLP
from hyper_parallel.components.modules.mlp.swiglu_mlp import local_swiglu
from hyper_parallel.components.ops import ops
from hyper_parallel.core.optimizer.muon import Muon


class SourceMLP(nn.Module):
    """Independent source math with three optimizer matrices."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.gate_proj = nn.Linear(8, 12, bias=False)
        self.up_proj = nn.Linear(8, 12, bias=False)
        self.down_proj = nn.Linear(12, 8, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the source expression."""
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(value)) * self.up_proj(value))


class TestSeparateSwiGLU(unittest.TestCase):
    """Test optimizer semantics and source ownership of the public member."""

    def test_local_swiglu_resolves_function_after_submodule_import(self) -> None:
        """Feature: SwiGLU imports remain callable after sibling module discovery.

        Description: Reproduce parent attribute shadowing while executing the public operator.
        Expectation: Values and gradients match SiLU multiplication and selection records native.
        """
        submodule = import_module("hyper_parallel.components.functional.swiglu")
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({"swiglu": "native"})
        value = torch.linspace(-2.0, 2.0, 24).reshape(3, 8).requires_grad_()
        gate, up = value.chunk(2, dim=-1)
        expected = torch.nn.functional.silu(gate) * up
        with patch.object(functional, "swiglu", submodule):
            actual = local_swiglu(value, limit=0.0, activation_dtype="input")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), value)[0],
            torch.autograd.grad(expected.sum(), value)[0],
        )
        self.assertEqual(ops.used_backends(), (("swiglu", "standard", "native"),))

    def test_muon_updates_match_source(self) -> None:
        """Feature: Separate SwiGLU Muon parity.
        Description: Train independent source and adopted family matrices for ten CPU steps.
        Expectation: Every gradient, parameter and momentum buffer matches exactly.
        """
        torch.manual_seed(42)
        source = SourceMLP()
        adopted = copy.deepcopy(source)
        target = MLP(module=adopted)
        self.assertIs(target.gate_proj.weight, adopted.gate_proj.weight)
        self.assertEqual(target.make_transforms(), [])
        optimizers = [Muon(model.parameters()) for model in (source, target)]
        generator = torch.Generator().manual_seed(43)
        for _ in range(10):
            value = torch.randn(2, 3, 8, generator=generator)
            expected = torch.randn(2, 3, 8, generator=generator)
            for model, optimizer in zip((source, target), optimizers):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(value) - expected).square().mean()
                loss.backward()
            for left, right in zip(source.parameters(), target.parameters()):
                torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0)
            for optimizer in optimizers:
                optimizer.step()
            for left, right in zip(source.parameters(), target.parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
                torch.testing.assert_close(
                    optimizers[0].state[left]["momentum_buffer"],
                    optimizers[1].state[right]["momentum_buffer"],
                    rtol=0,
                    atol=0,
                )
