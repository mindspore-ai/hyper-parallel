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
"""Ordinary LoRA matches an independently evaluated low-rank formula."""

import copy
import unittest
from unittest.mock import patch

import torch
import torch.optim.optimizer as torch_optimizer
from torch import nn

from hyper_parallel.components.peft.config import normalize_lora_config
from hyper_parallel.components.peft.injection import prepare_lora


class TestLoraInjection(unittest.TestCase):
    """CPU semantics, freezing and unsupported configurations."""

    def setUp(self) -> None:
        """Require CPU optimizer updates to avoid accelerator device probes."""
        hardware_probe = patch.object(
            torch_optimizer, "_get_foreach_kernels_supported_devices",
            side_effect=AssertionError("CPU optimizer tests must not probe accelerator devices"),
        )
        hardware_probe.start()
        self.addCleanup(hardware_probe.stop)

    def test_disabled_does_not_change_parameters(self):
        """An unselected feature preserves parameter identities and trainability."""
        model = nn.Sequential(nn.Linear(4, 3))
        before = tuple(model.parameters())
        self.assertIsNone(prepare_lora(model, None))
        self.assertTrue(all(a is b for a, b in zip(before, model.parameters())))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_formula_gradients_and_frozen_base(self):
        """Real adapter gradients and updates agree with explicit matrix operations."""
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(4, 3, bias=True))
        original = copy.deepcopy(model)
        base = model[0].weight
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2, "lora_alpha": 6})
        x = torch.randn(5, 4)
        torch.testing.assert_close(model(x), original(x), rtol=0, atol=0)
        self.assertIs(base, model[0].base_layer.weight)
        self.assertFalse(base.requires_grad)
        layer = model[0]
        with torch.no_grad():
            layer.lora_B.default.weight.fill_(0.1)
        a = layer.lora_A.default.weight
        b = layer.lora_B.default.weight
        reference = original(x) + 3 * (x @ a.T @ b.T)
        actual = model(x)
        torch.testing.assert_close(actual, reference)
        grad_a, grad_b = torch.autograd.grad(reference.sum(), (a, b))
        actual.sum().backward()
        torch.testing.assert_close(a.grad, grad_a)
        torch.testing.assert_close(b.grad, grad_b)
        self.assertIsNone(base.grad)
        saved_a, saved_b = a.detach().clone(), b.detach().clone()
        torch.optim.SGD([a, b], lr=0.01, foreach=False).step()
        torch.testing.assert_close(a, saved_a - 0.01 * grad_a)
        torch.testing.assert_close(b, saved_b - 0.01 * grad_b)
        torch.testing.assert_close(base, original[0].weight, rtol=0, atol=0)
        self.assertEqual(len(state.adapter_parameter_fqns), 2)
        self.assertEqual(state.base_key_mapping["0.weight"], "0.base_layer.weight")

    def test_invalid_targets_fail_before_freezing(self):
        """A typo must fail without silently freezing a full model."""
        model = nn.Sequential(nn.Linear(4, 3))
        with self.assertRaisesRegex(ValueError, "No Linear"):
            prepare_lora(model, {"target_modules": ["absent"]})
        self.assertTrue(model[0].weight.requires_grad)

    def test_root_projection_cannot_create_a_recursive_wrapper(self):
        """In-place injection requires a named child and preserves rejected roots."""
        model = nn.Linear(4, 3)
        weight = model.weight
        with self.assertRaisesRegex(ValueError, "model root"):
            prepare_lora(model, {"target_modules": "^$"})
        self.assertIs(model.weight, weight)
        self.assertTrue(weight.requires_grad)
        self.assertEqual(tuple(model.children()), ())

    def test_duplicate_adapter_rejected(self):
        """Repeated construction must not add a second adapter implicitly."""
        model = nn.Sequential(nn.Linear(4, 3))
        prepare_lora(model, {"target_modules": ["0"]})
        with self.assertRaisesRegex(ValueError, "already"):
            prepare_lora(model, {"target_modules": ["0"]})

    def test_invalid_and_unsupported_options(self):
        """Unsupported variants and malformed scalar values fail explicitly."""
        for value in ({"r": 0}, {"r": True}, {"lora_alpha": float("nan")},
                      {"lora_dropout": 1.0}, {"use_dora": True}, {"bias": "all"},
                      {"adapter_name": "bad.name"}, {"seed": -1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_lora_config({"target_modules": ["0"], **value})

    def test_dropout_and_scaling_follow_the_explicit_formula(self):
        """A frozen input still gives A/B gradients with training-mode dropout."""
        model = nn.Sequential(nn.Linear(4, 3))
        prepare_lora(model, {"target_modules": ["0"], "r": 2, "lora_alpha": 6, "lora_dropout": 0.4})
        layer = model[0]
        with torch.no_grad():
            layer.lora_B.default.weight.fill_(0.2)
        inputs = torch.randn(2, 5, 4)
        torch.manual_seed(41)
        actual = model(inputs)
        torch.manual_seed(41)
        dropped = torch.nn.functional.dropout(inputs, p=0.4, training=True)
        expected = layer.base_layer(inputs) + 3 * (dropped @ layer.lora_A.default.weight.T
                                                   @ layer.lora_B.default.weight.T)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertIsNotNone(layer.lora_A.default.weight.grad)
        self.assertIsNotNone(layer.lora_B.default.weight.grad)
        self.assertIsNone(layer.base_layer.weight.grad)
        model.eval()
        expected = layer.base_layer(inputs) + 3 * (inputs @ layer.lora_A.default.weight.T
                                                   @ layer.lora_B.default.weight.T)
        torch.testing.assert_close(model(inputs), expected)

    def test_linear_attributes_preserve_base_parameter_identity(self):
        """Projection introspection retains the native weight, bias and dimensions."""
        model = nn.Sequential(nn.Linear(4, 3))
        weight, bias = model[0].weight, model[0].bias
        prepare_lora(model, {"target_modules": ["0"], "r": 2})
        self.assertIs(model[0].weight, weight)
        self.assertIs(model[0].bias, bias)
        self.assertEqual((model[0].in_features, model[0].out_features), (4, 3))
        self.assertEqual(len(tuple(model.parameters())), 4)
