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
"""CPU checks for the Gated Residual operator."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import gated_residual, ops
from hyper_parallel.components.ops.impl.gated_residual import GATED_RESIDUAL
from hyper_parallel.components.ops.registry import ImplementationUnavailable, builtin_registry
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestGatedResidual(unittest.TestCase):
    """Validate the eager formula and backend selection without an NPU."""

    def setUp(self) -> None:
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({})
        case = next(c for c in precision_cases("gated_residual", torch.float32) if c.name == "inject_True")
        self.x, self.w_down, self.w_up, self.w_gate = case.args
        self.gamma = case.kwargs["gamma"]

    def test_empty_tokens_keep_shapes(self) -> None:
        """Feature: empty token handling without launching a native kernel."""
        x = self.x[:, :0].detach().requires_grad_()
        mixed, injection = gated_residual(
            x, self.w_down, self.w_up, self.w_gate, channels=4, gamma=self.gamma
        )
        self.assertEqual(mixed.shape, (2, 0, 16))
        self.assertEqual(injection.shape, (2, 0, 4))
        (mixed.sum() + injection.sum()).backward()
        self.assertIsNotNone(x.grad)
        for tensor in (self.w_down, self.w_up, self.w_gate, self.gamma):
            torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor))

    def test_fp32_residual_with_bf16_mixer(self) -> None:
        """Cast only mixer inputs and preserve FP32 output and gradient edges."""
        def kernel(x, down, up, *, w_gate, channels, gamma, eps):
            self.assertEqual(x.shape, (1, 8, 64))
            for tensor in (x, down, up, w_gate):
                self.assertEqual(tensor.dtype, torch.bfloat16)
            self.assertEqual(gamma.dtype, torch.float32)
            return gated_residual(x, down, up, w_gate, channels=channels, gamma=gamma, eps=eps)

        packages = [ImplementationUnavailable("missing standalone"), SimpleNamespace(text_gated_residual=kernel)]
        with patch("hyper_parallel.components.ops.impl.gated_residual.require_package", side_effect=packages):
            backend, operation = builtin_registry.resolve(GATED_RESIDUAL, "auto", SimpleNamespace(type="npu"))
        self.assertEqual(backend, "ascendc")
        saved = self.x.detach().clone()
        mixed, gate = operation(self.x, self.w_down.bfloat16(), self.w_up, self.w_gate, self.gamma, 4, 1e-6)
        self.assertEqual(mixed.shape, (2, 4, 16))
        self.assertEqual(gate.shape, (2, 4, 4))
        self.assertEqual(mixed.dtype, torch.float32)
        self.assertEqual(gate.dtype, torch.float32)
        (mixed.sum() + gate.sum()).backward()
        torch.testing.assert_close(self.x, saved, atol=0, rtol=0)
        for tensor in (self.x, self.w_down, self.w_up, self.w_gate, self.gamma):
            self.assertEqual(tensor.grad.dtype, tensor.dtype)
        with self.assertRaisesRegex(ValueError, "mixer dtype"):
            operation(self.x, self.w_down, self.w_up, None, None, 4, 1e-6)

    def test_invalid_backend(self) -> None:
        """Reject unknown selections and unsupported CPU kernels."""
        with self.assertRaises(ValueError):
            ops.set_backends({"gated_residual": "unknown"})
        ops.set_backends({"gated_residual": "ascendc"})
        with self.assertRaisesRegex(RuntimeError, "ascendc"):
            gated_residual(self.x, self.w_down, self.w_up)

    def test_native_precision(self) -> None:
        """Verify optional injection and all input and projection gradients."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("gated_residual", dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_case(case)
