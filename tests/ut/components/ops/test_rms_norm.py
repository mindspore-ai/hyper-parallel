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

"""Native rms_norm forward and gradient precision contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import factory, ops, reciprocal_rms
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestRmsNormPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("rms_norm", dtype) + precision_cases("reciprocal_rms", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)

    def test_reciprocal_uses_reference_independently_of_rms_norm(self) -> None:
        """Existing RMSNorm overrides must not opt in to a new reduction order."""
        x = torch.linspace(-0.3, 0.7, 35).view(5, 7).t().requires_grad_()
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({"rms_norm": "torch_npu"})
        actual = reciprocal_rms(x, 1e-6)
        self.assertIn(("reciprocal_rms", "standard", "native"), ops.used_backends())
        expected = torch.rsqrt(x.square().mean(-1) + 1e-6)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        upstream = torch.linspace(-1, 1, 7)
        grad = torch.autograd.grad(actual, x, upstream)[0]
        reference = torch.autograd.grad(expected, x, upstream)[0]
        torch.testing.assert_close(grad, reference, rtol=0, atol=0)

    def test_reciprocal_backend_is_explicit(self) -> None:
        """A backend requested by the caller remains subject to normal device checks."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({"reciprocal_rms": "torch_npu"})
        with patch.object(factory.builtin_registry, "resolve", side_effect=RuntimeError("unavailable")) as resolve, \
                self.assertRaisesRegex(RuntimeError, "unavailable"):
            reciprocal_rms(torch.ones(2, 3))
        self.assertEqual(resolve.call_args.args[1], "torch_npu")
