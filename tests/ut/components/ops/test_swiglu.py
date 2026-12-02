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

"""Native swiglu forward and gradient precision contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops.impl.clipped_swiglu import _load_npu
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestSwigluPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("swiglu", dtype) + precision_cases("clipped_swiglu", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)

    def test_clipped_npu_adapter_supplies_gradient_for_forward_only_kernel(self) -> None:
        """Check the ABI and gradients on either side of, and exactly at, the clamp limits."""
        case = precision_cases("clipped_swiglu", torch.bfloat16)[0]
        x, limit = case.args
        reference = case.reference(x, limit)
        upstream = torch.ones_like(reference)
        reference_grad = torch.autograd.grad(reference, x, upstream)[0]

        with patch("hyper_parallel.components.ops.impl.clipped_swiglu.require_package") as package:
            kernel = package.return_value.npu_clipped_swiglu
            kernel.side_effect = lambda packed, **kwargs: case.reference(packed, kwargs["limit"]).detach()
            actual = _load_npu()(x, limit)
            actual_grad = torch.autograd.grad(actual, x, upstream)[0]

        self.assertIs(kernel.call_args.args[0], x)
        self.assertEqual(kernel.call_args.kwargs, {"alpha": 1.0, "limit": limit, "bias": 0.0, "interleaved": False})
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, reference_grad, rtol=0, atol=0)
