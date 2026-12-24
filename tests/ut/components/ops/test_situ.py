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
"""SiTU variants and device-specific backend selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.ops import ops, situ, situ_packed
from hyper_parallel.components.ops.impl.situ import SITU_PACKED
from hyper_parallel.components.ops.registry import builtin_registry
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestSiTU(unittest.TestCase):
    """Exercise split and packed projections under one process setting."""

    def setUp(self) -> None:
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({})

    def test_native_precision(self) -> None:
        """Verify all gate and up gradients against the FP32 formula."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("situ", dtype):
                with self.subTest(dtype=dtype, case=case.name, variant=case.variant):
                    check_case(case)

    def test_shared_setting_and_empty_gradients(self) -> None:
        """Omitted settings resolve both contracts independently on CPU."""
        for shape in ((0, 8), (3, 0)):
            x = torch.empty(shape, requires_grad=True)
            left, right = x.chunk(2, -1)
            y = situ(left, right, linear_beta=-1)
            packed = situ_packed(x)
            torch.testing.assert_close(y, packed)
            (y.sum() + packed.sum()).backward()
            self.assertEqual(x.grad.shape, x.shape)
        self.assertEqual(set(ops.used_backends()), {("situ", "standard", "native"), ("situ", "packed", "native")})
        ops.set_backends({"situ": "ascendc"})
        for op, args in ((situ, (left, right)), (situ_packed, (x,))):
            with self.assertRaisesRegex(RuntimeError, "ascendc"):
                op(*args)

    def test_training_api_must_include_backward(self) -> None:
        """A missing gradient symbol rejects AscendC before any kernel runs."""
        with patch("hyper_parallel.components.ops.impl.situ.require_package",
                   return_value=SimpleNamespace(situ_glu=situ_packed)):
            device = SimpleNamespace(type="npu")
            self.assertEqual(builtin_registry.resolve(SITU_PACKED, "auto", device)[0], "native")
            with self.assertRaisesRegex(RuntimeError, "situ_glu_grad"):
                builtin_registry.resolve(SITU_PACKED, "ascendc", device)

    def test_invalid_projections(self) -> None:
        """Packing cannot mask inconsistent halves or a nonpositive saturation scale."""
        with self.assertRaisesRegex(ValueError, "identical"):
            situ(torch.ones(2, 4), torch.ones(2, 2))
        with self.assertRaisesRegex(ValueError, "even"):
            situ_packed(torch.ones(2, 3))
        with self.assertRaisesRegex(ValueError, "beta"):
            situ_packed(torch.ones(2, 4), beta=0)
