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
"""Precision and shape checks for depth attention."""

import unittest

import torch

from hyper_parallel.components.ops import block_attention_residuals, ops
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestBlockAttentionResiduals(unittest.TestCase):
    """Exercise projection layouts and empty token or history dimensions."""

    def test_native_precision(self) -> None:
        """Verify the complete forward and all four gradients."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("block_attention_residuals", dtype):
                with self.subTest(dtype=dtype, case=case.name):
                    check_case(case)

    def test_empty_and_invalid_inputs(self) -> None:
        """Empty tensors preserve all gradient edges. Misaligned blocks are rejected."""
        self.addCleanup(ops.set_backends, ops.get_backends())
        ops.set_backends({})
        for tokens, blocks in ((0, 3), (2, 0)):
            prefix = torch.ones(tokens, 8, dtype=torch.bfloat16, requires_grad=True)
            history = torch.empty(tokens, blocks, 8, requires_grad=True)
            query, weight = (torch.ones(8, requires_grad=True) for _ in range(2))
            y = block_attention_residuals(prefix, history, query, weight, norm_eps=1e-6)
            torch.testing.assert_close(y, prefix.float())
            y.sum().backward()
            torch.testing.assert_close(prefix.grad, torch.ones_like(prefix))
            for value in (history, query, weight):
                torch.testing.assert_close(value.grad, torch.zeros_like(value))
        with self.assertRaisesRegex(ValueError, "history"):
            block_attention_residuals(prefix, torch.ones(1, 3, 8), query, weight, norm_eps=1e-6)
