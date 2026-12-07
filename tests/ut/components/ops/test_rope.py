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

"""Native rope forward and gradient precision contracts."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.ops.impl.rope import _load_npu_trailing_interleaved
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestRopePrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("rope", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)

    def test_trailing_npu_adapter_passes_contiguous_fp32_interleaved_suffix(self) -> None:
        """Check the NPU ABI without importing the optional extension."""
        x = torch.arange(4 * 96, dtype=torch.bfloat16).reshape(1, 2, 2, 96)
        cos = torch.ones(1, 2, 32, dtype=torch.float32)
        sin = torch.zeros_like(cos)
        with patch("hyper_parallel.components.ops.impl.rope.require_package") as package:
            kernel = package.return_value.npu_rotary_mul
            kernel.side_effect = lambda suffix, *_args, **_kwargs: suffix
            rotated = _load_npu_trailing_interleaved()(x, cos, sin, unsqueeze_dim=2)

        suffix, cosine, sine = kernel.call_args.args
        self.assertEqual(kernel.call_args.kwargs, {"rotary_mode": "interleave"})
        self.assertTrue(suffix.is_contiguous())
        torch.testing.assert_close(suffix, x[..., -64:].float())
        torch.testing.assert_close(cosine, cos.repeat_interleave(2, dim=-1).unsqueeze(2))
        torch.testing.assert_close(sine, sin.repeat_interleave(2, dim=-1).unsqueeze(2))
        torch.testing.assert_close(rotated, x)
