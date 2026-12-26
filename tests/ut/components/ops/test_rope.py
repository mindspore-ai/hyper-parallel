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

from hyper_parallel.components.ops.impl.rope import (
    _load_cann_trailing_interleaved,
    _load_npu_trailing_interleaved,
)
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

    def test_cann_partial_forward_uses_private_storage_and_fp32_input_gradient(self) -> None:
        """Check the fused ABI and reject branch-wise BF16 rounding in backward."""
        generator = torch.Generator().manual_seed(42)

        def inplace_stub(states, cosine, sine, *, rotary_mode, partial_slice):
            self.assertTrue(states.is_contiguous())
            self.assertEqual(rotary_mode, "interleave")
            self.assertEqual(partial_slice, [64, 128])
            start, stop = partial_slice
            even = states[..., start:stop:2].float()
            odd = states[..., start + 1:stop:2].float()
            rotated = torch.stack((
                even * cosine[..., ::2] - odd * sine[..., ::2],
                odd * cosine[..., 1::2] + even * sine[..., 1::2],
            ), dim=-1)
            states[..., start:stop].copy_(rotated.flatten(-2))

        with patch("hyper_parallel.components.ops.impl.rope.require_package") as package:
            kernel = package.return_value.inplace_partial_rotary_mul
            kernel.side_effect = inplace_stub
            fused = _load_cann_trailing_interleaved()
        package.assert_called_once_with("cann_ops_transformer")

        for dtype in (torch.bfloat16, torch.float32):
            for case in precision_cases("rope", dtype):
                if case.variant != "trailing_interleaved":
                    continue
                with self.subTest(dtype=dtype, case=case.name):
                    x, cos, sin = case.args
                    snapshot = x.detach().clone()
                    reference_input = snapshot.clone().requires_grad_(True)
                    actual = fused(x, cos, sin, **case.kwargs)
                    expected = case.reference(reference_input, cos, sin, **case.kwargs)
                    grad = torch.randn(x.shape, generator=generator).to(dtype)
                    actual_grad, = torch.autograd.grad(actual, x, grad)
                    expected_grad, = torch.autograd.grad(expected, reference_input, grad)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
                    torch.testing.assert_close(x, snapshot, rtol=0, atol=0)

    def test_cann_partial_rejects_trainable_position_tables(self) -> None:
        """The fused adapter must preserve its input-only gradient contract."""
        x = torch.zeros(1, 2, 3, 128)
        cosine = torch.ones(1, 3, 32, requires_grad=True)
        sine = torch.zeros_like(cosine)
        with patch("hyper_parallel.components.ops.impl.rope.require_package") as package:
            fused = _load_cann_trailing_interleaved()
            with self.assertRaisesRegex(ValueError, "fixed FP32"):
                fused(x, cosine, sine)
        package.return_value.inplace_partial_rotary_mul.assert_not_called()
