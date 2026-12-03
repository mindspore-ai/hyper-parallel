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

"""CPU contracts for optional native-boundary primitives."""
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional
from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb
from hyper_parallel.components.functional import native_rounding
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestNativeRounding(unittest.TestCase):
    """Exercise authoritative Torch behavior without optional accelerator imports."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_rms_output_and_gradients_without_backend(self) -> None:
        """Feature: native rounding.
        Description: Rms output and gradients without backend.
        Expectation: CPU validation preserves the HF forward and both input/scale gradients."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(42)
                reference = LlamaRMSNorm(64, eps=1e-5).to(dtype=dtype)
                value = torch.randn(2, 7, 64, dtype=dtype, requires_grad=True)
                candidate_value = value.detach().clone().requires_grad_(True)
                candidate_weight = reference.state_dict()["weight"].clone().requires_grad_(True)
                upstream = torch.randn_like(value)
                expected = reference(value)
                with patch.object(native_rounding, "_backend", side_effect=AssertionError("CPU loaded NPU backend")):
                    actual = native_rounding.rms_norm(candidate_value, candidate_weight, 1e-5)
                    (actual.float() * upstream.float()).sum().backward()
                (expected.float() * upstream.float()).sum().backward()
                for name, left, right in [
                    ("output", actual, expected),
                    ("input gradient", candidate_value.grad, value.grad),
                    ("weight gradient", candidate_weight.grad, reference.weight.grad),
                ]:
                    torch.testing.assert_close(
                        left, right, rtol=0, atol=0, msg=f"{name}: actual={left}, expected={right}"
                    )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_mixed_device_is_rejected_before_optional_backend(self) -> None:
        """Feature: native rounding.
        Description: Mixed device is rejected before optional backend.
        Expectation: A mismatched scale cannot be interpreted as an accelerator pointer."""
        with self.assertRaisesRegex(ValueError, "share a device"):
            native_rounding.rms_norm(torch.randn(2, 7, 64), torch.empty(64, device="meta"), 1e-5)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_rope_output_and_gradients(self) -> None:
        """Feature: native rounding.
        Description: Rope output and gradients.
        Expectation: Paired coefficients preserve HF rotary outputs and Q/K gradients."""
        torch.manual_seed(42)
        query = torch.randn(2, 3, 7, 64, requires_grad=True)
        key = torch.randn(2, 1, 7, 64, requires_grad=True)
        query_copy = query.detach().clone().requires_grad_(True)
        key_copy = key.detach().clone().requires_grad_(True)
        frequencies = torch.randn(1, 7, 32)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        expected = apply_rotary_pos_emb(query, key, cos, sin)
        with patch.object(native_rounding, "_backend", side_effect=AssertionError("CPU loaded NPU backend")):
            actual = native_rounding.paired_rotary(query_copy, key_copy, cos, sin)
        sum(value.square().sum() for value in expected).backward()
        sum(value.square().sum() for value in actual).backward()
        for name, left, right in [
            ("query", actual[0], expected[0]),
            ("key", actual[1], expected[1]),
            ("query gradient", query_copy.grad, query.grad),
            ("key gradient", key_copy.grad, key.grad),
        ]:
            torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"{name}: actual={left}, expected={right}")
        invalid_cos = cos.clone()
        invalid_cos[..., 32:] += 1
        with self.assertRaisesRegex(ValueError, "duplicated"):
            native_rounding.paired_rotary(query_copy, key_copy, invalid_cos, sin)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_swiglu_cpu_gradients_and_contract(self) -> None:
        """Feature: native rounding.
        Description: Swiglu cpu gradients and contract.
        Expectation: CPU SwiGLU remains ordinary Torch even when optional kernels are unavailable."""
        torch.manual_seed(42)
        gate = torch.randn(2, 7, 16, requires_grad=True)
        up = torch.randn_like(gate, requires_grad=True)
        gate_copy = gate.detach().clone().requires_grad_(True)
        up_copy = up.detach().clone().requires_grad_(True)
        expected = functional.silu(gate) * up
        with patch.object(native_rounding, "_backend", side_effect=AssertionError("CPU loaded NPU backend")):
            actual = native_rounding.swiglu(gate_copy, up_copy)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for name, left, right in [
            ("output", actual, expected),
            ("gate", gate_copy.grad, gate.grad),
            ("up", up_copy.grad, up.grad),
        ]:
            torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"{name}: actual={left}, expected={right}")
        with self.assertRaisesRegex(ValueError, "identical"):
            native_rounding.swiglu(gate, up[..., :8])
