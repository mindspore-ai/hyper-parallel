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

"""Backend selection and ignored-target contracts for native projection loss."""
import unittest
from unittest.mock import patch
import torch
from hyper_parallel.components.functional import native_rounding
from hyper_parallel.components.losses.native_projection_cross_entropy import (
    NativeProjectionCausalLMLoss,
    native_projection_cross_entropy,
)
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestNativeProjectionBackends(unittest.TestCase):
    """Keep CPU/FP32 reference behavior independent of optional NPU packages."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_cpu_backend_selection_preserves_loss_and_gradients(self) -> None:
        """Feature: native projection backends.
        Description: Cpu backend selection preserves loss and gradients.
        Expectation: Opting into NPU BF16 writeback never loads that backend for CPU validation."""
        torch.manual_seed(42)
        hidden = torch.randn(2, 7, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        candidate_hidden = hidden.detach().clone().requires_grad_(True)
        candidate_weight = weight.detach().clone().requires_grad_(True)
        labels = torch.randint(0, 17, (2, 7))
        labels[0, 3] = -100
        expected = native_projection_cross_entropy(hidden, weight, labels, 3)
        with patch.object(native_rounding, "_backend", side_effect=AssertionError("CPU loaded NPU backend")):
            actual = native_projection_cross_entropy(
                candidate_hidden, candidate_weight, labels, 3, ce_backward="npu_triton"
            )
            actual.backward()
        expected.backward()
        for name, left, right in [
            ("loss", actual, expected),
            ("hidden", candidate_hidden.grad, hidden.grad),
            ("weight", candidate_weight.grad, weight.grad),
        ]:
            torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"{name}: actual={left}, expected={right}")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_ignored_only_targets_preserve_nan_loss_zero_gradients(self) -> None:
        """Feature: native projection backends.
        Description: Ignored only targets preserve nan loss zero gradients.
        Expectation: Ignored-only inputs keep native mean-loss semantics for both backend choices."""
        for backend in ("native", "npu_triton"):
            with self.subTest(backend=backend):
                hidden = torch.randn(2, 3, 8, requires_grad=True)
                weight = torch.randn(17, 8, requires_grad=True)
                targets = torch.full((2, 3), -100)
                loss = native_projection_cross_entropy(hidden, weight, targets, 2, ce_backward=backend)
                loss.backward()
                self.assertTrue(torch.isnan(loss), msg=f"actual={loss}, expected=NaN")
                for gradient in (hidden.grad, weight.grad):
                    zeros = torch.zeros_like(gradient)
                    torch.testing.assert_close(
                        gradient, zeros, rtol=0, atol=0, msg=f"actual={gradient}, expected={zeros}"
                    )

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_invalid_backend_is_rejected_at_boundary(self) -> None:
        """Feature: native projection backends.
        Description: Invalid backend is rejected at boundary.
        Expectation: An unknown implementation cannot silently select a different training path."""
        with self.assertRaisesRegex(ValueError, "ce_backward"):
            NativeProjectionCausalLMLoss(ce_backward="unknown")
        with self.assertRaisesRegex(ValueError, "ce_backward"):
            native_projection_cross_entropy(
                torch.randn(1, 2, 8), torch.randn(17, 8), torch.zeros(1, 2, dtype=torch.long), ce_backward="unknown"
            )
