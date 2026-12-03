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


"""Portable fallbacks and option contracts for row-bounded projection loss."""
import unittest
import torch
from torch.nn import functional
from hyper_parallel.components.losses.row_projection_cross_entropy import RowProjectionCausalLMLoss
from tests.common.mark_utils import arg_mark


class TestRowProjectionLoss(unittest.TestCase):
    """Compare the portable objective to independent native cross entropy."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_shift_normalization_and_gradients(self) -> None:
        """Feature: row projection loss.
        Description: Compare label shift, external normalization and both gradients.
        Expectation: CPU fallback matches the independent native FP32 objective.
        """
        torch.manual_seed(42)
        hidden = torch.randn(2, 5, 7, requires_grad=True)
        weight = torch.randn(11, 7, requires_grad=True)
        labels = torch.randint(0, 11, (2, 5))
        labels[0, 2] = -100
        other = hidden.detach().clone().requires_grad_(True)
        head = weight.detach().clone().requires_grad_(True)
        targets = functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        expected = (
            functional.cross_entropy(
                functional.linear(other, head).flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
            )
            / 17
        )
        actual = RowProjectionCausalLMLoss(3).projection_loss(hidden, weight, labels, num_items_in_batch=17)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(hidden.grad, other.grad)
        torch.testing.assert_close(weight.grad, head.grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_invalid_chunk_and_shape(self) -> None:
        """Feature: row projection loss.
        Description: Exercise invalid projection options and tensor shapes.
        Expectation: Bad input fails before private projection allocation.
        """
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                RowProjectionCausalLMLoss(value)
        with self.assertRaises(ValueError):
            RowProjectionCausalLMLoss().projection_loss(
                torch.randn(2, 3, 7), torch.randn(11, 7), torch.zeros(2, 4, dtype=torch.long)
            )
