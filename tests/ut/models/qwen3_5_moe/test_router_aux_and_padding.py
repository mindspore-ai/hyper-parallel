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
"""Router auxiliary-loss masking and real-token padding contracts."""

import inspect
import unittest

import torch
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import load_balancing_loss_func

from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    _aux_loss_mask,
    _load_balancing_aux_loss,
)


class TestAuxLossMaskCombination(unittest.TestCase):
    """The model builds one mask from padded positions and the batch's real-token mask."""

    def test_no_mask_stays_none(self) -> None:
        self.assertIsNone(_aux_loss_mask(None, None))

    def test_attention_mask_is_used_alone(self) -> None:
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        self.assertIs(_aux_loss_mask(mask, None), mask)

    def test_token_valid_mask_is_used_alone(self) -> None:
        valid = torch.tensor([[True, False, True]])
        self.assertIs(_aux_loss_mask(None, valid), valid)

    def test_both_masks_multiply(self) -> None:
        # A real token inside padding or a padded position inside the valid range
        # is only kept when both sources agree.
        attention = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
        valid = torch.tensor([[True, True, False, True]])
        combined = _aux_loss_mask(attention, valid)
        torch.testing.assert_close(combined, torch.tensor([[1.0, 0.0, 0.0, 1.0]]))


class TestAuxLossMasking(unittest.TestCase):
    """Padding must not contribute to the load-balancing objective."""

    @staticmethod
    def _router_logits(rows: int = 6, experts: int = 4, layers: int = 2) -> tuple[torch.Tensor, ...]:
        generator = torch.Generator().manual_seed(7)
        return tuple(torch.randn(rows, experts, generator=generator) for _ in range(layers))

    def test_balanced_top1_matches_reference_value(self) -> None:
        # Two tokens prefer expert 0, two prefer expert 1: both the assignment
        # fraction and the mean probability are 0.5, so the objective is
        # num_experts * (0.5 * 0.5 + 0.5 * 0.5) = 1.
        logits = torch.tensor([[10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0]])
        loss = _load_balancing_aux_loss((logits,), num_experts=2, top_k=1, attention_mask=None)
        torch.testing.assert_close(loss, torch.tensor(1.0), rtol=0, atol=1e-4)

    def test_masked_rows_do_not_contribute(self) -> None:
        logits = self._router_logits()
        mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        baseline = _load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=mask)

        changed = tuple(layer.clone() for layer in logits)
        for layer in changed:
            layer[4:] = 1000.0  # arbitrary values on the padded rows
        shifted = _load_balancing_aux_loss(changed, num_experts=4, top_k=2, attention_mask=mask)
        torch.testing.assert_close(shifted, baseline, rtol=0, atol=0)

    def test_unmasked_padding_changes_the_objective(self) -> None:
        # Documents why the mask matters: the same logits without a mask move the
        # objective, so a padded batch cannot rely on CE labels alone.
        logits = self._router_logits()
        masked = _load_balancing_aux_loss(
            logits, num_experts=4, top_k=2,
            attention_mask=torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0]))
        unmasked = _load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=None)
        self.assertGreater(abs(float(unmasked) - float(masked)), 1e-6)

    def test_matches_the_released_reference_function(self) -> None:
        logits = self._router_logits()
        mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        ours = _load_balancing_aux_loss(logits, num_experts=4, top_k=2, attention_mask=mask)
        reference = load_balancing_loss_func(logits, 4, 2, mask)
        torch.testing.assert_close(ours, reference, rtol=0, atol=0)


class TestModelForwardContract(unittest.TestCase):
    """The forward signature must accept the batch field instead of swallowing it."""

    def test_forward_accepts_token_valid_mask(self) -> None:
        # A **kwargs-only signature silently drops the field, which is exactly the
        # regression this guards: padding then reaches the router auxiliary loss.
        parameters = inspect.signature(Qwen3_5MoeForCausalLM.forward).parameters
        self.assertIn("token_valid_mask", parameters)


if __name__ == "__main__":
    unittest.main()
