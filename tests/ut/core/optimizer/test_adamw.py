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
"""Unit tests for the AdamW optimizer."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.core.optimizer.adamw import AdamW


class TestAdamW(unittest.TestCase):
    """Verify the step tensors passed to the fused AdamW operator."""

    def test_adjacent_updates_and_storage_replacement(self):
        """Compare packed and leaf AdamW after a missing gradient and storage changes."""
        initial = torch.arange(16).float().cos().bfloat16()
        packed, reference = [
            [torch.nn.Parameter(tensor) for tensor in initial.clone().split(8)] for _ in range(2)
        ]
        fused, plain = AdamW(packed), AdamW(reference)
        fused.coalesced_groups = (tuple(packed),)
        for step in range(4):
            for params, optimizer in ((packed, fused), (reference, plain)):
                if step == 2:
                    params[1].data = params[1].detach().clone()
                for index, grad in enumerate((initial + step).split(8)):
                    params[index].grad = None if step == 1 and index else grad
                optimizer.step()
            for left, right in zip(packed, reference, strict=True):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
                for name in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(fused.state[left][name], plain.state[right][name], rtol=0, atol=0)
        self.assertEqual(fused.param_groups[0]["step"], 4)

    def test_fused_step_uses_float32(self) -> None:
        """
        Feature: Fused AdamW step dtype.
        Description: Capture the step tensors passed by two optimizer updates.
        Expectation: Each fused call receives a float32 step with the current count.
        """
        parameter = torch.nn.Parameter(torch.ones(2, device="cpu"))
        parameter.grad = torch.ones_like(parameter)
        optimizer = AdamW([parameter])

        with patch("hyper_parallel.core.optimizer.adamw.torch._fused_adamw_") as fused_adamw:
            optimizer.step()
            optimizer.step()

        self.assertEqual(fused_adamw.call_count, 2)
        for step, fused_call in enumerate(fused_adamw.call_args_list, start=1):
            state_steps = fused_call.args[5]
            self.assertEqual(len(state_steps), 1)
            torch.testing.assert_close(state_steps[0], torch.tensor(float(step), dtype=torch.float32, device="cpu"))
