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
"""Auxiliary gradients must follow the scalar objective under recomputation."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.components import functional, losses
from hyper_parallel.components.losses.aux_loss import (
    aux_loss_auto_scale,
    aux_loss_scale_context,
    bind_aux_loss_scale,
    set_aux_loss_scale,
)


class TestAuxLossScale(unittest.TestCase):
    """Compare injected gradients against an explicit scalar objective."""

    def setUp(self) -> None:
        """Keep CPU checkpoint tests independent of the registered accelerator."""
        self.addCleanup(DefaultDeviceType.set_device_type, DefaultDeviceType.get_device_type())
        DefaultDeviceType.set_device_type("cpu")

    def tearDown(self) -> None:
        """Restore the standalone API's default scale."""
        set_aux_loss_scale(torch.tensor(1.0))

    def test_scaling_exports_belong_to_losses(self) -> None:
        """Resolve the package exports to the scaler and microstep context in losses."""
        for function in (aux_loss_auto_scale, aux_loss_scale_context, bind_aux_loss_scale, set_aux_loss_scale):
            with self.subTest(name=function.__name__):
                self.assertIs(getattr(losses, function.__name__), function)
                self.assertFalse(hasattr(functional, function.__name__))

    def test_weighting_and_checkpoint_match_explicit_loss(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Token weighting, loss scaling and checkpointing affect both losses.
        Expectation: Eager and both checkpoint modes match the explicitly weighted auxiliary gradient.
        """
        for use_checkpoint in (False, True):
            for reentrant in (False, True):
                for scale in (0.0, 0.125, 3.0):
                    with self.subTest(checkpoint=use_checkpoint, reentrant=reentrant, scale=scale):
                        value = torch.tensor([0.5, 2.0], requires_grad=True)

                        def forward(inputs: torch.Tensor) -> torch.Tensor:
                            """Attach a scalar penalty to an unchanged activation."""
                            return aux_loss_auto_scale(inputs.square(), inputs.pow(3).mean())

                        with aux_loss_scale_context():
                            output = (
                                checkpoint(forward, value, use_reentrant=reentrant)
                                if use_checkpoint else forward(value)
                            )
                            loss = output.sum()
                            bind_aux_loss_scale(loss)
                            (loss * scale).backward()
                        expected = scale * (2 * value.detach() + 1.5 * value.detach().square())
                        torch.testing.assert_close(value.grad, expected)
                        torch.testing.assert_close(output, value.detach().square())

    def test_contexts_and_manual_scale_do_not_leak(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Nested microsteps restore their context and preserve manual callers.
        Expectation: Nested contexts remain independent and the manual fallback retains its own scale.
        """
        set_aux_loss_scale(torch.tensor(7.0))
        outer = torch.tensor(2.0, requires_grad=True)
        inner = torch.tensor(3.0, requires_grad=True)
        with aux_loss_scale_context():
            outer_loss = aux_loss_auto_scale(outer * 0, outer.square())
            bind_aux_loss_scale(outer_loss)
            with aux_loss_scale_context():
                inner_loss = aux_loss_auto_scale(inner * 0, inner.square())
                bind_aux_loss_scale(inner_loss)
                (inner_loss * 0.5).backward()
            (outer_loss * 0.25).backward()
        torch.testing.assert_close(outer.grad, torch.tensor(1.0))
        torch.testing.assert_close(inner.grad, torch.tensor(3.0))
        standalone = torch.tensor(2.0, requires_grad=True)
        aux_loss_auto_scale(standalone * 0, standalone.square()).backward()
        torch.testing.assert_close(standalone.grad, torch.tensor(28.0))

    def test_no_auxiliary_loss_leaves_main_gradient_unchanged(self) -> None:
        """
        Feature: Auxiliary-loss training lifecycle.
        Description: Ordinary models retain the same scalar objective.
        Expectation: The main gradient remains exactly that of the task loss.
        """
        value = torch.tensor(2.0, requires_grad=True)
        with aux_loss_scale_context():
            loss = value.square()
            bind_aux_loss_scale(loss)
            (loss * 0.25).backward()
        torch.testing.assert_close(value.grad, torch.tensor(1.0))

    def test_partitioned_auxiliary_uses_the_shared_token_weight(self) -> None:
        """Give both query shards the same mean weight while keeping task loss local."""
        group = Mock()
        group.size.return_value = 2
        for local_weight in (0.0, 6.0):
            with self.subTest(local_weight=local_weight):
                main, first, second, local = [
                    torch.tensor(2.0, requires_grad=True) for _ in range(4)
                ]
                with patch(
                    "hyper_parallel.components.losses.aux_loss.differentiable_all_reduce",
                    return_value=torch.tensor(6.0),
                ) as sum_weights, aux_loss_scale_context():
                    output = aux_loss_auto_scale(main.square(), first.square(), average_scale_over=group)
                    output = aux_loss_auto_scale(output, second.square(), average_scale_over=group)
                    output = aux_loss_auto_scale(output, local.square())
                    bind_aux_loss_scale(output)
                    (output * local_weight).backward()
                torch.testing.assert_close(main.grad, torch.tensor(4.0 * local_weight), rtol=0, atol=0)
                torch.testing.assert_close(local.grad, main.grad, rtol=0, atol=0)
                torch.testing.assert_close(first.grad, torch.tensor(12.0), rtol=0, atol=0)
                torch.testing.assert_close(second.grad, first.grad, rtol=0, atol=0)
                sum_weights.assert_called_once()
                scale, operation, actual_group = sum_weights.call_args.args
                torch.testing.assert_close(scale, torch.tensor(local_weight), rtol=0, atol=0)
                self.assertEqual(operation, "sum")
                self.assertIs(actual_group, group)
