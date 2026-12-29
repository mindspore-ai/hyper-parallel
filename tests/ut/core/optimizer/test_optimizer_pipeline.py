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
"""Standalone tests of the stage executor without process groups."""

import unittest
from typing import Callable, Optional

import torch

from hyper_parallel.core.optimizer import OptimizerPipeline


class TestOptimizerPipeline(unittest.TestCase):
    """Check the independent optimizer contract without Muon or HSDP."""

    def test_sgd_with_empty_stage_and_lazy_momentum(self) -> None:
        """Feature: Independent optimizer stages.
        Description: Run three stages with momentum SGD and a missing gradient.
        Expectation: Publish empty stages, respect live LR changes and update each parameter once.
        """
        a, b = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
        # Automatic foreach selection can query torch_npu even for CPU parameters.
        opt = torch.optim.SGD([a, b], lr=0.5, momentum=0.5, foreach=False)
        pipeline = OptimizerPipeline(opt, torch.optim.SGD, [{a}, set(), {b}])
        events = []
        a.grad = torch.ones_like(a)
        pipeline.step(lambda i: events.append((i, a.item(), b.item())))
        self.assertEqual(events, [(0, 0.5, 1), (1, 0.5, 1), (2, 0.5, 1)])
        self.assertNotIn(b, opt.state)
        opt.param_groups[0]["lr"] = 0.25
        b.grad = torch.ones_like(b)
        pipeline.step(lambda i: events.append((i, a.item(), b.item())))
        self.assertEqual(events[-3:], [(0, 0.125, 1), (1, 0.125, 1), (2, 0.125, 0.75)])
        self.assertEqual(len(opt.state_dict()["param_groups"]), 1)
        self.assertTrue(all(worker.state is opt.state for worker in pipeline.workers))

    def test_group_counter_is_advanced_once(self) -> None:
        """Feature: Independent optimizer stages.
        Description: Use two workers with a mutable tensor counter.
        Expectation: An in-place tensor step counter must not advance once per stage.
        """
        class CountingSGD(torch.optim.SGD):
            """Example of an independent third-party optimizer with a group counter."""

            def step(self, closure: Optional[Callable] = None) -> Optional[float]:
                """Increment a group counter in place before updating the parameters."""
                self.param_groups[0]["step"].add_(1)
                return super().step(closure)

        a, b = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
        opt = CountingSGD([a, b], lr=0.1, foreach=False)
        opt.param_groups[0]["step"] = torch.tensor(7)
        pipeline = OptimizerPipeline(opt, CountingSGD, [{a}, {b}])
        pipeline.step(lambda _: None)
        self.assertEqual(opt.param_groups[0]["step"].item(), 8)

    def test_invalid_stages_and_factories(self) -> None:
        """Feature: Independent optimizer stages.
        Description: Construct invalid partitions and return the public optimizer from a factory.
        Expectation: Reject missing, duplicate or foreign members and non-independent workers.
        """
        a, b, c = (torch.nn.Parameter(torch.ones(1)) for _ in range(3))
        opt = torch.optim.SGD([a, b], lr=0.1)
        for stages in ([], [{a}], [{a}, {a, b}], [{a}, {b, c}]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                OptimizerPipeline(opt, torch.optim.SGD, stages)
        with self.assertRaisesRegex(ValueError, "fresh"):
            OptimizerPipeline(opt, lambda _: opt, [{a, b}])
