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
"""Fixed-capacity single-owner expert relocation planning."""

import unittest

import numpy as np

from hyper_parallel.distributed.expert_parallel.eplb_planner import (
    expert_relocation_greedy, validate_relocation_options,
)


class TestEPLBPlanner(unittest.TestCase):
    """Check deterministic capacity-constrained greedy placement."""

    def test_balanced_single_ownership(self) -> None:
        """Feature: Expert relocation planner.
        Description: Reassign adjacent hot experts and randomized loads.
        Expectation: Each expert has one owner and each rank retains the same capacity.
        """
        order = expert_relocation_greedy(np.array([20, 18, 1, 1]), 2)
        np.testing.assert_array_equal(order, [0, 3, 1, 2])
        for size in (2, 4):
            for seed in range(20):
                loads = np.random.default_rng(seed).integers(0, 100, size * 3)
                order = expert_relocation_greedy(loads, size)
                np.testing.assert_array_equal(np.sort(order), np.arange(size * 3))
                np.testing.assert_array_equal(order, expert_relocation_greedy(loads, size))
                self.assertEqual(order.reshape(size, 3).shape, (size, 3))
        np.testing.assert_array_equal(expert_relocation_greedy(np.zeros(4), 2), np.arange(4))

    def test_invalid_configuration(self) -> None:
        """Feature: Relocation configuration validation.
        Description: Supply invalid cadence, loads and rank counts.
        Expectation: Malformed options fail before communication.
        """
        for initial, freq in ((0, 50), (20, 0), (True, 50), (20, 1.5), (-1, 50)):
            with self.subTest(initial=initial, freq=freq), self.assertRaises(ValueError):
                validate_relocation_options(initial, freq)
        for load, size in (([-1, 2], 2), ([float("nan"), 0], 2), ([1, 2, 3], 2),
                           ([], 2), ([[1, 2]], 2), ([1, 2], 0), ([1, 2], True)):
            with self.subTest(load=load, size=size), self.assertRaises(ValueError):
                expert_relocation_greedy(np.asarray(load), size)
