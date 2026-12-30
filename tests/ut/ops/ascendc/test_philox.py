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
"""Host-side tests for Ascend Philox coordinates and native block accounting."""

import unittest
from unittest.mock import patch

import torch

import hyper_parallel as hp
from hyper_parallel.ops.ascendc.philox.api import PhiloxRegion, _block_plan


class TestPhilox(unittest.TestCase):
    """Validate counter boundaries without requiring an Ascend runtime."""

    def test_counter_windows(self):
        """
        Feature: Ascend Philox initialization
        Description: Four lanes across 78 * 2048 virtual threads consume four counter units.
        Expectation: The offset increases by four exactly at each new window.
        """
        for size, expected in [(0, 0), (1, 4), (638976, 4), (638977, 8)]:
            with self.subTest(size=size):
                self.assertEqual(_block_plan((size,), 4), ([0], [0], expected))

    def test_native_split(self):
        """
        Feature: Ascend Philox initialization
        Description: Cross the 32-bit byte limit and check the initial unsplit reservation.
        Expectation: Block offsets match the native 16 GiB draw and more than eight blocks fail.
        """
        self.assertEqual(_block_plan((2**29,), 4), ([0], [0], 3364))
        starts, offsets, advance = _block_plan((65536, 65536), 4)
        self.assertEqual(starts, [i * 2**29 for i in range(8)])
        self.assertEqual(offsets, [26888 + i * 3364 for i in range(8)])
        self.assertEqual(advance, 53800)
        with self.assertRaisesRegex(NotImplementedError, "eight"):
            _block_plan((2**33,), 4)

    def test_coordinates(self):
        """
        Feature: Ascend Philox initialization
        Description: Reject invalid coordinates before touching the generator or loading CANN.
        Expectation: Invalid calls raise a value or type error on the host.
        """
        output = torch.empty(3)
        for options in ({"seed": -1}, {"seed": 2**64}, {"offset": -4}, {"offset": 6},
                        {"thread_idx": -1}, {"thread_idx": 159744}, {"lane": 4},
                        {"distribution": "invalid"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                hp.philox_(output, **{"seed": 0, **options})
        with self.assertRaises(TypeError):
            hp.philox_(output, seed=0.5)
        with self.assertRaisesRegex(ValueError, "contiguous NPU"):
            hp.philox_(output, seed=0)

    @patch.object(PhiloxRegion, "fill")
    def test_unsigned_seed(self, fill):
        """
        Feature: Ascend Philox initialization
        Description: Keep the full bit pattern when passing a uint64 seed through the int64 operator schema.
        Expectation: The maximum unsigned seed reaches the kernel as -1.
        """
        hp.philox_(torch.empty(2), seed=2**64 - 1, offset=12, thread_idx=5, lane=3)
        self.assertEqual(fill.call_args.kwargs["coordinates"], (-1, 12, 5, 3))

    def test_storage_mismatch(self):
        """
        Feature: Ascend Philox initialization
        Description: Reject mismatched local storage before launching a kernel.
        Expectation: The shape check raises a value error.
        """
        region = PhiloxRegion((8, 8), (0, 4), (8, 4))
        with self.assertRaisesRegex(ValueError, "shape"):
            region.fill(torch.empty(4, 8), "uniform", (0., 1.))
