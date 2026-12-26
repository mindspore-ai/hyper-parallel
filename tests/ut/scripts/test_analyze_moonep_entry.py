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
"""Check signed attribution for shared-clock EP groups."""
import unittest

from scripts.analyze_moonep_entry import compare


class TestEntrySkew(unittest.TestCase):
    def test_host_delta_uses_device_endpoints(self):
        # Rank 4 submits first, but enters last. Rank 9 submits last.
        runs = {4: [("forward", 0, 7_000_000, 10_000_000)],
                7: [("forward", 1_000_000, 2_000_000, 11_000_000)],
                9: [("forward", 3_000_000, 4_000_000, 9_000_000)]}
        row, = compare(runs)
        self.assertEqual((row["first_rank"], row["last_rank"]), (7, 4))
        self.assertEqual(row["host_delta_ms"], -1)
        self.assertEqual(row["queue_delta_ms"], 6)
        self.assertEqual(row["entry_skew_ms"], 5)
        self.assertEqual(row["after_last_entry_ms"], 4)

    def test_reject_incompatible_traces(self):
        forward = [("forward", 1, 2, 3)]
        for runs in ({1: forward}, {1: forward, 2: []}, {1: forward, 2: [("backward", 1, 2, 3)]}):
            with self.assertRaises(ValueError):
                list(compare(runs))
