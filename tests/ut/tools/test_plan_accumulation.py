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
"""Test fit rejection and the held-out decision for accumulation."""

from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(ROOT / ".agent/skills/mfu-riser/scripts"), *sys.path]):
    import plan_accumulation


class TestPlanAccumulation(unittest.TestCase):
    """Validate fixed work per microbatch and held-out timing checks."""

    @staticmethod
    def observation(count, seconds):
        """Build an observation with constant token and FLOP counts per microbatch."""
        return {"microbatches": count, "mean_step_seconds": seconds, "mfu_percent": 30 * count / seconds,
                "tokens_per_second_per_device": 200 * count / seconds}

    def test_holdout(self):
        rows = [self.observation(1, 3), self.observation(2, 5), self.observation(4, 9)]
        result = plan_accumulation.estimate(rows, [6], 30, 0.01)
        self.assertEqual(result["probe_estimates"][0]["predicted_mean_step_seconds"], 13)
        rows[-1] = self.observation(4, 12)
        self.assertEqual(plan_accumulation.estimate(rows, [6], 30, 0.01)["probe_estimates"], [])

    def test_changed_work(self):
        rows = [self.observation(1, 3), self.observation(2, 5)]
        rows[1]["mfu_percent"] = 20
        with self.assertRaisesRegex(ValueError, "work per microbatch"):
            plan_accumulation.estimate(rows, [6], 30, 0.01)
