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
"""Regression tests for explicitly sourced per-die planning budgets."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import yaml

import ask
import plan


class TestPlanBudget(unittest.TestCase):
    """Exercise budget validation and the CLI-to-search receipt boundary."""

    @staticmethod
    def _args(**overrides) -> argparse.Namespace:
        values = {"usable_gib": None, "reserve_gib": None, "budget_gib": None, "memory_source": None}
        return argparse.Namespace(**dict(values, **overrides))

    def test_measured_pair_and_final_budget(self) -> None:
        """Both input forms produce the caller's budget without borrowing calibration."""
        original = ask.cluster_record("a3_384", {}, None)
        for args in (self._args(usable_gib=60, reserve_gib=8, memory_source="measurement A"),
                     self._args(budget_gib=52, memory_source="measurement B")):
            with self.subTest(args=args):
                record = plan.memory_budget(original, args)
                self.assertEqual(record["memory_limit_gib"], 52)
                self.assertEqual(record["memory_source"], vars(args)["memory_source"])
                self.assertNotIn("memory_limit_gib", original)

    def test_invalid_or_unsourced_budget_is_rejected(self) -> None:
        """Missing evidence and impossible values cannot start ND."""
        cases = [self._args(), self._args(budget_gib=52),
                 self._args(usable_gib=60, memory_source="source"),
                 self._args(usable_gib=60, reserve_gib=60, memory_source="source"),
                 self._args(usable_gib=60, reserve_gib=-1, memory_source="source"),
                 self._args(budget_gib=52, reserve_gib=1, memory_source="source")]
        cases += [self._args(budget_gib=value, memory_source="source") for value in (0, -1, float("inf"), float("nan"))]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                plan.memory_budget({}, args)

    def test_recorded_default_remains_available(self) -> None:
        """Existing a3_64 measurements still apply when no override is supplied."""
        record = plan.memory_budget(ask.cluster_record("a3_64", {}, None), self._args())
        self.assertAlmostEqual(record["memory_limit_gib"], 50.63)
        self.assertIn("CANN", record["memory_source"])

    def test_cli_writes_budget_and_source_before_search(self) -> None:
        """The actual planner entry emits the requested budget and provenance."""
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        run = folder / "run"
        argv = ["--family", "qwen3_5_moe", "--cluster", "a3_384", "--dies", "16",
                "--layout", "EP=1,OP=16", "--budget-gib", "52", "--memory-source", "fixture measurement",
                "--out", str(run)]
        with patch.object(ask, "price", return_value=(1, 0, [])) as price:
            self.assertEqual(plan.main(argv), 1)
        price.assert_called_once()
        config = yaml.safe_load((run / "search.yaml").read_text())
        receipt = json.loads((run / "memory_budget.json").read_text())
        self.assertEqual(config["constraint"]["memory_limit_gb"], 52)
        self.assertEqual(config["cluster"]["cards_per_node"], 16)
        self.assertEqual(receipt["memory_source"], "fixture measurement")
