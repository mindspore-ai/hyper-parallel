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
"""Check scope-matched hardware arithmetic and sample coverage."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(ROOT / ".agent/skills/mfu-riser/scripts"), *sys.path]):
    import riser_contract as contract


class TestCounterWindow(unittest.TestCase):
    """Keep counter samples aligned with the unprofiled update window."""

    def test_matched_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            evidence = root / "counters"
            evidence.write_text("raw")
            samples = [{"step": 1, "time_s": 1, "model_flops": 10},
                       {"step": 2, "time_s": 2, "model_flops": 50}]
            row = {"step": 2, "executed_flops": 80}
            receipt = {"method": "hardware_counters", "coverage": "one rank", "evidence": "counters",
                       "sha256": contract.hash_file(evidence), "samples": [row]}
            metrics = contract._executed_work_metrics(receipt, samples, 100, root, {})
            self.assertEqual(metrics["hfu_percent"], 40)
            self.assertEqual(metrics["model_mfu_in_hfu_window_percent"], 25)
            self.assertEqual(contract.target_hfu_at_fixed_work_ratio(metrics, 30), 48)
            receipt["samples"].append(row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                contract._executed_work_metrics(receipt, samples, 100, root, {})

    def test_no_projection_for_estimate(self):
        self.assertIsNone(contract.target_hfu_at_fixed_work_ratio({"hfu_method": "estimate"}, 30))
