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
"""Reject incomplete npu-smi tables rather than silently dropping devices."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/parse_npu_hbm.py"
SPEC = importlib.util.spec_from_file_location("parse_npu_hbm", SCRIPT)
PARSER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PARSER)
HEADER = "| Chip Device | Bus-Id | HBM-Usage(MB) |\n"
VALID = "| 0 0 | x | 3000 / 73728 |\n"


class TestParseNpuHbm(unittest.TestCase):
    """Validate all device rows, including mixed good and bad records."""

    def test_mixed_invalid_identity_or_hbm_fails(self) -> None:
        """One valid die cannot hide missing IDs, missing columns, or invalid HBM."""
        rows = ("| 1 - | x | N/A |", "| - 1 | x | 0 / 73728 |", "| 1 | x | 0 / 73728 |",
                "| | x | 0 / 73728 |", "| N/A | x | N/A |", "| 1 1 | x | N/A |", "| 1 1 | x |",
                "| - - | - | - |")
        for row in rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                PARSER.parse_hbm(HEADER + VALID + row)

    def test_card_metadata_separators_and_process_table(self) -> None:
        """Recognized npu-smi health rows are distinct from Chip/Device records."""
        text = ("| NPU Name | Health | Power(W) |\n" + HEADER + "+-------+-------+-------+\n"
                "| 0 Ascend910_9391 | OK | 80 |\n" + VALID + "|-------|-------|-------|\n"
                "| 1 910B | OK | 90 |\n| 1 1 | x | 0 36004/ 65536 |\n"
                "| NPU Chip | Process id | Process memory(MB) |\n| 0 0 | 123 | 100 |")
        self.assertEqual(PARSER.parse_hbm(text), [(3000, 73728), (36004, 65536)])
