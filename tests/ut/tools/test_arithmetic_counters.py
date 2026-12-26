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
"""Validate physical-core coverage on temporary profiling databases."""

import sqlite3
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
with mock.patch.object(sys, "path", [str(ROOT / ".agent/skills/profiling/scripts"), *sys.path]):
    import arithmetic_counters


class TestArithmeticCounters(unittest.TestCase):
    """Cover missing, overlapping and independent engine inventories."""

    def test_core_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            folder = base / "device_0/sqlite"
            folder.mkdir(parents=True)
            for name in ("aicore.db", "ai_vector_core.db"):
                db = sqlite3.connect(folder / name)
                self.addCleanup(db.close)
                db.execute(f"CREATE TABLE EventCount ({', '.join(arithmetic_counters.COLUMNS)})")
                db.execute("INSERT INTO EventCount VALUES(0, 1, 2, 3, 4, 5, 6, 7)")
                db.commit()
            with self.assertRaisesRegex(ValueError, "share physical"):
                arithmetic_counters.read_arithmetic_counters(base, [0], 1, 1)
            db.execute("UPDATE EventCount SET coreid=1")
            db.commit()
            result = arithmetic_counters.read_arithmetic_counters(base, [0], 1, 1)
            self.assertEqual(len(result["devices"][0]["tables"]), 2)
            with self.assertRaisesRegex(ValueError, "distinct physical"):
                arithmetic_counters.read_arithmetic_counters(base, [0], 2, 1)
