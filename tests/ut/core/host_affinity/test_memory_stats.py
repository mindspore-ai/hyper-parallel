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
"""Validate best-effort Linux NUMA diagnostics independently of training hardware."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hyper_parallel.core.host_affinity.numa_memory_statistics import memory_snapshot


class MemoryStatsTest(unittest.TestCase):
    """Check units, page orders, NUMA selection and partially available counters."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.info = self.root / "node2/meminfo"
        self.info.parent.mkdir()
        self.info.write_text("Node 2 MemFree: 1536 kB\n")
        self.buddy = self.root / "buddyinfo"

    @patch("os.sysconf", return_value=4096)
    def test_normal_orders(self, _page):
        self.buddy.write_text("Node 0, zone Normal 0 0 0 0 0 0 0 0 0 99\n"
                              "Node 2, zone DMA32 0 0 0 0 0 0 0 0 0 99\n"
                              "Node 2, zone   Normal 0 0 0 0 0 0 0 0 100 3 1\n")
        self.assertEqual(memory_snapshot(2, self.root, self.buddy),
                         "node=2 free_mib=1.50 normal_free_ge_2m_mib=10.00")

    @patch("os.sysconf", return_value=65536)
    def test_large_pages_and_partial_data(self, _page):
        self.assertEqual(memory_snapshot(2, self.root, self.buddy),
                         "node=2 free_mib=1.50 normal_free_ge_2m_mib=unknown")
        self.info.unlink()
        self.buddy.write_text("Node 2, zone Normal 0 0 0 0 4 2\n")
        self.assertEqual(memory_snapshot(2, self.root, self.buddy),
                         "node=2 free_mib=unknown normal_free_ge_2m_mib=4.00")

    @patch("os.sysconf", return_value=4096)
    def test_invalid_and_zero(self, _page):
        self.info.write_text("Node 2 MemFree: -1 kB\n")
        self.buddy.write_text("Node 2, zone Normal bad\n")
        self.assertEqual(memory_snapshot(2, self.root, self.buddy),
                         "node=2 free_mib=unknown normal_free_ge_2m_mib=unknown")
        self.info.write_text("Node 2 MemFree: 0 kB\n")
        self.buddy.write_text("Node 2, zone Normal 100 0 0 0 0 0 0 0 0 0\n")
        self.assertEqual(memory_snapshot(2, self.root, self.buddy),
                         "node=2 free_mib=0.00 normal_free_ge_2m_mib=0.00")
