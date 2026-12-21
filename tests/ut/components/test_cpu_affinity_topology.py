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
"""Topology tests that require no accelerator drivers."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hyper_parallel.components.host_affinity.npu_topology import resolve_domains, worker_devices
from hyper_parallel.components.host_affinity.topology import discover_nodes, ranked_l3_domains


class DiscoveryTest(unittest.TestCase):
    def test_l3_domain_selection(self):
        node = frozenset({0, 2, 4, 6, 8, 10})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cpu in node:
                path = root / f"cpu/cpu{cpu}/cache/index5"
                path.mkdir(parents=True)
                (path / "level").write_text("3")
                (path / "shared_cpu_list").write_text("0,4,8" if cpu % 4 == 0 else "2,6,10,12")
            self.assertEqual(ranked_l3_domains(node, frozenset({0, 2, 6}), root)[0], {2, 6, 10})
            self.assertEqual(ranked_l3_domains(node, frozenset({2, 4}), root)[0], {0, 4, 8})
            self.assertEqual(ranked_l3_domains(node, frozenset({4}), root)[0], {0, 4, 8})
            with self.assertRaises(ValueError):
                ranked_l3_domains(node, frozenset({4, 12}), root)
            (root / "cpu/cpu2/cache/index5/shared_cpu_list").write_text("0,2")
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                ranked_l3_domains(node, frozenset({0}), root)
            (root / "cpu/cpu2/cache/index5/level").write_text("2")
            with self.assertRaisesRegex(ValueError, "Missing"):
                ranked_l3_domains(node, frozenset({0}), root)

    def test_node_partition_without_core_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cpu").mkdir()
            (root / "cpu/online").write_text("0-3,5")
            for node, cpus in ((2, "0,2,4-5"), (7, "1,3")):
                path = root / f"node/node{node}/cpulist"
                path.parent.mkdir(parents=True)
                path.write_text(cpus)
            self.assertEqual(discover_nodes(root), {2: {0, 2, 5}, 7: {1, 3}})
            for cpus in ("1", "1-3", ""):
                (root / "node/node7/cpulist").write_text(cpus)
                with self.assertRaises(ValueError):
                    discover_nodes(root)

    def test_worker_device_mapping(self):
        env = {"LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2", "ASCEND_RT_VISIBLE_DEVICES": "3,1"}
        self.assertEqual(worker_devices(env), (1, [3, 1]))
        for devices in ("1,1", "0", "-1,0"):
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                worker_devices(dict(env, ASCEND_RT_VISIBLE_DEVICES=devices))

    @patch("hyper_parallel.components.host_affinity.npu_topology._smi")
    def test_smi(self, smi):
        nodes = {0: frozenset(range(16)), 1: frozenset(range(16, 32))}
        smi.side_effect = ["Phy-ID0 X SYS 0-15\nPhy-ID2 SYS X 16-31", "", "0 0 1 0 Ascend910\n1 0 0 2 Ascend910"]
        self.assertEqual(resolve_domains([0, 1], nodes), [nodes[1], nodes[0]])
        smi.side_effect = ["NPU0 X SYS 0-15\nNPU1 SYS X 16-31", "Ascend950", ""]
        self.assertEqual(resolve_domains([1, 0], nodes), [nodes[1], nodes[0]])

    @patch("hyper_parallel.components.host_affinity.npu_topology._smi")
    def test_pci_or_profile(self, smi):
        nodes = {0: frozenset(range(16)), 1: frozenset(range(16, 32))}
        smi.side_effect = ["Phy-ID2 X SYS", "| 1  2 | 0000:9D:00.0 |", "0 1 0 2 Ascend910"] * 3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bus = root / "0000:9d:00.0"
            bus.mkdir()
            (bus / "numa_node").write_text("1")
            self.assertEqual(resolve_domains([0], nodes, pci=root), [nodes[1]])
            (bus / "numa_node").write_text("-1")
            (bus / "local_cpulist").write_text("0-31")
            with self.assertRaises(ValueError):
                resolve_domains([0], nodes, pci=root)
            self.assertEqual(resolve_domains([0], nodes, profile='{"0":"0-15"}', pci=root), [nodes[0]])
