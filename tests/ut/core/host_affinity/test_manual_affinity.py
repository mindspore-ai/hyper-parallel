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
"""Rank budgets, explicit thread roles and shared launch masks."""

import itertools
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from hyper_parallel.core.host_affinity import bind_worker_thread
from hyper_parallel.core.host_affinity import local_rank_cpu_masks as peers
from hyper_parallel.core.host_affinity.host_affinity_configuration import affinity_from_env
from hyper_parallel.core.host_affinity.cpu_affinity_initialization import initialize_affinity
from hyper_parallel.core.host_affinity.manual_cpu_affinity import ManualConfig, load_manual
from hyper_parallel.core.host_affinity.rank_cpu_affinity_planner import AffinityPlan, rank_partition
from hyper_parallel.core.host_affinity.thread_affinity_repair import NativeCpuAffinityRepair
from hyper_parallel.core.host_affinity.linux_worker_threads import Task


class ManualAffinityTest(unittest.TestCase):
    """Exercise validation before writing affinity and test relative CPU rules."""

    def setUp(self) -> None:
        """Prepare isolated CPU affinity fixtures for each test."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.file = Path(directory) / "roles.yaml"
        self.env = {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "2", "CPU_AFFINITY_CONF": "0",
                    "HP_AFFINITY_CONF": "cpu:manual", "HP_AFFINITY_CONFIG_PATH": str(self.file)}
        nodes = patch("hyper_parallel.core.host_affinity.manual_cpu_affinity.discover_nodes",
                      return_value={0: set(range(16)), 1: set(range(16, 32))})
        nodes.start()
        self.addCleanup(nodes.stop)

    def _config(self, content):
        self.file.write_text("version: 1\ncpu:\n" + content, encoding="utf-8")
        return load_manual(self.env)

    @patch.object(os, "sched_getaffinity", return_value=set(range(12)))
    def test_disjoint_relative_pools(self, _mask):
        """Feature: Host affinity.
        Description: Resolve role indices over sparse CPU lists.
        Expectation: Keep all role pools inside their rank.
        """
        config = self._config('  rank_cpus: {0: "0-3,8-11", 1: "16-23"}\n'
                             '  threads: {main: "0", "role:swap": {cpus: "4-7", policy: spread_l3}}')
        rules = config.resolve(0, config.budgets[0])
        self.assertEqual(rules["role:swap"].cpus, {8, 9, 10, 11})
        self.assertTrue(rules["role:swap"].spread)
        self.assertEqual(rules["main"].cpus, {0})

    @patch.object(os, "sched_setaffinity")
    def test_invalid_files_fail_before_binding(self, bind):
        for table in ('{0: "0-2"}', '{0: "0-3", 1: "3-7"}', '{0: "0-3", 1: "14-17"}',
                      '{0: "0-3", 0: "4-7", 1: "8-11"}', '{0: "0-3,1", 1: "8-11"}',
                      '{0: "0-3", 1: "8-9"}', 'native'):
            self.file.write_text('version: 1\ncpu:\n  rank_cpus: ' + table + '\n  threads: {main: "3"}')
            with self.subTest(table=table), patch.dict(os.environ, self.env, clear=True), self.assertRaises(ValueError):
                initialize_affinity("manual")
        bind.assert_not_called()

    def test_automatic_cpu_pool_ignores_yaml(self):
        """Feature: Host affinity.
        Description: Leave a manual YAML path in the environment during automatic placement.
        Expectation: Do not load thread rules or change the planned rank pool.
        """
        self.env["HP_AFFINITY_CONF"] = "cpu:node"
        cpus = frozenset({1, 3, 5})
        plan = AffinityPlan(0, 0, 0, cpus, (cpus,), cpus)
        with patch.dict(os.environ, self.env, clear=True), patch(
            "hyper_parallel.core.host_affinity.cpu_affinity_initialization.plan_worker", return_value=plan
        ), patch.object(NativeCpuAffinityRepair, "apply_plan") as apply:
            session = initialize_affinity("node")
            self.assertFalse(session._rules)
            apply.assert_called_once_with(plan)

    def test_manual_pool_with_optional_roles(self):
        """Feature: Host affinity.
        Description: Load a rank table with and without a role in the same CPU mode.
        Expectation: Only explicit YAML roles add constraints within the same rank pool.
        """
        for rules in ('', '\n  threads: {"role:swap": "1-2"}'):
            self.file.write_text('version: 1\ncpu:\n  rank_cpus: {0: "0,3,5", 1: "1,6-7"}' + rules)
            with patch.dict(os.environ, self.env, clear=True), patch.object(
                os, "sched_getaffinity", return_value=set(range(8))
            ), patch("hyper_parallel.core.host_affinity.cpu_affinity_initialization.discover_nodes",
                     return_value={0: frozenset(range(8))}), patch.object(NativeCpuAffinityRepair, "apply_plan"):
                session = initialize_affinity("manual")
                if rules:
                    self.assertEqual(session._rules["role:swap"].cpus, {3, 5})
                else:
                    self.assertFalse(session._rules)

    def test_conflicts(self):
        """Feature: Host affinity.
        Description: Combine manual placement with other CPU modes.
        Expectation: Reject conflicting policies and unsupported native modes.
        """
        self.assertEqual(affinity_from_env({"HP_AFFINITY_CONF": "cpu:manual,memory"}), ("manual", True))
        for value in ("cpu:manual,cpu", "cpu:node,cpu:manual"):
            with self.assertRaises(ValueError):
                affinity_from_env({"HP_AFFINITY_CONF": value})
        self.env["CPU_AFFINITY_CONF"] = "2"
        with self.assertRaises(ValueError):
            self._config("  rank_cpus: native")

    def test_shared_and_preallocated_masks(self):
        root = self.file.parent
        pools = [frozenset(range(23))] * 2
        left, right = [rank_partition(pools, rank, root)[0] for rank in range(2)]
        self.assertEqual((left, right), (set(range(12)), set(range(12, 23))))
        self.assertEqual(rank_partition([left, right], 1, root)[0], right)
        with self.assertRaises(ValueError):
            rank_partition([left, frozenset(range(8, 16))], 1, root)

    def test_native_table_checks_peer_before_first_write(self):
        """Feature: Host affinity.
        Description: Provide a peer table outside the native mask.
        Expectation: Fail validation before any write.
        """
        self.env["CPU_AFFINITY_CONF"] = "1"
        config = self._config('  rank_cpus: {0: "0-3", 1: "16-19"}')
        masks = [frozenset(range(4)), frozenset(range(17, 21))]
        controller = NativeCpuAffinityRepair(os.getpid(), numa=True)
        with patch.object(controller, "_native_mask", return_value=masks[0]), patch(
            "hyper_parallel.core.host_affinity.thread_affinity_repair.peer_masks", return_value=masks
        ), patch.object(os, "sched_setaffinity") as bind, self.assertRaisesRegex(ValueError, "exceeds"):
            controller.start_native(config)
        bind.assert_not_called()


class RoleBindingTest(unittest.TestCase):
    """Use real Linux threads. Only the L3 group boundaries are synthetic."""

    @unittest.skipUnless(hasattr(os, "sched_setaffinity"), "Linux CPU affinity required")
    @patch.dict(os.environ, {"HP_CPU_AFFINITY": "repair_l3"}, clear=True)
    def test_inherited_mask_weighted_registration_and_replacement(self):
        """Feature: Host affinity.
        Description: Register workers that inherit a single core.
        Expectation: Balance capacity and release slots on exit.
        """
        available = sorted(os.sched_getaffinity(0))
        if len(available) < 6 or os.getpid() != threading.get_native_id():
            self.skipTest("Requires six CPUs and process leader")
        # No other thread in the test runner should be changed.
        cpus = frozenset(available[:6])
        groups = (frozenset(available[:4]), frozenset(available[4:6]))
        controller = NativeCpuAffinityRepair(os.getpid(), l3=True)
        self.addCleanup(controller.close)
        with patch("hyper_parallel.core.host_affinity.thread_affinity_repair.worker_tasks", return_value=set()):
            controller.apply_plan(AffinityPlan(0, 0, 0, cpus, groups, cpus))
        with patch.object(controller, "_capacity", side_effect=len):
            try:
                os.sched_setaffinity(0, {available[0]})
                for _ in range(2):
                    barrier = threading.Barrier(6)

                    def _worker(_index):
                        self.assertEqual(os.sched_getaffinity(0), {available[0]})
                        self.assertTrue(bind_worker_thread(role="swap"))
                        self.assertTrue(bind_worker_thread(role="swap"))
                        barrier.wait(timeout=10)
                        return os.sched_getaffinity(0)

                    with ThreadPoolExecutor(6) as pool:
                        results = list(pool.map(_worker, range(6)))
                    self.assertEqual(results.count(groups[0]), 4)
                    self.assertEqual(results.count(groups[1]), 2)
            finally:
                os.sched_setaffinity(0, cpus)
        controller.close()
        self.assertEqual(sorted(os.sched_getaffinity(0)), available)

    def test_manual_name_default_and_inherited_role(self):
        """Feature: Manual thread roles.
        Description: Register a worker and then replace its CPU mask externally.
        Expectation: Keep range repair active without reapplying a superseded role.
        """
        pid = os.getpid()
        pool = frozenset(range(12))
        controller = NativeCpuAffinityRepair(pid, numa=True)
        config = ManualConfig(0, 1, {}, {"name:reader": "4-5", "default": "6-7",
                                       "release": "9", "role:swap": "8-11"}, frozenset())
        controller.configure_manual(config, pool)
        controller._native = pool
        for name, expected in (("reader", {4, 5}), ("unknown", {6, 7}), ("release_thread", {9})):
            task = Task(pid, 42, 1, name)
            self.assertEqual(controller._manual_target(task, set(pool), {})[0], expected)
        self.assertFalse(controller._manual_target(Task(pid, 42, 1, "reader"), {0}, {})[0])
        with patch.object(Task, "read", return_value=Task(pid, 42, 1, "reader")), patch.object(
            os, "sched_getaffinity", side_effect=[{0}, {8, 9, 10, 11}]
        ), patch.object(os, "sched_setaffinity") as bind:
            self.assertTrue(controller.register("swap"))
            bind.assert_called_once_with(0, {8, 9, 10, 11})
        task = Task(pid, 42, 1, "reader")
        controller._check_owner(42, {3, 14})
        self.assertEqual(controller._manual_target(task, {3, 14}, {})[0], {3})


class SnapshotTest(unittest.TestCase):
    """Two peers should agree on one immutable snapshot per Trainer lifetime."""

    def test_torchrun_snapshot(self):
        """Feature: Host affinity.
        Description: Exchange two rounds of rank masks.
        Expectation: Each generation reads only its own snapshots.
        """
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempt_0"
            for rank in range(2):
                (attempt / str(rank)).mkdir(parents=True)

            def _snapshot(rank):
                env = {"LOCAL_WORLD_SIZE": "2", "LOCAL_RANK": str(rank),
                       "TORCHELASTIC_ERROR_FILE": str(attempt / str(rank) / "error.json")}
                return peers.peer_masks(env, {rank, rank + 2}, "initial")

            with patch.object(peers, "_GENERATIONS", itertools.chain([0, 0], [1, 1])):
                with ThreadPoolExecutor(2) as workers:
                    for _ in range(2):
                        for masks in workers.map(_snapshot, range(2)):
                            self.assertEqual(masks, [{0, 2}, {1, 3}])

    @patch.dict(os.environ, {"LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"}, clear=True)
    def test_native_shared_mask_is_split(self):
        shared = frozenset(range(12))
        with patch(
            "hyper_parallel.core.host_affinity.thread_affinity_repair.peer_masks", return_value=[shared, shared]
        ), patch(
            "hyper_parallel.core.host_affinity.thread_affinity_repair.discover_nodes", return_value={0: shared}
        ), patch("hyper_parallel.core.host_affinity.thread_affinity_repair.rank_partition",
                 return_value=(frozenset(range(6, 12)), (frozenset(range(6, 12)),))):
            controller = NativeCpuAffinityRepair(os.getpid(), numa=True)
            self.addCleanup(controller.close)
            with patch.object(controller, "_native_mask", return_value=shared), patch.object(
                controller, "_bind_worker"
            ) as narrow:
                controller.start_native()
                narrow.assert_called_once()
                self.assertEqual(controller.domain, set(range(6, 12)))
