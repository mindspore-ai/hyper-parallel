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
"""Exercise autonomous initialization without starting distributed workers."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hyper_parallel.core.host_affinity import cpu_affinity_initialization as initialization
from hyper_parallel.core.host_affinity import rank_cpu_affinity_planner as planner
from hyper_parallel.core.host_affinity.npu_cpu_topology import UnknownDeviceLocality
from hyper_parallel.trainer import base
from hyper_parallel.trainer.callbacks import cpu_affinity_callback as callback


class PlanningTest(unittest.TestCase):
    """Build fake NUMA, L3 and SMT topologies with noncontiguous CPU IDs."""

    def setUp(self) -> None:
        """Prepare isolated CPU affinity fixtures for each test."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.nodes = {0: frozenset(range(8)), 2: frozenset(range(8, 16))}
        for cpu in range(16):
            cache = self.root / f"cpu/cpu{cpu}/cache/index2"
            cache.mkdir(parents=True)
            (cache / "level").write_text("3")
            first = cpu // 8 * 8 + cpu % 2
            (cache / "shared_cpu_list").write_text(",".join(map(str, range(first, first + 8, 2))))
        for target, attr, value in ((planner, "discover_nodes", self.nodes), (os, "sched_getaffinity", set(range(16)))):
            mock = patch.object(target, attr, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        self.env = {"LOCAL_WORLD_SIZE": "4", "ASCEND_RT_VISIBLE_DEVICES": "3,1,0,2",
                    "HP_CPU_AFFINITY_MAP": '{"0":"0-7","1":"8-15","2":"0-7","3":"8-15"}'}

    def _plans(self):
        return [planner.plan_worker(dict(self.env, LOCAL_RANK=str(i)), self.root) for i in range(4)]

    def test_device_reorder_and_l3_alignment(self):
        """Feature: Host affinity.
        Description: Reorder logical devices on a noncontiguous L3 topology.
        Expectation: Keep device locality and complete cache groups.
        """
        plans = self._plans()
        self.assertEqual([p.device for p in plans], [3, 1, 0, 2])
        self.assertEqual([p.node for p in plans], [2, 2, 0, 0])
        self.assertEqual([p.cpus for p in plans],
                         [{8, 10, 12, 14}, {9, 11, 13, 15}, {0, 2, 4, 6}, {1, 3, 5, 7}])
        for plan in plans:
            self.assertEqual(plan.groups, (plan.cpus,))

    def _layouts(self, mode):
        return [planner.plan_worker(dict(self.env, LOCAL_RANK=str(i)), self.root, mode=mode).cpus
                for i in range(int(self.env["LOCAL_WORLD_SIZE"]))]

    def test_node_and_socket_sharing(self):
        """Feature: Host affinity.
        Description: Share cores across two nodes on one or two sockets.
        Expectation: Respect reservations and reject ambiguous packages.
        """
        self.env["HP_CPU_AFFINITY_RESERVED"] = "0,15"
        self.assertEqual(self._layouts("node"), [set(range(8, 15))] * 2 + [set(range(1, 8))] * 2)
        with self.assertRaises(FileNotFoundError):
            self._layouts("socket")
        for cpu in range(16):
            path = self.root / f"cpu/cpu{cpu}/topology"
            path.mkdir()
            (path / "physical_package_id").write_text("3")
        self.assertEqual(self._layouts("socket"), [set(range(1, 15))] * 4)
        for cpu in range(8):
            (self.root / f"cpu/cpu{cpu}/topology/physical_package_id").write_text("5")
        self.assertEqual(self._layouts("socket"), self._layouts("node"))
        (self.root / "cpu/cpu0/topology/physical_package_id").write_text("-1")
        with self.assertRaisesRegex(ValueError, "package"):
            self._layouts("socket")

    def test_core_complex_wraps_without_splitting_l3(self):
        """Feature: Host affinity.
        Description: Assign four ranks to two cache groups.
        Expectation: Cycle through available groups and reject missing L3 data.
        """
        self.env["HP_CPU_AFFINITY_MAP"] = '{"0":"0-7","1":"0-7","2":"0-7","3":"0-7"}'
        self.env["HP_CPU_AFFINITY_RESERVED"] = "0"
        self.assertEqual(self._layouts("core-complex"), [{1, 3, 5, 7}, {2, 4, 6}] * 2)
        (self.root / "cpu/cpu1/cache/index2/level").write_text("2")
        with self.assertRaisesRegex(ValueError, "L3"):
            self._layouts("core-complex")

    def test_shared_modes_respect_launcher_mask(self):
        """Feature: Host affinity.
        Description: Restrict the inherited CPU mask.
        Expectation: Use the intersection or reject an empty pool.
        """
        os.sched_getaffinity.return_value = {8, 9}
        self.assertEqual(planner.plan_worker(dict(self.env, LOCAL_RANK="0"), self.root, mode="node").cpus, {8, 9})
        with self.assertRaisesRegex(ValueError, "No available"):
            planner.plan_worker(dict(self.env, LOCAL_RANK="2"), self.root, mode="node")

    def test_reservations_and_remainder(self):
        """Feature: Host affinity.
        Description: Reserve CPUs in two device domains.
        Expectation: Distribute all remaining cores exactly once.
        """
        self.env["HP_CPU_AFFINITY_RESERVED"] = "2,11"
        plans = self._plans()
        self.assertEqual([len(p.cpus) for p in plans], [4, 3, 4, 3])
        for plan in plans:
            self.assertEqual(plan.launch_cpus, set(range(16)) - {2, 11})
        self.assertEqual(set().union(*(p.cpus for p in plans)), set(range(16)) - {2, 11})

    def test_smt_siblings_never_split(self):
        """Feature: Host affinity.
        Description: Remove one SMT sibling from the eligible set.
        Expectation: Keep available siblings together.
        """
        for cpu in range(8):
            path = self.root / f"cpu/cpu{cpu}/topology"
            path.mkdir()
            (path / "thread_siblings_list").write_text(f"{cpu % 4},{cpu % 4 + 4}")
        self.env["HP_CPU_AFFINITY_RESERVED"] = "6"
        plans = self._plans()
        for cpu in range(4):
            if cpu != 2:
                self.assertEqual(cpu in plans[2].cpus, cpu + 4 in plans[2].cpus)
        self.assertNotIn(6, plans[2].cpus | plans[3].cpus)

    @patch.object(planner, "peer_masks", return_value=[
        frozenset({8, 9, 10}), frozenset(range(11, 16)), frozenset(range(8)), frozenset(range(8))
    ])
    def test_existing_worker_mask(self, _peers):
        with patch.object(os, "sched_getaffinity", side_effect=lambda pid: (
            {8, 9, 10} if pid == os.getpid() else set(range(16))
        )):
            plan = planner.plan_worker(dict(self.env, LOCAL_RANK="0"), self.root)
        self.assertEqual(plan.cpus, {8, 9, 10})
        self.assertEqual(plan.groups, ({8, 10}, {9}))

    @patch.object(planner, "resolve_domains", side_effect=UnknownDeviceLocality("unknown"))
    def test_unknown_device_does_not_guess(self, _resolve):
        """Feature: Host affinity.
        Description: Remove the device mapping.
        Expectation: Propagate unknown locality to initialization.
        """
        with self.assertRaises(UnknownDeviceLocality):
            self._plans()

    @patch.object(planner, "resolve_domains", side_effect=UnknownDeviceLocality("unknown"))
    def test_missing_locality_preserves_launch_mask(self, _resolve):
        """Feature: Host affinity.
        Description: Start automatic placement without reliable topology.
        Expectation: Warn and preserve the inherited CPU mask.
        """
        env = dict(self.env, LOCAL_RANK="0", HP_AFFINITY_CONF="cpu")
        with patch.dict(os.environ, env, clear=True), patch.object(os, "sched_setaffinity") as bind, self.assertLogs(
            initialization.__name__, "WARNING"
        ):
            self.assertIsNone(initialization.initialize_affinity("exclusive"))
            bind.assert_not_called()

    def test_bad_map_and_insufficient_cpus(self):
        """Feature: Host affinity.
        Description: Use insufficient capacity and overlapping device domains.
        Expectation: Reject both plans.
        """
        self.env["HP_CPU_AFFINITY_RESERVED"] = "8-14"
        with self.assertRaisesRegex(ValueError, "Fewer"):
            self._plans()
        self.env["HP_CPU_AFFINITY_MAP"] = '{"0":"0-7","1":"10-15","2":"0-7","3":"8-15"}'
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self._plans()


class StartupTest(unittest.TestCase):
    """Check ownership of startup on all supported native settings."""

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu:socket", CPU_AFFINITY_CONF="0")
    @patch.object(initialization, "NativeCpuAffinityRepair")
    @patch.object(initialization, "plan_worker")
    def test_socket_audits_each_step(self, plan, controller):
        """Feature: Host affinity.
        Description: Run two optimizer steps on a socket pool.
        Expectation: Initialize and restore once and audit both steps.
        """
        session = initialization.initialize_affinity("socket")
        plan.assert_called_once_with(os.environ, mode="socket")
        controller.return_value.apply_plan.assert_called_once_with(plan.return_value)
        hook = callback.CpuAffinityCallback(SimpleNamespace(mesh=None, _cpu_session=session), mode="socket")
        hook.on_train_begin(None)
        hook.on_step_end(None)
        hook.on_step_end(None)
        self.assertEqual(controller.return_value.step.call_count, 2)
        hook.on_train_end(None)
        controller.return_value.close.assert_called_once_with()

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu:node", CPU_AFFINITY_CONF="1")
    def test_native_cannot_supply_shared_pool(self):
        """Feature: Host affinity.
        Description: Combine shared pools with native binding.
        Expectation: Reject conflicting placement owners.
        """
        for mode in ("node", "socket", "core-complex"):
            with self.assertRaisesRegex(ValueError, "CPU_AFFINITY_CONF"):
                initialization.initialize_affinity(mode)

    @patch.dict(os.environ, {"HP_AFFINITY_CONF": "cpu:node"}, clear=True)
    def test_native_mode_selection(self):
        """Feature: Host affinity.
        Description: Vary the native binding mode.
        Expectation: Only unbound workers start autonomous placement.
        """
        for value in (None, "0", "1", "1,npu0:0-3", "2", "2,force:1"):
            if value is not None:
                os.environ["CPU_AFFINITY_CONF"] = value
            for mode in ("exclusive", "node", "socket", "core-complex"):
                self.assertEqual(initialization.autonomous(mode), value in (None, "0"))
            self.assertFalse(initialization.autonomous("repair"))
            self.assertFalse(initialization.autonomous(None))

    @patch.dict(os.environ, {"HP_AFFINITY_CONF": "cpu"}, clear=True)
    @patch.object(base, "setup_logging")
    @patch.object(base, "get_device_type", return_value="npu")
    @patch.object(base, "configure_timers")
    @patch.object(base, "MonitorSession")
    def test_precedes_device_and_distributed_setup(self, *_mocks):
        """Feature: Host affinity.
        Description: Interrupt the Trainer at distributed setup.
        Expectation: Plan exclusive CPUs before device initialization.
        """
        training = SimpleNamespace(backend="nccl", validate_gc=Mock())
        config = SimpleNamespace(monitor=SimpleNamespace(enabled=False), training=training)
        trainer = SimpleNamespace(config=config)
        calls = []
        with patch.object(base, "initialize_affinity", side_effect=calls.append), patch.object(
            base, "initialize_distributed", side_effect=RuntimeError("stop before device initialization")
        ):
            with self.assertRaisesRegex(RuntimeError, "stop before device"):
                base.BaseTrainer._setup(trainer)
        self.assertEqual(calls, ["exclusive"])

    def test_constructor_failure_restores_session(self):
        """Feature: Host affinity.
        Description: Fail after constructing the CPU session.
        Expectation: Restore the session on construction failure.
        """
        session = Mock()
        trainer = SimpleNamespace()

        def _fail():
            trainer._cpu_session = session
            raise RuntimeError("setup failed")

        trainer._initialize_trainer = _fail
        with self.assertRaisesRegex(RuntimeError, "setup failed"):
            base.BaseTrainer.__init__(trainer, SimpleNamespace())
        session.close.assert_called_once_with()
