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
"""Check unified policy selection and compatibility without accelerator hardware."""

import os
import sys
import unittest
from unittest.mock import patch

from hyper_parallel.components.host_affinity import __main__ as cli
from hyper_parallel.components.host_affinity.config import AffinityConfig, affinity_from_env


class AffinityConfigTest(unittest.TestCase):
    """Resolve explicit feature sets independently of any inherited switches."""

    def test_feature_combinations(self):
        legacy = {"HP_CPU_AFFINITY": "a5", "HP_CPU_PLACEMENT": "auto", "HP_MEMORY_AFFINITY": "local"}
        for value, cpu, memory in (
            ("", None, False),
            ("  ", None, False),
            ("cpu", "repair_numa", False),
            ("cpu:l3", "repair_l3", False),
            ("memory, cpu:l3, cpu:l3", "repair_l3", True),
            ("memory", None, True),
            ("cpu,memory", "repair_numa", True),
            (" memory ,cpu, memory ", "repair_numa", True),
        ):
            with self.subTest(value=value):
                config = affinity_from_env({**legacy, "HP_AFFINITY_CONF": value})
                self.assertEqual(config, AffinityConfig(cpu, memory))

    def test_conflicting_cpu_scopes(self):
        with self.assertRaisesRegex(ValueError, "Conflicting HP_AFFINITY_CONF"):
            affinity_from_env({"HP_AFFINITY_CONF": "cpu,memory,cpu:l3"})

    @patch.object(cli.Path, "read_bytes", return_value=b"CPU_AFFINITY_CONF=1")
    @patch.object(cli, "NativeCpuAffinityRepair")
    def test_l3_dry_run(self, controller, _read):
        args = ["affinity", "--pid", str(os.getpid()), "--repair-l3", "--dry-run"]
        controller.return_value.inspect_ranges.return_value = (frozenset({4, 5}), frozenset({6, 7}))
        with patch.object(sys, "argv", args), patch("builtins.print") as output:
            cli.main()
        self.assertIn("L3 rank slices=[[4, 5], [6, 7]]", output.call_args.args[0])
        controller.assert_called_once_with(os.getpid(), active_only=False, numa=False, l3=True)
        controller.return_value.step.assert_not_called()

    def test_legacy_fallback(self):
        self.assertEqual(affinity_from_env({}), AffinityConfig(None, False))
        env = {"HP_CPU_PLACEMENT": "repair_numa", "HP_MEMORY_AFFINITY": "local"}
        self.assertEqual(affinity_from_env(env), AffinityConfig("repair_numa", True))
        env["HP_CPU_AFFINITY"] = "repair_active"
        self.assertEqual(affinity_from_env(env), AffinityConfig("repair_active", True))

    def test_removed_modes_do_not_enable_cpu_binding(self):
        for key in ("HP_CPU_AFFINITY", "HP_CPU_PLACEMENT"):
            for mode in ("auto", "a5"):
                with self.subTest(key=key, mode=mode):
                    env = {key: mode, "HP_MEMORY_AFFINITY": "local"}
                    self.assertEqual(affinity_from_env(env), AffinityConfig(None, True))

    def test_removed_cli_modes(self):
        for option in ("--auto", "--a5", "--training", "--hot", "--background", "--all-children"):
            args = ["affinity", "--pid", str(os.getpid()), "--repair-numa", option]
            with self.subTest(option=option), patch.object(sys, "argv", args), patch("sys.stderr") as stderr:
                with self.assertRaises(SystemExit):
                    cli.main()
                self.assertIn("unrecognized arguments", str(stderr.write.call_args_list))

    def test_invalid_feature_lists(self):
        for value in ("CPU", "off", "all", "cpu:numa", ",", "cpu,", ",memory", "cpu, ,memory", "memory,typo"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "HP_AFFINITY_CONF"):
                affinity_from_env({"HP_AFFINITY_CONF": value})

    @patch.dict(os.environ, HP_AFFINITY_CONF="memory")
    @patch.object(cli.Path, "read_bytes", return_value=b"CPU_AFFINITY_CONF=1\0HP_AFFINITY_CONF=cpu,memory\0")
    def test_external_controller_checks_worker_environment(self, _read):
        args = ["affinity", "--pid", str(os.getpid()), "--repair-numa"]
        with patch.object(sys, "argv", args), patch("sys.stderr") as stderr, self.assertRaises(SystemExit):
            cli.main()
        self.assertIn("already configured", str(stderr.write.call_args_list))
