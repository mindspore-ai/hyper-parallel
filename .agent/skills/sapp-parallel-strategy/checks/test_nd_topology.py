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
"""Verify that A3 node sizes reach the actual ND search and its worker recipes."""

import csv
from pathlib import Path
import shutil
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

import ask
import nd_entry
import plan

from hyper_parallel.auto_parallel.config_adapter import _search_runner
from hyper_parallel.auto_parallel.config_adapter._normalized_config import NormalizedConfig
from hyper_parallel.auto_parallel.sapp_nd.nd import _pool, dimensions as Dim, parallelize
from hyper_parallel.auto_parallel.sapp_nd.nd.common import hardware as Hard



ROOT = Path(__file__).resolve().parents[4]


class TestA3NodeTopology(unittest.TestCase):
    """Keep physical cards separate from the logical die count used by ND."""

    def setUp(self) -> None:
        """Keep search inputs and generated rankings isolated per test."""
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.doc = {
            "model": {"name": "llama", "config_overrides": {
                "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
                "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
                "torch_dtype": "bfloat16",
            }},
            "training": {"global_batch_size": 16, "micro_batch_size": 1},
            "dataset": {"data_config": {"seq_length": 64}},
            "context": {"device_num": 16},
            "activation_checkpoint": {"mode": "off"},
        }

    def test_machine_changes_node_partition_without_mutating_registry(self) -> None:
        """Sixteen dies span two 8-die nodes or one 16-die node."""
        for per_node, tp_levels in ((8, [8, 2, 1]), (16, [16, 1, 1])):
            with self.subTest(per_node=per_node):
                machine = nd_entry.make_machine(16, "A3", dies_per_node=per_node)
                self.assertEqual(machine.number // machine.device.intra_node_num(), 16 // per_node)
                self.assertEqual(machine.device.level_assign(tp=16)[Dim.TP], tp_levels)
                self.assertEqual(machine.device.level_bandwidth, Hard.Device_A3.level_bandwidth)
        self.assertEqual(Hard.Device_A3.intra_node_num(), 16)
        self.assertIs(Hard.Machine(16, "A3").device, Hard.Device_A3)

    def test_invalid_node_sizes_are_rejected(self) -> None:
        """Refuse absent A3 topology and invalid or contradictory node sizes."""
        for value in (0, -1, True, 8.0, "8"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                nd_entry.make_machine(16, "A3", dies_per_node=value)
        cluster = ask.cluster_record("a3_64", {}, None)
        for value in (None, 0, True, 16):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ask._command(self.doc, self.folder, ["off"], dict(cluster, dies_per_node=value))

    def test_search_config_and_cli_override_reach_machine(self) -> None:
        """The config path applies the same logical node size as the CLI path."""
        for per_node in (8, 16):
            config = NormalizedConfig(cluster_spec={"num_nodes": 16 // per_node,
                                                    "cards_per_node": per_node, "device_type": "A3"})
            original = Hard.Machine
            with nd_entry.topology_scope(per_node):
                machine = _search_runner._build_machine(config)
            self.assertIs(Hard.Machine, original)
            self.assertEqual(machine.number, 16)
            self.assertEqual(machine.device.intra_node_num(), per_node)

    def test_scope_restores_constructors_after_failure(self) -> None:
        """A failed standalone search cannot leak constructor bindings."""
        original_machine, original_workers = Hard.Machine, _pool.Workers
        with self.assertRaisesRegex(RuntimeError, "search failed"):
            with nd_entry.topology_scope(8):
                raise RuntimeError("search failed")
        self.assertIs(Hard.Machine, original_machine)
        self.assertIs(_pool.Workers, original_workers)

    def test_search_config_rejects_conflicting_node_size(self) -> None:
        """The YAML node count and the machine's topology must agree."""
        cluster = dict(ask.cluster_record("a3_64", {}, "58GB"), memory_limit_gib=58)
        config = plan.search_config(self.folder, self.doc,
                                    {"OP": 16, "EP": 1, "CP": 1, "TP": 1, "PP": 1}, cluster, {})
        (self.folder / "run.yaml").write_text(yaml.safe_dump(self.doc), encoding="utf-8")
        source = self.folder / "search.yaml"
        source.write_text(yaml.safe_dump(config), encoding="utf-8")
        nd_entry.validate_search_config(["-s", str(source)], 8)
        with self.assertRaisesRegex(ValueError, "cards_per_node"):
            nd_entry.validate_search_config(["-s", str(source)], 16)

    def test_worker_recipe_preserves_topology(self) -> None:
        """Worker reconstruction does not restore the default 16-die topology."""
        recipe = {
            "devices": 16, "device_type": "A3",
            "strict": False, "verbosity": 0, "output_dir": str(self.folder),
            "framework": "hyper_v2", "yaml_config": "unused.yaml", "max_mem": None,
            "global_batch_size": 16, "dimensions": None, "swap_os": False,
            "mppb": False, "model": None, "mem_for_ppb": "0GB",
        }
        with patch.object(nd_entry, "_WORKERS") as workers:
            nd_entry.topology_workers(2, recipe, dies_per_node=8)
        serialized_recipe = pickle.loads(pickle.dumps(workers.call_args.args[1]))
        self.assertEqual(recipe["device_type"], "A3")
        self.assertIsInstance(serialized_recipe["device_type"], Hard.Type)
        with patch.object(parallelize, "Parallelize") as constructor:
            _pool.build_runner(serialized_recipe)
        machine = constructor.call_args.args[2]
        self.assertEqual(machine.device.intra_node_num(), 8)
        self.assertEqual(machine.device.level_assign(tp=16)[Dim.TP], [8, 2, 1])

    def test_skill_commands_run_real_nd_search_for_both_a3_specs(self) -> None:
        """Run actual CPU searches and confirm topology reaches ranked estimates."""
        rankings = {}
        for cluster, per_node in (("a3_64", 8), ("a3_384", 16)):
            for jobs in (1, 2):
                run = self.folder / f"{cluster}-{jobs}"
                run.mkdir()
                (run / "run.yaml").write_text(yaml.safe_dump(self.doc), encoding="utf-8")
                command = ask._command(self.doc, run, ["off"], ask.cluster_record(cluster, {}, "58GB"))
                command += ["-j", str(jobs)]
                result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False, timeout=180)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                self.assertIn(f"{per_node} dies per node", result.stdout + result.stderr)
                with (run / "nd_rank.csv").open(encoding="utf-8", newline="") as handle:
                    rankings[(cluster, jobs)] = list(csv.DictReader(handle))
                self.assertTrue(rankings[(cluster, jobs)])
            self.assertEqual(rankings[(cluster, 1)], rankings[(cluster, 2)])
        self.assertNotEqual(rankings[("a3_64", 1)], rankings[("a3_384", 1)])

    def test_planner_runs_unmodified_search_config_entry(self) -> None:
        """Both node sizes produce a resolved plan through the upstream YAML path."""
        for cluster_name, per_node in (("a3_64", 8), ("a3_384", 16)):
            run = self.folder / cluster_name
            run.mkdir()
            (run / "run.yaml").write_text(yaml.safe_dump(self.doc), encoding="utf-8")
            cluster = dict(ask.cluster_record(cluster_name, {}, None), memory_limit_gib=58)
            config = plan.search_config(run, self.doc,
                                        {"OP": 16, "EP": 1, "CP": 1, "TP": 1, "PP": 1}, cluster, {})
            (run / "search.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            result = subprocess.run(plan._command(run, self.doc, cluster), cwd=ROOT,
                                    capture_output=True, text=True, check=False, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertIn(f"{per_node} dies per node", result.stdout + result.stderr)
            self.assertTrue((run / "nd_out/resolved.yaml").is_file())

    def test_default_topology_matches_native_nd(self) -> None:
        """The adapter preserves every native ranking field at the registered node size."""
        results = []
        for adapted in (False, True):
            run = self.folder / str(adapted)
            run.mkdir()
            (run / "run.yaml").write_text(yaml.safe_dump(self.doc), encoding="utf-8")
            command = ask._command(self.doc, run, ["off"], ask.cluster_record("a3_384", {}, "58GB"))
            if not adapted:
                command = [sys.executable, "-m", nd_entry.ND_MODULE, *command[command.index("--") + 1:]]
            result = subprocess.run([*command, "-j", "1"], cwd=ROOT,
                                    capture_output=True, text=True, check=False, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            with (run / "nd_rank.csv").open(encoding="utf-8", newline="") as handle:
                results.append(list(csv.DictReader(handle)))
        self.assertTrue(results[0])
        self.assertEqual(results[0], results[1])
