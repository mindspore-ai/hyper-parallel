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
"""Exercise the bridge from a single-device AutoModels recipe to a distributed job."""

import os
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import yaml

from hyper_parallel.auto_parallel.config_adapter import NoFeasibleStrategyError, build_hp_yaml_config
from hyper_parallel.auto_parallel.parallelize import GenerationError, parallelize
from hyper_parallel.auto_parallel.parallelize.cli import main
from hyper_parallel.auto_parallel.parallelize.search import build_cluster
from hyper_parallel.trainer.config.parser import load_training_config


EXAMPLE = Path(__file__).with_name("qwen2_5_7b_single.yaml")
SEARCH = "hyper_parallel.auto_parallel.parallelize.search.search_strategies"


def _layout(**changes):
    """Return a valid eight-device search result with optional overrides."""
    return {
        "dp": 4, "tp": 2, "pp": 1, "cp": 1, "ep": 1, "dp_shard": 4, "dp_replicate": 1,
        "micro_batch_num": 2, "memory_estimate_mb": 1024, "score": 1.0, "activation_checkpoint": "off",
        **changes,
    }


class ParallelizeTest(unittest.TestCase):
    """Use the public Qwen example without downloading a checkpoint."""

    def setUp(self) -> None:
        resources = ExitStack()
        self.addCleanup(resources.close)
        directory = resources.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "train.yaml"
        self.output = self.path.parent / "parallel_8cards"
        self.recipe = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
        # Exercise the inline dimensions even on hosts with a cached HF checkpoint.
        offline = patch("hyper_parallel.auto_parallel._hf_model_spec._get_hf_config", side_effect=OSError("offline"))
        resources.enter_context(offline)

    def _run(self, *responses, cards=8):
        """Mock only the search result and read the YAML written by the public API."""
        self.path.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
        with patch(SEARCH, side_effect=responses) as search:
            result = parallelize(
                str(self.path), cards, out_dir=str(self.output), device="A2", device_memory_gb=64, census=False,
            )
        data = yaml.safe_load((self.output / "train_parallel.yaml").read_text(encoding="utf-8"))
        return result, data, search

    def test_cli_runs_real_search_offline(self):
        original = EXAMPLE.read_bytes()
        self.path.write_bytes(original)
        status = main(["--yaml", str(self.path), "--cards", "8", "--device", "A2", "--device-memory-gb", "64",
                       "--no-census"])
        self.assertEqual(status, 0, f"expected CLI exit code 0, got {status}")
        self.assertEqual(self.path.read_bytes(), original, f"input changed at {self.path}")
        files = {p.name for p in self.output.iterdir()}
        expected = {"train_parallel.yaml", "launch.sh", "report.md"}
        self.assertEqual(files, expected, f"expected {expected}, got {files}")
        path = self.output / "train_parallel.yaml"
        load_training_config(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in ("model", "dataset", "dataloader", "optimizer", "lr_scheduler", "training"):
            self.assertEqual(data[key], self.recipe[key], f"{key}: expected {self.recipe[key]}, got {data[key]}")
        accel = data["accelerator"]
        width = accel["tp_size"] * accel["pp_size"] * accel["cp_size"]
        self.assertEqual(8 % width, 0, f"expected a layout dividing eight devices, got {accel}")
        script = self.output / "launch.sh"
        self.assertTrue(os.access(script, os.X_OK), f"expected executable script at {script}")
        report = (self.output / "report.md").read_text(encoding="utf-8")
        self.assertIn("## Strategy", report, f"missing strategy in {report}")

    def test_search_receives_workload_and_budget(self):
        _, _, search = self._run(_layout())
        config = search.call_args.args[0]
        self.assertEqual(config.model_spec["arch"], "qwen", f"expected qwen, got {config.model_spec['arch']}")
        self.assertEqual(config.search_space, {}, f"unexpected fixed degrees {config.search_space}")
        expected = {"global_batch_size": 8, "memory_limit_gb": 54}
        self.assertEqual(config.constraint, expected, f"expected {expected}, got {config.constraint}")
        for key, value in (("hidden_size", 3584), ("max_position_embeddings", 2048), ("local_batch_size", 1)):
            self.assertEqual(config.model_spec[key], value, f"{key}: expected {value}, got {config.model_spec[key]}")
        self.assertEqual(config.cluster_spec["cards_per_node"], 8, f"expected eight devices in {config.cluster_spec}")

    def test_reoptimizes_existing_layout_in_place(self):
        self.output.mkdir()
        path = self.output / "train_parallel.yaml"
        self.recipe["accelerator"].update(tp_size=4, pp_size=2, sequence_parallel=False, vp_size=2)
        self.recipe["pipeline"] = {"schedule": "interleaved_1f1b", "split_points": [14]}
        self.recipe["fsdp_config"].update(edp_shard_size=4, vdp_shard_size=2)
        self.recipe["activation_checkpoint"] = {"mode": "full", "full": {"recompute_layer": [1]}}
        path.write_text(yaml.safe_dump(self.recipe), encoding="utf-8")
        with patch(SEARCH, return_value=_layout()) as search:
            parallelize(str(path), 8, out_dir=str(self.output), census=False)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = search.call_args.args[0]
        self.assertEqual(config.search_space, {}, f"old layout pinned degrees in {config.search_space}")
        accel = data["accelerator"]
        self.assertEqual((accel["tp_size"], accel["pp_size"], accel["vp_size"]), (2, 1, 1), f"got {accel}")
        self.assertTrue(accel["sequence_parallel"], f"expected SP with TP2 in {accel}")
        self.assertEqual(config.run["accelerator"]["sequence_parallel"], accel["sequence_parallel"],
                         f"SP mismatch between {config.run['accelerator']} and {accel}")
        self.assertNotIn("pipeline", data, f"old pipeline survived in {data.get('pipeline')}")
        self.assertEqual(data["activation_checkpoint"], {"mode": "off"}, f"got {data['activation_checkpoint']}")
        for key in ("vdp_shard_size", "edp_shard_size"):
            self.assertEqual(data["fsdp_config"][key], 1, f"expected {key}=1 in {data['fsdp_config']}")

    def test_census_failure_survives_as_warning_after_successful_retry(self):
        def build(raw):
            if raw.get("context", {}).get("census"):
                raise ValueError("unsupported census")
            return build_hp_yaml_config(raw)

        with patch("hyper_parallel.auto_parallel.parallelize.search.build_hp_yaml_config", side_effect=build), \
                patch(SEARCH, return_value=_layout()):
            result = parallelize(str(EXAMPLE), 8, out_dir=str(self.output), census=True)
        warnings = [item.message for item in result.diagnostics if item.field == "context.census"]
        self.assertEqual(len(warnings), 1, f"expected one census warning, got {warnings}")
        self.assertIn("unsupported census", warnings[0], f"missing original cause in {warnings}")

    def test_configuration_error_does_not_trigger_fsdp_fallback(self):
        with self.assertRaisesRegex(GenerationError, "invalid model"):
            self._run(ValueError("invalid model"), _layout())

    def test_writes_parallel_degrees_and_checkpoint_layers(self):
        _, data, _ = self._run(_layout(pp=2, dp=2, dp_shard=2, micro_batch_num=4,
                                       activation_checkpoint="full", activation_checkpoint_layers=[0, 1]))
        accel = data["accelerator"]
        expected = {"tp_size": 2, "pp_size": 2, "sequence_parallel": True}
        for key, value in expected.items():
            self.assertEqual(accel[key], value, f"{key}: expected {value}, got {accel[key]}")
        self.assertEqual(data["fsdp_config"]["dp_shard_size"], 2, f"expected shard 2 in {data['fsdp_config']}")
        checkpoint = data["activation_checkpoint"]
        self.assertEqual(checkpoint["full"]["recompute_layer"], [0, 1], f"expected layers 0 and 1 in {checkpoint}")
        self.assertNotIn("micro_batch_num", data["training"], f"trainer derives this count: {data['training']}")

    def test_expert_sharding_uses_the_searched_group(self):
        self.recipe["context"] = {"expert_shard": "group"}
        _, data, _ = self._run(_layout(ep=2, tp=1, cp=2))
        self.assertNotIn("context", data, f"search context leaked into {data.keys()}")
        for field in ("ep_size", "cp_size"):
            self.assertEqual(data["accelerator"][field], 2, f"expected {field}=2 in {data['accelerator']}")
        self.assertEqual(data["fsdp_config"]["edp_shard_size"], 4, f"expected group 4 in {data['fsdp_config']}")

    def test_load_balance_disables_pipeline_search(self):
        self.recipe["dataloader"]["load_balance"] = {"min_balance_gain": 0.1}
        _, _, search = self._run(_layout())
        space = search.call_args.args[0].search_space
        self.assertEqual(space["pipeline_parallel_degree"], [1], f"expected PP pinned to one in {space}")

    def test_sequence_retry_preserves_length(self):
        for length, first in ((513, _layout()), (514, _layout(tp=1, cp=2))):
            with self.subTest(length=length):
                self.recipe["dataset"]["data_config"]["max_seq_len"] = length
                _, data, search = self._run(first, _layout(tp=1, dp=8, dp_shard=8, micro_batch_num=1))
                expected = {"tensor_parallel_degree": [1], "context_parallel_degree": [1]}
                actual = search.call_args.args[0].search_space
                self.assertEqual(actual, expected, f"expected {expected}, got {actual}")
                actual = data["dataset"]["data_config"]["max_seq_len"]
                self.assertEqual(actual, length, f"expected {length} tokens, got {actual}")

    def test_fsdp_fallback_reduces_micro_batch_only_if_needed(self):
        for size, failures, stage in ((1, 1, "fsdp"), (2, 2, "fsdp_mbs1")):
            with self.subTest(size=size):
                self.recipe["training"]["micro_batch_size"] = size
                errors = [NoFeasibleStrategyError("over budget") for _ in range(failures)]
                result, data, search = self._run(*errors, _layout(tp=1, dp=8, dp_shard=8, micro_batch_num=1))
                self.assertEqual(result.strategy.level, stage, f"expected {stage}, got {result.strategy.level}")
                space = search.call_args.args[0].search_space
                self.assertEqual(space["data_parallel_shard_degree"], [8], f"expected full sharding in {space}")
                self.assertEqual(data["training"]["micro_batch_size"], 1, f"expected batch 1 in {data['training']}")

    def test_invalid_inputs_stop_before_search(self):
        for section, field in (("training", "global_batch_size"), ("dataset", "data_config")):
            with self.subTest(field=field):
                with patch.dict(self.recipe[section]):
                    del self.recipe[section][field]
                    with self.assertRaisesRegex(GenerationError, field):
                        self._run()

    def test_rejected_strategy_writes_nothing(self):
        for strategy in (_layout(dp_shard=3), _layout(pp=3), _layout(micro_batch_num=3)):
            with self.subTest(strategy=strategy):
                with self.assertRaises(GenerationError):
                    self._run(strategy)
                self.assertFalse(self.output.exists(), f"unexpected output at {self.output}")

    def test_exhausted_search_reports_failure_without_output(self):
        with self.assertRaisesRegex(GenerationError, "over budget"):
            self._run(NoFeasibleStrategyError("no candidate"), NoFeasibleStrategyError("over budget"))
        self.assertFalse(self.output.exists(), f"unexpected output at {self.output}")

    def test_device_type_determines_node_count(self):
        for device, cards, expected in (("A2", 4, (1, 4)), ("A2", 16, (2, 8)), ("A3", 16, (1, 16))):
            with self.subTest(device=device, cards=cards):
                cluster, _ = build_cluster(cards, device=device)
                actual = (cluster.num_nodes, cluster.cards_per_node)
                self.assertEqual(actual, expected, f"expected {expected}, got {actual}")
        with self.assertRaisesRegex(GenerationError, "12 devices"):
            build_cluster(12, device="A2")

    def test_multi_node_launch_requires_master_address(self):
        self._run(_layout(pp=2), cards=16)
        script = self.output / "launch.sh"
        text = script.read_text(encoding="utf-8")
        for line in ("NNODES:-2", "NPROC_PER_NODE:-8", "NODE_RANK:?", "# Copyright Huawei Technologies Co., Ltd"):
            self.assertIn(line, text, f"missing {line} in {script}")
        completed = subprocess.run(
            ["/bin/bash", str(script)],
            env={"NODE_RANK": "1", "PATH": "/usr/bin:/bin", "PROJECT_ROOT": str(self.output)},
            check=False, capture_output=True, text=True, timeout=5,
        )
        self.assertNotEqual(completed.returncode, 0, f"expected launch failure, got {completed.returncode}")
        self.assertIn("MASTER_ADDR", completed.stderr, f"expected MASTER_ADDR diagnostic, got {completed.stderr}")
