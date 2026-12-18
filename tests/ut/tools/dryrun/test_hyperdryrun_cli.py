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
"""Unit tests for the ``hyperdryrun`` launcher (issue #1843)."""

import os
import unittest
from unittest.mock import patch

from hyper_parallel.tools.dryrun.__main__ import (
    _parse_launcher_args,
    _resolve_world_size,
    _target_ranks,
)
from hyper_parallel.tools.dryrun.config import DryRunConfig
from hyper_parallel.tools.dryrun.runtime import DryRunRuntime


class TestLauncherArgs(unittest.TestCase):
    """torchrun-style options are split from training config tokens."""

    def test_splits_launcher_and_training(self):
        launcher, training = _parse_launcher_args(
            ["--nnodes=1024", "--nproc_per_node=8", "train.yaml", "--training.global_batch_size=2048"])
        self.assertEqual(launcher.nnodes, 1024)
        self.assertEqual(launcher.nproc_per_node, 8)
        self.assertEqual(training, ["train.yaml", "--training.global_batch_size=2048"])

    def test_ignores_rdzv_and_module(self):
        _, training = _parse_launcher_args(
            ["--rdzv_backend=c10d", "--rdzv_endpoint=localhost:29500",
             "--module", "hyper_parallel.tools.dryrun", "train.yaml"])
        self.assertEqual(training, ["train.yaml"])

    def test_nproc_dash_alias(self):
        launcher, _ = _parse_launcher_args(["--nproc-per-node=4", "t.yaml"])
        self.assertEqual(launcher.nproc_per_node, 4)


class TestWorldSize(unittest.TestCase):
    """Priority: CLI > YAML dry_run.world_size > env > 1."""

    @staticmethod
    def _launcher(**kw):
        tokens = [f"--{key}={value}" for key, value in kw.items()] + ["t.yaml"]
        return _parse_launcher_args(tokens)[0]

    def test_cli_world_size_wins(self):
        cfg = DryRunConfig(world_size=64)
        self.assertEqual(_resolve_world_size(self._launcher(world_size=8192), cfg), 8192)

    def test_nnodes_times_nproc(self):
        cfg = DryRunConfig(world_size=64)
        self.assertEqual(_resolve_world_size(self._launcher(nnodes=1024, nproc_per_node=8), cfg), 8192)

    def test_yaml_fallback(self):
        cfg = DryRunConfig(world_size=64)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_resolve_world_size(self._launcher(), cfg), 64)

    def test_env_fallback(self):
        cfg = DryRunConfig()
        with patch.dict(os.environ, {"WORLD_SIZE": "32"}, clear=True):
            self.assertEqual(_resolve_world_size(self._launcher(), cfg), 32)

    def test_default_one(self):
        cfg = DryRunConfig()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_resolve_world_size(self._launcher(), cfg), 1)


class TestTargetRanks(unittest.TestCase):
    """Only dry_run.ranks on the current node are launched."""

    def test_single_node_all_ranks(self):
        cfg = DryRunConfig(ranks=[0, 7])
        launcher = _parse_launcher_args(["t.yaml"])[0]
        self.assertEqual(_target_ranks(cfg, launcher, 8), [0, 7])

    def test_node_rank_slice(self):
        cfg = DryRunConfig(ranks=[0, 7, 8, 15])
        launcher = _parse_launcher_args(["--node_rank=1", "t.yaml"])[0]
        self.assertEqual(_target_ranks(cfg, launcher, 8), [8, 15])

    def test_node_rank_empty_slice(self):
        cfg = DryRunConfig(ranks=[0, 7])
        launcher = _parse_launcher_args(["--node_rank=1", "t.yaml"])[0]
        self.assertEqual(_target_ranks(cfg, launcher, 8), [])


class TestFromExplicit(unittest.TestCase):
    """Explicit identity injects torchrun env vars and validates ranges."""

    def test_injects_env(self):
        with patch.dict(os.environ, {}, clear=True):
            runtime = DryRunRuntime.from_explicit(7, 8192, 7)
            self.assertEqual(os.environ["RANK"], "7")
            self.assertEqual(os.environ["WORLD_SIZE"], "8192")
            self.assertEqual(os.environ["LOCAL_RANK"], "7")
            self.assertEqual((runtime.rank, runtime.world_size, runtime.local_rank), (7, 8192, 7))

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            DryRunRuntime.from_explicit(8, 8, 0)
        with self.assertRaises(ValueError):
            DryRunRuntime.from_explicit(0, 0, 0)
        with self.assertRaises(ValueError):
            DryRunRuntime.from_explicit(0, 8, -1)


class TestConfigWorldSize(unittest.TestCase):
    """dry_run.world_size YAML field validation."""

    def test_valid(self):
        DryRunConfig(world_size=8192).validate(world_size=8192)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            DryRunConfig(world_size=0).validate()
        with self.assertRaises(ValueError):
            DryRunConfig(world_size=True).validate()


if __name__ == "__main__":
    unittest.main()