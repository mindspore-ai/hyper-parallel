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
"""Dry-run runner contract (no torch required for the cases below).

The runner makes decisions a real run never makes: it refuses a launch with
peers, adopts the simulated identity, and scopes the checkpoint directory.
These cases pin all three without building a trainer.
"""

import os
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from hyper_parallel.tools.dryrun.runner import (
    _scope_checkpoint_dir,
    run_dry_run,
)

_SAVED_ENV_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK")


def _config(dry_run, checkpoint_dir=None):
    return SimpleNamespace(
        dry_run=dry_run,
        checkpoint=SimpleNamespace(checkpoint_dir=checkpoint_dir),
    )


class _EnvMixin:
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _run(cfg, calls):
    """Run the runner against a trainer stub, recording what it did."""
    module = ModuleType("hyper_parallel.trainer.text_trainer")

    class _Trainer:
        def __init__(self, config):
            calls.append("init")

        def train(self):
            calls.append("train")

    module.TextTrainer = _Trainer
    with patch.dict(
        sys.modules, {"hyper_parallel.trainer.text_trainer": module}
    ), patch("hyper_parallel.tools.dryrun.runner._start_codegen_sidecar"), patch(
        "hyper_parallel.tools.dryrun.runner.dry_run_patches", nullcontext
    ):
        run_dry_run(cfg)


class TestCheckpointDirScoping(unittest.TestCase):
    def test_appends_the_rank_once(self):
        config = _config(SimpleNamespace(rank_id=3), checkpoint_dir="/out/ckpt")
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3"))
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3"))

    def test_leaves_empty_and_missing_values_alone(self):
        config = _config(SimpleNamespace(rank_id=3))
        _scope_checkpoint_dir(config, 3)
        self.assertIsNone(config.checkpoint.checkpoint_dir)
        _scope_checkpoint_dir(SimpleNamespace(dry_run=SimpleNamespace(rank_id=3)), 3)

    def test_scoping_is_applied_in_place(self):
        # The trainer reads the attribute later; returning a new path without
        # mutating the config would scope nothing.
        config = _config(SimpleNamespace(rank_id=2), checkpoint_dir="/out/ckpt")
        _scope_checkpoint_dir(config, 2)
        self.assertTrue(config.checkpoint.checkpoint_dir.endswith("rank_2"))


class TestMultiProcessLaunchRefused(_EnvMixin, unittest.TestCase):
    """A simulation builds the whole world in one process; peers have no role."""

    def test_a_launch_with_peers_is_refused(self):
        # Left alone, every process would adopt the same simulated rank and run
        # the same step: N identical copies on N devices, writing the same
        # rank-scoped checkpoint files.
        os.environ["RANK"] = "5"
        os.environ["WORLD_SIZE"] = "8"
        with self.assertRaises(ValueError) as ctx:
            run_dry_run(_config(SimpleNamespace(rank_id=3, world_size=8192)))
        self.assertIn("one process", str(ctx.exception))

    def test_an_unreadable_process_count_is_refused(self):
        # torchrun always writes an integer; a mangled value means the process
        # count is unknown, and guessing it would scope the world wrongly.
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "many"
        with self.assertRaises(ValueError) as ctx:
            run_dry_run(_config(SimpleNamespace(rank_id=0, world_size=1)))
        self.assertIn("WORLD_SIZE", str(ctx.exception))


class TestSingleProcessLaunch(_EnvMixin, unittest.TestCase):
    """A plain ``python -m ...`` launch has no launcher variables."""

    def test_the_declared_identity_is_adopted(self):
        os.environ.pop("RANK", None)
        os.environ.pop("WORLD_SIZE", None)
        os.environ.pop("LOCAL_RANK", None)
        calls = []
        config = _config(SimpleNamespace(rank_id=3, world_size=8192), "/out/ckpt")
        _run(config, calls)

        self.assertEqual(calls, ["init", "train"])
        # Written once, so every consumer of these variables in the tree sees
        # the rank being simulated rather than the physical process.
        self.assertEqual(os.environ["RANK"], "3")
        self.assertEqual(os.environ["WORLD_SIZE"], "8192")
        # One process, one card: the device index is 0 whatever rank is being
        # simulated, and it must exist -- torch's get_node_local_rank() raises
        # instead of defaulting when LOCAL_RANK is absent.
        self.assertEqual(os.environ["LOCAL_RANK"], "0")
        # Scoped by the simulated rank, not by the process index.
        self.assertTrue(config.checkpoint.checkpoint_dir.endswith("rank_3"))

    def test_the_device_index_is_replaced_not_inherited(self):
        # A stale LOCAL_RANK from whatever started this shell would point the
        # process at another card; one process owns one card, so it is 0 no
        # matter what the environment said.
        os.environ["LOCAL_RANK"] = "5"
        calls = []
        _run(_config(SimpleNamespace(rank_id=3, world_size=8192)), calls)
        self.assertEqual(os.environ["LOCAL_RANK"], "0")

    def test_a_single_process_launcher_is_accepted(self):
        # ``torchrun --nproc-per-node=1`` is one process too; its variables are
        # replaced by the simulated identity instead of being read.
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        calls = []
        config = _config(SimpleNamespace(rank_id=7, world_size=8))
        _run(config, calls)

        self.assertEqual(calls, ["init", "train"])
        self.assertEqual(os.environ["RANK"], "7")
        self.assertEqual(os.environ["WORLD_SIZE"], "8")

    def test_a_hand_written_world_is_not_a_process_count(self):
        # ``WORLD_SIZE=8192 python -m ...`` declares the world to simulate; no
        # launcher wrote it, so there is no process list to refuse. Reading it
        # as a process count would reject exactly the single-process launch the
        # declaration is for.
        os.environ.pop("RANK", None)
        os.environ["WORLD_SIZE"] = "8192"
        calls = []
        config = _config(SimpleNamespace(rank_id=3, world_size=8192))
        _run(config, calls)

        self.assertEqual(calls, ["init", "train"])
        self.assertEqual(os.environ["RANK"], "3")
        self.assertEqual(os.environ["WORLD_SIZE"], "8192")


if __name__ == "__main__":
    unittest.main()
