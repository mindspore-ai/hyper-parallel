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
"""Configuration-level contract of the dry_run block (no torch required).

These cases pin the decisions that are cheapest to get wrong later: what the
block may contain, which identities are impossible, its defaults and how the
block interacts with ``training.backend``. They are deliberately torch-free so
they run on any machine.
"""

import os
import unittest

from hyper_parallel.trainer.config.dry_run import (
    DEFAULT_RANK_ID,
    DEFAULT_WORLD_SIZE,
    DryRunConfig,
    LEVEL_FAKE_COMM_REAL_COMPUTE,
)

import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDryRunConfigIdentity(unittest.TestCase):
    """The block names one rank of one world at one simulation level."""

    def test_defaults_are_level_one_rank_zero_world_eight(self):
        # An empty block (``dry_run: {}``) enables a level-1 simulation of
        # rank 0 in an 8-rank world without any other knob.
        config = DryRunConfig()
        self.assertEqual(config.level, LEVEL_FAKE_COMM_REAL_COMPUTE)
        self.assertEqual(config.rank_id, DEFAULT_RANK_ID)
        self.assertEqual(config.world_size, DEFAULT_WORLD_SIZE)
        self.assertEqual((config.level, config.rank_id, config.world_size), (1, 0, 8))

    def test_rank_can_be_pinned(self):
        self.assertEqual(DryRunConfig(rank_id=8095, world_size=8192).rank_id, 8095)

    def test_the_block_names_a_level_a_rank_and_a_world(self):
        from dataclasses import fields

        self.assertEqual(
            [f.name for f in fields(DryRunConfig)], ["level", "rank_id", "world_size"]
        )

    def test_rejects_an_explicit_none_rank(self):
        # ``--dry_run.rank_id=null`` must not silently fall back to the default.
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(rank_id=None)
        self.assertIn("dry_run.rank_id", str(ctx.exception))

    def test_rejects_a_rank_of_the_wrong_type(self):
        # ``--dry_run.rank_id="3"`` reaches the block as a string; a comparison
        # against zero would raise TypeError far from the recipe line.
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id="3")

    def test_rejects_negative_rank(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=-1)

    def test_rejects_rank_outside_the_world(self):
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(rank_id=8, world_size=8)
        self.assertIn("inside the simulated world", str(ctx.exception))


class TestDryRunLevel(unittest.TestCase):
    """Only level 1 (fake collectives + real compute) is implemented here."""

    def test_level_one_is_accepted(self):
        self.assertEqual(DryRunConfig(level=1).level, 1)

    def test_unsupported_level_is_rejected(self):
        for level in (0, 2, -1):
            with self.subTest(level=level):
                with self.assertRaises(ValueError) as ctx:
                    DryRunConfig(level=level)
                self.assertIn("dry_run.level", str(ctx.exception))

    def test_wrong_level_type_is_rejected(self):
        for level in ("1", None, True):
            with self.subTest(level=level):
                with self.assertRaises(ValueError):
                    DryRunConfig(level=level)


class TestDryRunWorld(unittest.TestCase):
    """The simulated world defaults to 8 and can be declared in the block."""

    def setUp(self):
        self._saved = os.environ.pop("WORLD_SIZE", None)

    def tearDown(self):
        if self._saved is not None:
            os.environ["WORLD_SIZE"] = self._saved

    def test_world_can_be_declared(self):
        self.assertEqual(DryRunConfig(rank_id=3, world_size=8192).world_size, 8192)

    def test_default_world_is_not_overridden_by_the_environment(self):
        # The block has a concrete default; unlike the old contract it does not
        # read the launcher's WORLD_SIZE, so a stale value cannot change the
        # simulated topology behind the recipe's back.
        os.environ["WORLD_SIZE"] = "4"
        self.assertEqual(DryRunConfig(rank_id=3).world_size, 8)

    def test_rejects_a_world_of_the_wrong_type(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=0, world_size="8192")

    def test_rejects_a_world_below_one(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=0, world_size=0)


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunBackendCoupling(unittest.TestCase):
    """The dry_run block selects the fake backend; real backends are upgraded."""

    def _config(self, backend, rank_id=0):
        from dataclasses import replace

        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend=backend),
        )
        return replace(
            base, dry_run=DryRunConfig(rank_id=rank_id)
        )

    def test_every_real_backend_is_upgraded(self):
        # A recipe names the backend its platform really uses - hccl on
        # Ascend, nccl on CUDA, gloo on CPU. None of them argues against the
        # simulation, so all of them are replaced: otherwise the same
        # one-argument launch would work on CUDA and fail on Ascend.
        for backend in ("nccl", "hccl", "gloo"):
            with self.subTest(backend=backend):
                self.assertEqual(self._config(backend).training.backend, "fake")

    def test_explicit_fake_backend_is_kept(self):
        self.assertEqual(self._config("fake").training.backend, "fake")

    def test_fake_backend_without_a_dry_run_block_is_rejected(self):
        # The fake backend exists to serve a dry run only. Set on its own, every
        # process of the launch would run on fake collectives while none of them
        # takes the dry-run path, so the two names for one mode could disagree.
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        with self.assertRaises(ValueError) as ctx:
            TrainerConfig(
                model=Target(lambda: None, target_path="test.model"),
                optimizer=OptimizerConfig(),
                training=TrainingConfig(backend="fake"),
            )
        self.assertIn("dry_run", str(ctx.exception))

    def test_absent_block_leaves_a_real_run_alone(self):
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        config = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="nccl"),
        )
        self.assertIsNone(config.dry_run)
        self.assertEqual(config.training.backend, "nccl")


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunRecipeRefusals(unittest.TestCase):
    """Settings needing peers a dry run does not have are refused by the recipe."""

    def _config(self, *, is_async=False, load_balance=None, restore_from=None, pp_size=1):
        from dataclasses import replace

        from hyper_parallel.components.checkpoint.config import CheckpointingConfig
        from hyper_parallel.trainer.config.data import DataLoaderConfig
        from hyper_parallel.trainer.config.dry_run import DryRunConfig
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.parallelism import AcceleratorConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="hccl"),
            accelerator=AcceleratorConfig(pp_size=pp_size),
            dataloader=DataLoaderConfig(
                target=Target(lambda: None, target_path="test.loader")
            ),
        )
        return replace(
            base,
            checkpoint=CheckpointingConfig(is_async=is_async, restore_from=restore_from),
            dataloader=replace(base.dataloader, load_balance=load_balance),
            dry_run=DryRunConfig(rank_id=0),
        )

    def test_async_save_is_refused(self):
        # The persist child waits for one plan file per rank and a dry run
        # writes only its own. Found here, before a model exists, rather than
        # at the first save an epoch later.
        with self.assertRaises(ValueError) as ctx:
            self._config(is_async=True)
        self.assertIn("checkpoint.is_async", str(ctx.exception))

    def test_collective_loading_is_refused(self):
        # Collective loading builds real Gloo/HCCL data-plane groups that wait
        # for peers. Refused rather than left to hang when the loader is built.
        with self.assertRaises(ValueError) as ctx:
            self._config(load_balance={"balance_window_size": 8})
        self.assertIn("dataloader.load_balance", str(ctx.exception))

    def test_restore_is_refused(self):
        # Loading matches read plans across every rank of the job; one process
        # cannot say what it would read back.
        with self.assertRaises(ValueError) as ctx:
            self._config(restore_from="LATEST")
        self.assertIn("checkpoint.restore_from", str(ctx.exception))

    def test_pipeline_parallelism_is_refused(self):
        # One fake process only stands for one pipeline stage.
        with self.assertRaises(ValueError) as ctx:
            self._config(pp_size=2)
        self.assertIn("pp_size == 1", str(ctx.exception))

    def test_a_plain_recipe_is_accepted(self):
        config = self._config()
        self.assertEqual(config.training.backend, "fake")
        self.assertFalse(config.checkpoint.is_async)
        self.assertIsNone(config.checkpoint.restore_from)


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunCliOverride(unittest.TestCase):
    """CLI overrides create or edit the dry_run block on a real recipe."""

    def _config(self, dry_run=None):
        from dataclasses import replace

        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="hccl"),
        )
        return base if dry_run is None else replace(base, dry_run=dry_run)

    def test_one_argument_turns_a_real_recipe_into_a_dry_run(self):
        # The recipe file is not edited: the CLI creates the block with its
        # defaults for everything not named, and the block selects the backend.
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access

        config = _apply_typed_overrides(self._config(), ["--dry_run.rank_id=3"])
        self.assertEqual((config.dry_run.level, config.dry_run.rank_id, config.dry_run.world_size), (1, 3, 8))
        self.assertEqual(config.training.backend, "fake")

    def test_level_override_creates_a_default_block(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access

        config = _apply_typed_overrides(self._config(), ["--dry_run.level=1"])
        self.assertEqual((config.dry_run.level, config.dry_run.rank_id, config.dry_run.world_size), (1, 0, 8))
        self.assertEqual(config.training.backend, "fake")

    def test_an_unsupported_level_is_rejected(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        with self.assertRaises(ConfigResolutionError) as ctx:
            _apply_typed_overrides(self._config(), ["--dry_run.level=0"])
        self.assertIn("dry_run.level", str(ctx.exception))

    def test_an_existing_block_keeps_its_other_fields(self):
        from hyper_parallel.trainer.config.dry_run import DryRunConfig
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access

        config = _apply_typed_overrides(
            self._config(DryRunConfig(rank_id=2, world_size=16)), ["--dry_run.rank_id=5"]
        )
        self.assertEqual((config.dry_run.rank_id, config.dry_run.world_size), (5, 16))

    def test_a_rank_of_none_still_fails(self):
        # An explicit null does not fall back to the default rank.
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        with self.assertRaises(ConfigResolutionError) as ctx:
            _apply_typed_overrides(self._config(), ["--dry_run.rank_id=null"])
        self.assertIn("dry_run.rank_id", str(ctx.exception))

    def test_an_unknown_dry_run_field_is_rejected(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        with self.assertRaises(ConfigResolutionError):
            _apply_typed_overrides(self._config(), ["--dry_run.foo=1"])


class TestUnsetSectionOverride(unittest.TestCase):
    """Only ``dry_run`` may be created from the CLI; other unset sections still refuse."""

    def test_an_unset_section_is_still_not_selected_by_the_yaml(self):
        # The generic override path is the upstream one: addressing a section
        # the recipe did not select is an error, not a silently constructed default.
        from dataclasses import dataclass
        from typing import Optional

        from hyper_parallel.trainer.config.resolver import (
            ConfigResolutionError,
            replace_override_path,
        )

        @dataclass
        class _Section:
            level: int = 1

        @dataclass
        class _Root:
            section: Optional[_Section] = None

        with self.assertRaises(ConfigResolutionError):
            replace_override_path(_Root(), ["section", "level"], 0, path="")


if __name__ == "__main__":
    unittest.main()
