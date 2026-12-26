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
"""Tests for the unified dry-run entry point: both levels, one python process."""

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.tools.dryrun import __main__ as dryrun_main
from hyper_parallel.tools.dryrun import entry
from hyper_parallel.trainer.config.dry_run import DryRunConfig


def _module(name, **attributes):
    """Build a lightweight stand-in module for late imports."""
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


class TestRunDryRunGuards(unittest.TestCase):
    """A dry run needs a resolved block and must be a single process."""

    def test_requires_the_unified_block(self):
        for dry_run in (None, {"rank_id": 0}):
            with self.subTest(dry_run=dry_run):
                config = SimpleNamespace(dry_run=dry_run)
                with self.assertRaisesRegex(ValueError, "resolved dry_run block"):
                    entry.run_dry_run(config)

    def test_refuses_a_multi_process_launch(self):
        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=0, world_size=8), checkpoint=None)
        with patch.dict(os.environ, {"RANK": "1", "WORLD_SIZE": "8"}, clear=True):
            with self.assertRaisesRegex(ValueError, "started 8 processes"):
                entry.run_dry_run(config)

    def test_a_plain_launch_world_size_alone_is_allowed(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "8"}, clear=True):
            entry._refuse_multi_process_launch()  # pylint: disable=protected-access

    def test_single_process_launcher_is_allowed(self):
        with patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1"}, clear=True):
            entry._refuse_multi_process_launch()  # pylint: disable=protected-access

    def test_non_integer_launcher_world_size_is_rejected(self):
        with patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "many"}, clear=True):
            with self.assertRaisesRegex(ValueError, "not an integer"):
                entry._refuse_multi_process_launch()  # pylint: disable=protected-access

    def test_unimplemented_level_needs_its_own_branch(self):
        # Levels own both their patches and their checks: a level without an
        # explicit branch must not silently fall into level 1.
        dry_run = DryRunConfig()
        object.__setattr__(dry_run, "level", 2)
        config = SimpleNamespace(dry_run=dry_run, checkpoint=None)
        with self.assertRaisesRegex(ValueError, "does not implement dry_run.level=2"):
            entry.run_dry_run(config)

    def test_unknown_trainer_is_refused(self):
        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=0, world_size=8), checkpoint=None)
        with self.assertRaisesRegex(ValueError, "does not support trainer='dit'"):
            entry.run_dry_run(config, trainer="dit")

    def test_level_zero_only_supports_the_text_trainer(self):
        config = SimpleNamespace(
            dry_run=DryRunConfig(level=0, rank_id=0, world_size=8), checkpoint=None)
        with self.assertRaisesRegex(ValueError, "level=0 only supports trainer='text'"):
            entry.run_dry_run(config, trainer="vlm")


class TestRunDryRunLevelOne(unittest.TestCase):
    """Level 1 runs the real trainer under the runtime patches."""

    def test_runs_the_real_trainer_inside_the_patch_block(self):
        """Level 1 writes the rank identity and runs the trainer inside the patches."""
        events = []

        class FakeTrainer:
            def __init__(self, config):
                self.config = config

            def train(self):
                events.append(("train", self.config))

        @contextlib.contextmanager
        def fake_patches():
            events.append(("enter", None))
            try:
                yield
            finally:
                events.append(("exit", None))

        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=3, world_size=16),
            checkpoint=SimpleNamespace(checkpoint_dir="out/ckpt"),
            _yaml_path=None,
        )
        text_trainer = _module(
            "hyper_parallel.trainer.text_trainer", TextTrainer=FakeTrainer)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, {"hyper_parallel.trainer.text_trainer": text_trainer}),
            patch.object(entry, "dry_run_patches", fake_patches),
        ):
            entry.run_dry_run(config)
            self.assertEqual(os.environ["RANK"], "3")
            self.assertEqual(os.environ["WORLD_SIZE"], "16")
            self.assertEqual(os.environ["LOCAL_RANK"], "0")

        self.assertEqual(
            [event for event, _ in events], ["enter", "train", "exit"])
        self.assertIs(events[1][1], config)
        self.assertEqual(config.checkpoint.checkpoint_dir, os.path.join("out/ckpt", "rank_3"))

    def test_dispatches_the_vlm_trainer(self):
        """The entry names its trainer; level 1 runs that trainer under the patches."""
        events = []

        class FakeVlmTrainer:
            def __init__(self, config):
                self.config = config

            def train(self):
                events.append(("train", self.config))

        @contextlib.contextmanager
        def fake_patches():
            events.append(("enter", None))
            try:
                yield
            finally:
                events.append(("exit", None))

        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=2, world_size=8),
            checkpoint=SimpleNamespace(checkpoint_dir="out/ckpt"),
            _yaml_path=None,
        )
        vlm_trainer = _module(
            "hyper_parallel.trainer.vlm_trainer", VLMTrainer=FakeVlmTrainer)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, {"hyper_parallel.trainer.vlm_trainer": vlm_trainer}),
            patch.object(entry, "dry_run_patches", fake_patches),
        ):
            entry.run_dry_run(config, trainer="vlm")
            self.assertEqual(os.environ["RANK"], "2")
            self.assertEqual(os.environ["WORLD_SIZE"], "8")
            self.assertEqual(os.environ["LOCAL_RANK"], "0")

        self.assertEqual(
            [event for event, _ in events], ["enter", "train", "exit"])
        self.assertIs(events[1][1], config)
        self.assertEqual(config.checkpoint.checkpoint_dir, os.path.join("out/ckpt", "rank_2"))

    def test_scope_checkpoint_dir_is_idempotent_and_tolerates_missing_values(self):
        config = SimpleNamespace(checkpoint=SimpleNamespace(checkpoint_dir="out/ckpt"))
        entry._scope_checkpoint_dir(config, 1)  # pylint: disable=protected-access
        entry._scope_checkpoint_dir(config, 1)  # pylint: disable=protected-access
        self.assertEqual(config.checkpoint.checkpoint_dir, os.path.join("out/ckpt", "rank_1"))

        empty = SimpleNamespace(checkpoint=None)
        entry._scope_checkpoint_dir(empty, 1)  # pylint: disable=protected-access
        self.assertIsNone(empty.checkpoint)

    def test_level_one_never_loads_level_zero_patches(self):
        """Level 1 never imports the level-0 runner or its patch stack."""
        # Level 1 owns only runtime_patches; the FakeTensor runner and its
        # process-local patch stack belong to level 0 and must stay unimported.
        import builtins

        loaded = []
        real_import = builtins.__import__

        def recording_import(name, global_ns=None, local_ns=None, fromlist=(), level=0):
            loaded.append(name)
            return real_import(name, global_ns, local_ns, fromlist, level)

        class FakeTrainer:
            def __init__(self, config):
                self.config = config

            def train(self):
                pass

        @contextlib.contextmanager
        def fake_patches():
            yield

        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=0, world_size=8),
            checkpoint=None,
            _yaml_path=None,
        )
        text_trainer = _module(
            "hyper_parallel.trainer.text_trainer", TextTrainer=FakeTrainer)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, {"hyper_parallel.trainer.text_trainer": text_trainer}),
            patch.object(entry, "dry_run_patches", fake_patches),
            patch("builtins.__import__", side_effect=recording_import),
        ):
            entry.run_dry_run(config)
        level_zero_modules = [
            name for name in loaded
            if name.startswith((
                "hyper_parallel.tools.dryrun.runner",
                "hyper_parallel.tools.dryrun.patches",
                "hyper_parallel.tools.dryrun.config",
            ))
        ]
        self.assertEqual(level_zero_modules, [])

    def test_codegen_sidecar_only_starts_when_the_entry_opts_in(self):
        """The sidecar follows the real entry point; it is off by default."""
        calls = []

        class FakeTrainer:
            def __init__(self, config):
                self.config = config

            def train(self):
                pass

        @contextlib.contextmanager
        def fake_patches():
            yield

        def record_sidecar(path, overrides):
            calls.append((os.environ.get("RANK"), path, list(overrides)))

        sidecar = _module(
            "hyper_parallel.codegen.train_sidecar",
            start_codegen_sidecar=record_sidecar,
        )
        text_trainer = _module(
            "hyper_parallel.trainer.text_trainer", TextTrainer=FakeTrainer)

        def config_for():
            return SimpleNamespace(
                dry_run=DryRunConfig(level=1, rank_id=3, world_size=16),
                checkpoint=None,
                _yaml_path="/tmp/recipe.yaml",
                _cli_overrides=["--a=1"],
            )

        with (
            patch.dict(sys.modules, {
                "hyper_parallel.trainer.text_trainer": text_trainer,
                "hyper_parallel.codegen.train_sidecar": sidecar,
            }),
            patch.object(entry, "dry_run_patches", fake_patches),
        ):
            with patch.dict(os.environ, {}, clear=True):
                entry.run_dry_run(config_for())
            self.assertEqual(calls, [])
            with patch.dict(os.environ, {}, clear=True):
                entry.run_dry_run(config_for(), start_codegen_sidecar=True)
        self.assertEqual(calls, [("3", "/tmp/recipe.yaml", ["--a=1"])])

    def test_codegen_sidecar_starts_only_with_a_recipe_path(self):
        """The sidecar launches only when the config carries a recipe path."""
        calls = []
        sidecar = _module(
            "hyper_parallel.codegen.train_sidecar",
            start_codegen_sidecar=lambda path, overrides: calls.append((path, overrides)),
        )
        config = SimpleNamespace(_yaml_path="/tmp/recipe.yaml", _cli_overrides=["--a=1"])
        with patch.dict(sys.modules, {"hyper_parallel.codegen.train_sidecar": sidecar}):
            entry._start_codegen_sidecar(config)  # pylint: disable=protected-access
            entry._start_codegen_sidecar(  # pylint: disable=protected-access
                SimpleNamespace(_yaml_path=None))
        self.assertEqual(calls, [("/tmp/recipe.yaml", ["--a=1"])])


class TestRunDryRunLevelZero(unittest.TestCase):
    """Level 0 bridges the unified block to the FakeTensor memory runner."""

    def test_bridges_the_block_and_restores_it(self):
        """Level 0 maps the unified block to the legacy config and restores it."""
        seen = {}

        def legacy_config(**kwargs):
            seen["legacy_kwargs"] = kwargs
            return SimpleNamespace(tag="legacy", **kwargs)

        class FakeRuntime:
            def __init__(self, **kwargs):
                seen["runtime_kwargs"] = kwargs

        class FakeRunner:
            def __init__(self, config, runtime):
                self.config = config
                self.runtime = runtime

            def run(self):
                seen["dry_run_during_run"] = self.config.dry_run

        config = SimpleNamespace(
            dry_run=DryRunConfig(level=0, rank_id=2, world_size=8),
            checkpoint=None,
        )
        original = config.dry_run
        modules = {
            "hyper_parallel.tools.dryrun.config": _module(
                "hyper_parallel.tools.dryrun.config", DryRunConfig=legacy_config),
            "hyper_parallel.tools.dryrun.runtime": _module(
                "hyper_parallel.tools.dryrun.runtime",
                DryRunRuntime=FakeRuntime,
                resolve_level_zero_target_device=lambda: "cuda",
            ),
            "hyper_parallel.tools.dryrun.runner": _module(
                "hyper_parallel.tools.dryrun.runner", HyperModelsDryRunRunner=FakeRunner),
        }
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, modules),
        ):
            entry.run_dry_run(config)
            self.assertEqual(os.environ["RANK"], "2")
            self.assertEqual(os.environ["WORLD_SIZE"], "8")

        self.assertEqual(seen["legacy_kwargs"], {"rank_id": 2, "target_device": "cuda"})
        self.assertEqual(seen["runtime_kwargs"], {"rank": 2, "world_size": 8, "local_rank": 0})
        self.assertEqual(seen["dry_run_during_run"].tag, "legacy")
        self.assertIs(config.dry_run, original)

    def test_level_zero_never_enters_level_one_patches(self):
        """Level 0 never enters the level-1 patch context."""
        @contextlib.contextmanager
        def forbidden_patches():
            raise AssertionError("level 0 must not install level-1 patches")
            yield  # pylint: disable=unreachable

        class FakeRunner:
            def __init__(self, config, runtime):
                pass

            def run(self):
                pass

        config = SimpleNamespace(
            dry_run=DryRunConfig(level=0, rank_id=0, world_size=8),
            checkpoint=None,
        )
        modules = {
            "hyper_parallel.tools.dryrun.config": _module(
                "hyper_parallel.tools.dryrun.config", DryRunConfig=SimpleNamespace),
            "hyper_parallel.tools.dryrun.runtime": _module(
                "hyper_parallel.tools.dryrun.runtime",
                DryRunRuntime=SimpleNamespace,
                resolve_level_zero_target_device=lambda: "npu",
            ),
            "hyper_parallel.tools.dryrun.runner": _module(
                "hyper_parallel.tools.dryrun.runner", HyperModelsDryRunRunner=FakeRunner),
        }
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.dict(sys.modules, modules),
            patch.object(entry, "dry_run_patches", forbidden_patches),
        ):
            entry.run_dry_run(config)


class TestDryRunCliEntry(unittest.TestCase):
    """``python -m hyper_parallel.tools.dryrun <recipe>`` uses the unified block."""

    def test_requires_a_dry_run_block_in_the_recipe(self):
        config = SimpleNamespace(dry_run=None)
        with patch(
            "hyper_parallel.trainer.config.parser.parse_training_args",
            return_value=config,
        ), patch.object(sys, "argv", ["dryrun", "recipe.yaml"]):
            with self.assertRaisesRegex(ValueError, "no dry_run block"):
                dryrun_main.main()

    def test_dispatches_to_run_dry_run(self):
        """``__main__`` forwards the parsed config to run_dry_run."""
        config = SimpleNamespace(
            dry_run=DryRunConfig(level=0, rank_id=1, world_size=4),
            _cli_overrides=["--memory.enable=false"],
        )
        calls = []
        with patch(
            "hyper_parallel.trainer.config.parser.parse_training_args",
            return_value=config,
        ), patch(
            "hyper_parallel.tools.dryrun.run_dry_run",
            side_effect=calls.append,
        ), patch.object(sys, "argv", ["dryrun", "recipe.yaml", "--memory.enable=false"]):
            dryrun_main.main()
        self.assertEqual(calls, [config])


class TestTrainVlEntry(unittest.TestCase):
    """``scripts/train_vl.py`` dispatches a dry_run block to the VLM trainer."""

    def _load_entry(self):
        path = Path(__file__).resolve().parents[4] / "scripts" / "train_vl.py"
        if not path.exists():
            self.skipTest("scripts/train_vl.py is unavailable in UT-only bundle")
        spec = importlib.util.spec_from_file_location("_train_vl_entry_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_dry_run_block_dispatches_to_the_vlm_trainer(self):
        """A dry_run block routes train_vl.py to run_dry_run with the VLM trainer."""
        module = self._load_entry()
        config = SimpleNamespace(
            dry_run=DryRunConfig(level=1, rank_id=0, world_size=8),
            _yaml_path="/tmp/vlm.yaml",
        )
        calls = []

        def fake_run_dry_run(cfg, **kwargs):
            calls.append((cfg, kwargs))

        with (
            patch.object(module, "parse_training_args", return_value=config),
            patch("hyper_parallel.tools.dryrun.run_dry_run", fake_run_dry_run),
        ):
            module.main()
        self.assertEqual(
            calls, [(config, {"trainer": "vlm", "start_codegen_sidecar": True})])


if __name__ == "__main__":
    unittest.main()
