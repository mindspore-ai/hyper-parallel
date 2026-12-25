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
"""Python GC ownership and scheduling in the native Trainer loops."""

import gc
import unittest
from multiprocessing import get_all_start_methods
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from torch.utils.data import DataLoader

from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks import GarbageCollectionCallback, TrainerState
from hyper_parallel.trainer.callbacks import garbage_collection_callback as gc_callback
from hyper_parallel.trainer.config import TrainingConfig
from hyper_parallel.trainer.dit_trainer import DiTTrainer
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


def _worker_gc_enabled(samples: list[int]) -> bool:
    """Read the automatic GC setting from a DataLoader worker."""
    del samples
    return gc.isenabled()


class TestGarbageCollectionCallback(unittest.TestCase):
    """Exercise the process-wide GC switch without leaving it changed for other tests."""

    def setUp(self) -> None:
        """Start with automatic collection enabled and preserve the test runner's state."""
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        gc.enable()

    @staticmethod
    def _base(training: TrainingConfig) -> BaseTrainer:
        """Start a CPU-only loop at a restored optimizer step."""
        base = BaseTrainer.__new__(BaseTrainer)
        base.config = SimpleNamespace(training=training, dataloader=SimpleNamespace(use_background_prefetcher=False))
        base.mesh = None
        base.state = TrainerState(global_step=4)
        base.local_rank = 0
        base.train_epochs = 1
        base.train_iters = base.train_steps = 7
        base.train_dataloader = MagicMock()
        base.garbage_collection_callback = GarbageCollectionCallback(base)
        base._callbacks = [base.garbage_collection_callback]
        base.destroy_distributed = MagicMock()
        return base

    def test_gc_schedule_after_resume(self) -> None:
        """Feature: GC scheduling after resume.
        Description: Run steps 5 through 7 with different GC settings and a cache interval of 5.
        Expectation: Only manual mode suspends automatic GC. Cache cleanup keeps its own cadence.
        """
        for training, expected in (
            (TrainingConfig(), []),
            (TrainingConfig(gc_steps=3), [6]),
            (TrainingConfig(manual_gc=True, gc_steps=3), [4, 6]),
        ):
            with self.subTest(training=training):
                self._assert_resumed_schedule(training, expected)

    def _assert_resumed_schedule(self, training: TrainingConfig, expected: list[int]) -> None:
        """Run one policy with its own step callback and event lists."""
        training.empty_cache_steps = 5
        base = self._base(training)
        collections = []
        cache_steps = []

        def step(iterator):
            del iterator
            self.assertEqual(gc.isenabled(), not training.manual_gc)
            base.state.global_step += 1
            base.on_step_end()

        base.train_step = step
        with (
            patch.object(gc_callback, "gc", wraps=gc) as collector,
            patch.object(gc_callback, "get_device_type", return_value="npu"),
            patch.object(gc_callback, "empty_cache") as empty_cache,
            patch("hyper_parallel.trainer.base.print_device_mem_info"),
            patch("hyper_parallel.trainer.base.synchronize"),
            patch("hyper_parallel.trainer.base.memory_profiler"),
        ):
            collector.collect.side_effect = lambda: collections.append(base.state.global_step)
            empty_cache.side_effect = lambda: cache_steps.append(base.state.global_step)
            base.train()
        self.assertEqual(collections, expected)
        self.assertEqual(cache_steps, [5])
        self.assertTrue(gc.isenabled())

    def test_minor_gc_uses_global_steps_and_yields_to_full_gc(self) -> None:
        """Feature: Separate generation-zero and full collection schedules.
        Description: Resume at step 4 with minor and full intervals of 3 and 4.
        Expectation: Collect generation zero at 6 and 9, and only run full GC at 8 and 12.
        """
        base = self._base(TrainingConfig(manual_gc=True, gc_steps=4, minor_gc_steps=3))
        observed = {}
        with patch.object(gc_callback.gc, "collect") as collect:
            for step in range(5, 13):
                base.state.global_step = step
                base.on_step_end()
                if collect.called:
                    observed[step] = collect.call_args_list
                collect.reset_mock()
        self.assertEqual(observed, {6: [call(0)], 8: [call()], 9: [call(0)], 12: [call()]})

    def test_invalid_manual_gc_policy(self) -> None:
        """Feature: GC policy validation.
        Description: Supply an invalid switch, interval, or a minor schedule without manual GC.
        Expectation: Reject the policy before training can change the process GC setting.
        """
        with self.assertRaisesRegex(ValueError, "training.manual_gc"):
            TrainingConfig(manual_gc="false").validate_gc()
        for interval in (-1, True, 1.5, "5"):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "training.minor_gc_steps"):
                TrainingConfig(manual_gc=True, gc_steps=100, minor_gc_steps=interval).validate_gc()
        with self.assertRaisesRegex(ValueError, "training.manual_gc"):
            TrainingConfig(gc_steps=100, minor_gc_steps=5).validate_gc()

    def test_failed_train_restores_callers_gc_state(self) -> None:
        """Feature: GC cleanup on failure.
        Description: Interrupt each Trainer at train-begin, before any train-end hooks.
        Expectation: Propagate the error and restore the caller's original GC state.
        """
        def fail():
            self.assertFalse(gc.isenabled())
            if not enabled:
                # A library can re-enable GC even if the caller had disabled it.
                gc.enable()
            raise RuntimeError("training failed")

        for trainer_type in (BaseTrainer, TextTrainer, VLMTrainer, DiTTrainer):
            for enabled in (True, False):
                with self.subTest(trainer=trainer_type, enabled=enabled):
                    base = self._base(TrainingConfig(manual_gc=True, gc_steps=3))
                    trainer = base
                    if trainer_type is not BaseTrainer:
                        trainer = trainer_type.__new__(trainer_type)
                        trainer.base = base
                    base.on_train_begin = fail
                    if not enabled:
                        gc.disable()
                    with (
                        patch.object(gc_callback, "gc", wraps=gc) as collector,
                        patch("hyper_parallel.trainer.runtime.memory_profiler.memory_profiler.stop"),
                        patch.object(base, "abort_profilers"),
                    ):
                        collector.collect.return_value = 0
                        with self.assertRaisesRegex(RuntimeError, "training failed"):
                            trainer.train()
                    self.assertEqual(gc.isenabled(), enabled)
                    gc.enable()

    @unittest.skipUnless("fork" in get_all_start_methods(), "Requires multiprocessing fork support")
    def test_forked_worker_retains_automatic_gc(self) -> None:
        """Feature: DataLoader worker GC.
        Description: Start a worker lazily by iterating a DataLoader during training.
        Expectation: Automatic GC runs in the child and stays suspended in the parent.
        """
        @GarbageCollectionCallback.manage_gc
        def train(trainer):
            del trainer
            loader = DataLoader(
                [0], num_workers=1, multiprocessing_context="fork", collate_fn=_worker_gc_enabled, timeout=20
            )
            self.assertEqual(list(loader), [True])
            self.assertFalse(gc.isenabled())

        train(self._base(TrainingConfig(manual_gc=True, gc_steps=3)))
        self.assertTrue(gc.isenabled())

    def test_manual_gc_requires_a_positive_interval_before_distributed_setup(self) -> None:
        """Feature: Manual GC validation.
        Description: Start a Trainer with a missing or malformed interval.
        Expectation: Fail before initializing the process group or suspending GC.
        """
        for interval in (0, -1, True, 2.5):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "training.gc_steps"):
                training = TrainingConfig(manual_gc=True, gc_steps=interval)
                BaseTrainer._setup(SimpleNamespace(config=SimpleNamespace(training=training)))
