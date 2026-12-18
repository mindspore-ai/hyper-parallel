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
"""Unit tests for memory profiler integration with Trainer lifecycles."""

import types
import unittest
from functools import partial
from typing import Union
from unittest.mock import MagicMock, patch

from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config.training import MemoryConfig
from hyper_parallel.trainer.dit_trainer import DiTTrainer
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.trainer.vlm_trainer import VLMTrainer


class _ProbeError(RuntimeError):
    """Stop a lifecycle at the exact probe location."""


def _setup_trainer(base: BaseTrainer, *, events: list[str]) -> None:
    """Provide the rank metadata produced by distributed setup."""
    events.append("setup")
    base.global_rank = 4
    base.mesh = types.SimpleNamespace(tp_rank=2, dp_rank=3)


def _reset_profiler(*args: object, events: list[str], **kwargs: object) -> None:
    """Stop construction when memory profiling is initialized."""
    del args, kwargs
    events.append("reset")
    raise _ProbeError


class TestMemoryProfilerLifecycle(unittest.TestCase):
    """Verify every Trainer uses the singleton at the required boundaries."""

    def test_reset_runs_after_setup_and_before_model_build(self) -> None:
        """Initialize profiling at the earliest point where rank metadata exists.

        Feature: Trainer memory profiler initialization.
        Description: Stop each Trainer constructor when it resets the profiler.
        Expectation: Reset follows setup, precedes model build, and errors propagate directly.
        """
        trainer_cases = (
            ("hyper_parallel.trainer.base", BaseTrainer),
            ("hyper_parallel.trainer.dit_trainer", DiTTrainer),
            ("hyper_parallel.trainer.text_trainer", TextTrainer),
            ("hyper_parallel.trainer.vlm_trainer", VLMTrainer),
        )
        for module_name, trainer_class in trainer_cases:
            events = []
            config = types.SimpleNamespace(memory=MemoryConfig())
            with self.subTest(trainer=trainer_class.__name__):
                with (
                    patch.object(BaseTrainer, "_setup", autospec=True,
                                 side_effect=partial(_setup_trainer, events=events)),
                    patch.object(BaseTrainer, "_build_model", autospec=True) as build_model_mock,
                    patch(f"{module_name}.memory_profiler.reset",
                          side_effect=partial(_reset_profiler, events=events)) as reset_mock,
                    patch(f"{module_name}.memory_profiler.abort", side_effect=partial(events.append, "abort")),
                ):
                    with self.assertRaises(_ProbeError):
                        trainer_class(config)

                    self.assertEqual(events, ["setup", "reset"])
                    reset_mock.assert_called_once_with(config.memory, global_rank=4, tp_rank=2, dp_rank=3)
                    build_model_mock.assert_not_called()

    def test_train_step_advances_profiler_before_accessing_trainer_state(self) -> None:
        """Advance the profiler before batch fetch and all other step work.

        Feature: Trainer step integration.
        Description: Make profiler.step raise on each Trainer implementation.
        Expectation: The error occurs before any incomplete Trainer state is accessed.
        """
        trainer_cases = (
            ("hyper_parallel.trainer.base", BaseTrainer),
            ("hyper_parallel.trainer.dit_trainer", DiTTrainer),
            ("hyper_parallel.trainer.text_trainer", TextTrainer),
            ("hyper_parallel.trainer.vlm_trainer", VLMTrainer),
        )
        for module_name, trainer_class in trainer_cases:
            trainer = trainer_class.__new__(trainer_class)
            with self.subTest(trainer=trainer_class.__name__):
                with patch(
                        f"{module_name}.memory_profiler.step",
                        side_effect=_ProbeError,
                ) as step_mock:
                    with self.assertRaises(_ProbeError):
                        trainer_class.train_step(trainer, None)

                    step_mock.assert_called_once_with()

    def test_normal_train_stops_profiler_before_train_end_callbacks(self) -> None:
        """Flush memory history before ordinary train-end callbacks run.

        Feature: Normal Trainer completion.
        Description: Run each Trainer with zero configured iterations.
        Expectation: Memory stop precedes train-end callbacks and distributed teardown.
        """
        trainer_cases = (
            ("hyper_parallel.trainer.base", BaseTrainer),
            ("hyper_parallel.trainer.dit_trainer", DiTTrainer),
            ("hyper_parallel.trainer.text_trainer", TextTrainer),
            ("hyper_parallel.trainer.vlm_trainer", VLMTrainer),
        )
        for module_name, trainer_class in trainer_cases:
            events = []
            trainer, base = self._empty_trainer(trainer_class, events)
            hooks = base if trainer_class is DiTTrainer else trainer
            with self.subTest(trainer=trainer_class.__name__):
                with (
                    patch.object(hooks, "on_train_begin", side_effect=partial(events.append, "train_begin")),
                    patch.object(hooks, "on_train_end", side_effect=partial(events.append, "train_end")),
                    patch(f"{module_name}.memory_profiler.stop",
                          side_effect=partial(events.append, "memory_stop")),
                    patch(f"{module_name}.synchronize", side_effect=partial(events.append, "synchronize")),
                    patch(f"{module_name}.HyperIter", return_value=MagicMock(), create=True),
                ):
                    trainer_class.train(trainer)

            self.assertEqual(
                events,
                ["train_begin", "memory_stop", "train_end", "synchronize", "destroy"],
            )

    def test_failed_train_saves_snapshot_before_abort_without_train_end(self) -> None:
        """Save allocator history before cleanup when training raises.

        Feature: Exceptional Trainer completion.
        Description: Raise from the first regular training callback.
        Expectation: Every Trainer saves memory history before abort and skips train-end callbacks.
        """
        trainer_cases = (
            ("hyper_parallel.trainer.base", BaseTrainer),
            ("hyper_parallel.trainer.dit_trainer", DiTTrainer),
            ("hyper_parallel.trainer.text_trainer", TextTrainer),
            ("hyper_parallel.trainer.vlm_trainer", VLMTrainer),
        )
        for module_name, trainer_class in trainer_cases:
            events = []
            trainer, base = self._empty_trainer(trainer_class, events)
            hooks = base if trainer_class is DiTTrainer else trainer
            with self.subTest(trainer=trainer_class.__name__):
                with (
                    patch.object(hooks, "on_train_begin", side_effect=_ProbeError),
                    patch.object(hooks, "on_train_end") as train_end_mock,
                    patch(f"{module_name}.memory_profiler.abort", side_effect=partial(events.append, "abort")),
                    patch(f"{module_name}.memory_profiler.stop",
                          side_effect=partial(events.append, "memory_stop")) as stop_mock,
                ):
                    with self.assertRaises(_ProbeError):
                        trainer_class.train(trainer)

                    self.assertEqual(events, ["memory_stop", "abort"])
                    stop_mock.assert_called_once_with()
                    train_end_mock.assert_not_called()

    def test_failed_train_closes_performance_profiler_without_masking_error(self) -> None:
        """Preserve the training error even if profiler finalization fails.

        Feature: Exceptional performance-profiler cleanup.
        Description: Raise from training, snapshot export, memory abort, and profiler close.
        Expectation: Every Trainer closes profiling and propagates the training error.
        """
        for trainer_class in (BaseTrainer, DiTTrainer, TextTrainer, VLMTrainer):
            events = []
            trainer, base = self._empty_trainer(trainer_class, events)
            hooks = base if trainer_class is DiTTrainer else trainer
            base.profiler_callback = MagicMock()
            base.profiler_callback.close.side_effect = KeyboardInterrupt("cleanup interrupted")
            with self.subTest(trainer=trainer_class.__name__):
                with (
                    patch.object(hooks, "on_train_begin", side_effect=_ProbeError("training failed")),
                    patch("hyper_parallel.trainer.base.memory_profiler.stop",
                          side_effect=RuntimeError("snapshot failed")) as stop_mock,
                    patch("hyper_parallel.trainer.base.memory_profiler.abort",
                          side_effect=KeyboardInterrupt("abort interrupted")) as abort_mock,
                    patch("hyper_parallel.trainer.base.logger.exception"),
                ):
                    with self.assertRaisesRegex(_ProbeError, "training failed"):
                        trainer.train()
                base.profiler_callback.close.assert_called_once_with()
                stop_mock.assert_called_once_with()
                abort_mock.assert_called_once_with()

    def test_dit_failed_update_saves_before_cleanup_without_distributed_wait(self) -> None:
        """Dump an in-flight failed update without masking OOM or waiting for other ranks."""
        events = []
        trainer, base = self._empty_trainer(DiTTrainer, events)
        base.train_epochs = 1
        base.train_iters = 1
        base.train_steps = 1
        base.on_train_begin = MagicMock()
        base.on_train_end = MagicMock()
        base.on_epoch_begin = MagicMock()
        base.monitor = MagicMock()
        base.profiler_callback = MagicMock()
        failure = RuntimeError("NPU out of memory")
        trainer.train_step = MagicMock(side_effect=failure)
        with (
            patch("hyper_parallel.trainer.dit_trainer.memory_profiler.stop",
                  side_effect=partial(events.append, "memory_stop")),
            patch("hyper_parallel.trainer.dit_trainer.memory_profiler.abort",
                  side_effect=partial(events.append, "abort")),
            patch("hyper_parallel.trainer.dit_trainer.synchronize") as synchronize_mock,
        ):
            with self.assertRaises(RuntimeError) as raised:
                trainer.train()

        self.assertIs(raised.exception, failure)
        self.assertEqual(events, ["memory_stop", "abort"])
        base.profiler_callback.close.assert_called_once_with()
        base.monitor.close.assert_called_once_with()
        base.on_train_end.assert_not_called()
        synchronize_mock.assert_not_called()

    @staticmethod
    def _empty_trainer(
            trainer_class: type,
            events: list[str],
    ) -> tuple[Union[BaseTrainer, DiTTrainer, TextTrainer, VLMTrainer], BaseTrainer]:
        """Return a minimal Trainer and its base for a zero-iteration train call."""
        base = BaseTrainer.__new__(BaseTrainer)
        base.config = types.SimpleNamespace(
            dataloader=types.SimpleNamespace(use_background_prefetcher=False),
        )
        base.local_rank = 0
        base.state = types.SimpleNamespace(global_step=0, epoch=0)
        base.train_iters = 0
        base.train_epochs = 0
        base.train_dataloader = MagicMock()
        base.destroy_distributed = lambda: events.append("destroy")
        if trainer_class is BaseTrainer:
            return base, base

        trainer = trainer_class.__new__(trainer_class)
        trainer.base = base
        return trainer, base


if __name__ == "__main__":
    unittest.main()
