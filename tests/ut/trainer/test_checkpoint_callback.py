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
"""Unit tests for Trainer checkpoint saving, HF export and restore paths."""

import builtins
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, Optional, Tuple
from unittest.mock import MagicMock, patch

import torch
import yaml

from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.trainer.callbacks.environ_meter_callback import EnvironMeterCallback
from hyper_parallel.trainer.config.resolver import ConfigResolutionError, resolve_component
from hyper_parallel.trainer.runtime.timers import Timers
from hyper_parallel.components.optim.mixed_precision_optimizer import (
    FP32_MAIN_PARAM_STATE_KEY,
    MIXED_PRECISION_OPTIMIZER_STATE_KEY,
    Float16OptimizerWithFloat16Params,
)
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.sharding_category import HSDPGroupAssignment, ParamRecord, build_owner_by_size
from hyper_parallel.data.text.build_tokenizer import AutoTokenizer
from hyper_parallel.trainer.callbacks.checkpoint_callback import (
    CheckpointerCallback,
    _cleanup_muon_checkpoint_state,
)
from hyper_parallel.high_availability.group_registry import GroupRegistry
from hyper_parallel.trainer.state import TrainerState
from tests.common.mark_utils import arg_mark

_CALLBACK_MODULE = "hyper_parallel.trainer.callbacks.checkpoint_callback"
_SUCCESS_LOG = "Checkpoint loaded successfully"


class _FakeStateful:
    """Carry a state dict the way a model, optimizer or scheduler would."""

    def __init__(self, state: Optional[Dict[str, Any]] = None) -> None:
        """Seed the state a save would collect."""
        self._state = dict(state or {})
        self.loaded: Optional[Dict[str, Any]] = None

    def state_dict(self) -> Dict[str, Any]:
        """Return the state a save collects or a load fills in place."""
        return dict(self._state)

    def parameters(self) -> Iterator[torch.Tensor]:
        """Expose the empty parameter set of this model fixture."""
        return iter(())

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True) -> None:
        """Record what a restore handed back."""
        del strict
        self.loaded = dict(state_dict)


class _FakeDataLoader(_FakeStateful):
    """A stateful loader whose length sets the steps-per-epoch divisor."""

    def __init__(self, length: int) -> None:
        """Fix the epoch length the resume position is computed against."""
        super().__init__({"consumed_samples": 0})
        self._length = length

    def __len__(self) -> int:
        """Return the optimizer steps one epoch contains."""
        return self._length


class _FakeCheckpointer:
    """Replay a fixed payload instead of touching a real DCP checkpoint."""

    def __init__(self, extra_state: Optional[Dict[str, Any]] = None) -> None:
        """Hold the extra_state bundle a restore should read back, if any."""
        self.extra_state = extra_state
        self.skeleton_seen: Optional[Dict[str, Any]] = None
        self.async_failure: Optional[BaseException] = None

    def load(
        self,
        path: str,
        state: Dict[str, Any],
        *,
        extra_state_skeleton: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Fill ``state`` only when the caller asked for the extra_state bundle."""
        del path
        self.skeleton_seen = extra_state_skeleton
        if extra_state_skeleton is not None:
            state["extra_state"] = dict(self.extra_state or {})
        return state

    def maybe_wait_for_async_save(self) -> None:
        """No asynchronous save is ever in flight in these tests."""

    def find_latest_checkpoint(self, checkpoint_dir: str) -> Optional[str]:
        """Return the fake backend's concrete directory."""
        return checkpoint_dir

    def raise_for_failed_async_save(self) -> None:
        """Report the failure a test planted, the way the real backend would."""
        if self.async_failure is not None:
            raise self.async_failure


class TestCheckpointerCallbackRestore(unittest.TestCase):
    """Verify what each restore mode reads back into the trainer."""

    def test_peft_restore_requires_every_current_trainable_weight(self) -> None:
        """Feature: PEFT weights-only resume.

        Description: Save only the trainable bias, then restore before and after unfreezing the weight.
        Expectation: The matching adapter is restored without touching the frozen weight, and drift fails.
        """
        with tempfile.TemporaryDirectory() as root:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    "gloo", init_method=(Path(root) / "gloo").as_uri(), rank=0, world_size=1)
                self.addCleanup(torch.distributed.destroy_process_group)
            trainer = self._build_trainer(root, False)
            trainer.config.checkpoint.is_peft = True
            trainer.config.checkpoint.restore_optimizer = False
            trainer.model = torch.nn.Linear(2, 2)
            trainer.model.weight.requires_grad_(False)
            callback = CheckpointerCallback(trainer)
            frozen_weight = trainer.model.weight.detach().clone()
            saved_bias = torch.full_like(trainer.model.bias, 7.0)
            callback.checkpointer.save(os.path.join(root, "global_step_1"), {"model": {"bias": saved_bias}},
                                       global_step=1)
            callback.on_train_begin(trainer.state)
            torch.testing.assert_close(trainer.model.bias, saved_bias)
            torch.testing.assert_close(trainer.model.weight, frozen_weight)

            trainer.model.weight.requires_grad_(True)
            with self.assertRaisesRegex(RuntimeError, r"missing.*model\.weight"):
                CheckpointerCallback(trainer).on_train_begin(trainer.state)
    def test_callback_import_does_not_load_graph_compiler(self) -> None:
        """A fresh eager process can import the callback without compiler dependencies."""
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import hyper_parallel.trainer.callbacks.checkpoint_callback; "
             "assert 'hyper_parallel.compile' not in sys.modules"],
            check=False, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_eager_payload_does_not_import_graph_metadata(self) -> None:
        """Eager model and optimizer collection never imports the compiler package."""
        trainer = self._build_trainer("/unused", False)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer"):
            callback = CheckpointerCallback(trainer)
        original_import = builtins.__import__

        def reject_compile(name: str, *args: Any, **kwargs: Any) -> Any:
            if name.startswith("hyper_parallel.compile"):
                raise AssertionError("Eager checkpointing imported GraphCompiler")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_compile):
            self.assertEqual(callback._model_state_dict(), trainer.model.state_dict())
            self.assertEqual(callback._optimizer_state_dict([trainer.optimizer]), trainer.optimizer.state_dict())

    def test_bound_restore_rejects_failed_state_initialization(self) -> None:
        """A trainable optimizer that cannot allocate moments must still fail closed."""
        trainer = self._build_trainer("/unused", False)
        trainer.model = torch.nn.Linear(4, 4, bias=False)
        leaf = Muon(list(trainer.model.parameters()), lr=0.01)
        trainer.optimizer = ChainedOptimizer(trainer.model, {"muon": leaf})
        trainer.optimizer.defer_parameter_binding()
        trainer.graph_compiler = SimpleNamespace(optimizer_parameter_layouts=None)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer") as build:
            callback = CheckpointerCallback(trainer)
            callback._pending_optimizer_restore = "/unused"
            with patch(f"{_CALLBACK_MODULE}.initialize_optimizer_state", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "Could not initialize bound graph optimizer state"):
                    callback._restore_bound_graph_optimizer()
            build.return_value.load.assert_not_called()
            self.assertEqual(callback._pending_optimizer_restore, "/unused")

    def test_fp32_main_restore_waits_for_graph_binding(self) -> None:
        """Feature: Deferred graph restore includes FP32 master parameters.

        Description: Restore a BF16 model whose Muon/AdamW master weights are not allocated yet.
        Expectation: Load masters and moments after binding, preserving values below BF16 precision.
        """
        for use_muon in (False, True):
            with self.subTest(use_muon=use_muon):
                self._check_fp32_main_restore_waits_for_graph_binding(use_muon)

    def _check_fp32_main_restore_waits_for_graph_binding(self, use_muon: bool) -> None:
        """Check deferred master-weight restoration for one optimizer type."""
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, True)
            trainer.model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            leaf_type = Muon if use_muon else AdamW
            leaf = leaf_type(list(trainer.model.parameters()), lr=0.01)
            raw = ChainedOptimizer(trainer.model, {"muon" if use_muon else "adamw": leaf}, flatten=True)
            raw.defer_parameter_binding()
            trainer.optimizer = Float16OptimizerWithFloat16Params(raw, trainer.model)
            trainer.train_dataloader = MagicMock()
            hooks = []
            trainer.graph_compiler = SimpleNamespace(
                is_compiled=False, source_parameter_layouts=None, parameter_layouts=None,
                optimizer_parameter_layouts=None, add_post_compile_hook=hooks.append,
            )
            calls = []

            def _load(path: str, payload: Dict[str, Any], **_kwargs: Any) -> None:
                """Provide distinct model/progress and bound optimizer checkpoint reads."""
                del path
                calls.append(set(payload))
                if "model" in payload:
                    self.assertFalse(raw.parameter_views.bound)
                    self.assertNotIn("optimizer", payload)
                    payload["extra_state"] = {"global_step": 4, "epoch": 0,
                                              "train_dataloader": {"cursor": 4}}
                    return
                self.assertTrue(raw.parameter_views.bound)
                state = payload["optimizer"]
                masters = state[MIXED_PRECISION_OPTIMIZER_STATE_KEY][FP32_MAIN_PARAM_STATE_KEY]
                with torch.no_grad():
                    masters["weight"].fill_(1.0001)
                    slot = "momentum_buffer" if use_muon else "exp_avg"
                    state[f"state.weight.{slot}"].fill_(3)

            with patch(f"{_CALLBACK_MODULE}.build_checkpointer") as build, \
                    patch(f"{_CALLBACK_MODULE}.get_device_rng_state", return_value=None), \
                    patch(f"{_CALLBACK_MODULE}.set_device_rng_state"):
                build.return_value.load.side_effect = _load
                callback = CheckpointerCallback(trainer)
                callback.on_train_begin(trainer.state)
                self.assertEqual(calls, [{"model"}])
                self.assertEqual(len(hooks), 1)
                hooks[0]()
                self.assertEqual(calls, [{"model"}, {"optimizer"}])
                self.assertIsNone(callback._pending_optimizer_restore)
                main = trainer.optimizer.optimizer_param_by_model_param[trainer.model.weight]
                torch.testing.assert_close(main, torch.full_like(main, 1.0001), rtol=0, atol=0)
                self.assertFalse(torch.equal(main, main.bfloat16().float()))
                slot = "momentum_buffer" if use_muon else "exp_avg"
                torch.testing.assert_close(leaf.state[main][slot], torch.full_like(main, 3), rtol=0, atol=0)

    def test_graph_optimizer_restores_after_binding_without_replaying_extra_state(self) -> None:
        """Feature: Deferred graph optimizer restore.

        Description: Restore progress first, bind final parameters, then load Muon and AdamW moments.
        Expectation: Moments are restored once, without replaying the dataloader or RNG restore.
        """
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, True)
            trainer.model = torch.nn.Linear(4, 4)
            muon = Muon([trainer.model.weight], lr=0.01)
            adamw = AdamW([trainer.model.bias], lr=0.01)
            trainer.optimizer = ChainedOptimizer(trainer.model, {"muon": muon, "adamw": adamw}, flatten=True)
            trainer.optimizer.defer_parameter_binding()
            hooks = []
            trainer.graph_compiler = SimpleNamespace(
                is_compiled=False, source_parameter_layouts=None,
                parameter_layouts=None, optimizer_parameter_layouts=None,
                add_post_compile_hook=hooks.append,
            )
            scheduler = MagicMock()
            trainer.lr_scheduler = scheduler
            loader = MagicMock()
            trainer.train_dataloader = loader
            stages = []

            def load(path: str, state: Dict[str, Any], **kwargs: Any) -> None:
                """Replay model/progress and optimizer payloads at their separate restore boundaries."""
                del path
                stages.append(set(state))
                if "model" in state:
                    self.assertFalse(muon.state)
                    self.assertFalse(adamw.state)
                    self.assertNotIn("optimizer", state)
                    state["extra_state"] = {"global_step": 10, "epoch": 0,
                                            "lr_scheduler": {"last_epoch": 10},
                                            "train_dataloader": {"cursor": 80}}
                else:
                    self.assertEqual(kwargs, {})
                    self.assertTrue(trainer.optimizer.parameter_views.bound)
                    self.assertIsNone(trainer.model.weight.grad)
                    state["optimizer"]["state.weight.momentum_buffer"].fill_(3)
                    state["optimizer"]["state.bias.exp_avg"].fill_(4)
                    state["optimizer"]["state.bias.exp_avg_sq"].fill_(5)

            with patch(f"{_CALLBACK_MODULE}.build_checkpointer") as build, \
                    patch(f"{_CALLBACK_MODULE}.is_recovery_reboot", return_value=False), \
                    patch(f"{_CALLBACK_MODULE}.get_device_rng_state", return_value=None), \
                    patch(f"{_CALLBACK_MODULE}.set_device_rng_state") as restore_rng:
                build.return_value.load.side_effect = load
                callback = CheckpointerCallback(trainer)
                callback.on_train_begin(trainer.state)
                callback.on_train_begin(trainer.state)
                self.assertEqual(stages, [{"model"}])
                self.assertEqual(trainer.state.global_step, 10)
                self.assertEqual(len(hooks), 1)
                self.assertFalse(muon.state)
                with self.assertRaisesRegex(RuntimeError, "deferred graph optimizer restore"):
                    callback._save_checkpoint(trainer.state)
                trainer.graph_compiler.is_compiled = True
                hooks[0]()
                hooks[0]()
                self.assertEqual(stages, [{"model"}, {"optimizer"}])
                loader.load_state_dict.assert_called_once_with({"cursor": 80})
                restore_rng.assert_called_once()
                self.assertEqual(scheduler.load_state_dict.call_count, 2)
                self.assertIsNone(callback._pending_optimizer_restore)
                torch.testing.assert_close(muon.state[trainer.model.weight]["momentum_buffer"],
                                           torch.full_like(trainer.model.weight, 3))
                torch.testing.assert_close(adamw.state[trainer.model.bias]["exp_avg"],
                                           torch.full_like(trainer.model.bias, 4))
                torch.testing.assert_close(adamw.state[trainer.model.bias]["exp_avg_sq"],
                                           torch.full_like(trainer.model.bias, 5))

    def test_deferred_restore_failure_keeps_checkpoint_save_blocked(self) -> None:
        """Feature: Failed optimizer restore cannot be published.

        Description: Fail loading optimizer tensors after binding the graph parameters.
        Expectation: The restore remains pending and checkpoint saving raises.
        """
        trainer = self._build_trainer("/unused", False)
        trainer.model = torch.nn.Linear(4, 4, bias=False)
        leaf = Muon(list(trainer.model.parameters()), lr=0.01)
        trainer.optimizer = ChainedOptimizer(trainer.model, {"muon": leaf})
        trainer.optimizer.defer_parameter_binding()
        trainer.graph_compiler = SimpleNamespace(is_compiled=True, parameter_layouts=None,
                                                optimizer_parameter_layouts=None)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer") as build:
            callback = CheckpointerCallback(trainer)
            callback._pending_optimizer_restore = "/unused"
            build.return_value.load.side_effect = RuntimeError("broken optimizer checkpoint")
            with self.assertRaisesRegex(RuntimeError, "broken optimizer checkpoint"):
                callback._restore_bound_graph_optimizer()
            self.assertEqual(callback._pending_optimizer_restore, "/unused")
            with self.assertRaisesRegex(RuntimeError, "deferred graph optimizer restore"):
                callback._save_checkpoint(trainer.state)

    def test_surviving_worker_skips_initial_checkpoint_during_reentry(self) -> None:
        """Feature: Checkpoint initialization runs once per callback instance.

        Description: Load a checkpoint, advance live state, then reenter the same start callback.
        Expectation: Reentry does not load again or overwrite live state, independently of group generation.
        """
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, False)
            checkpointer = _FakeCheckpointer()
            with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer), \
                    patch(f"{_CALLBACK_MODULE}.initialize_optimizer_state", return_value=True):
                callback = CheckpointerCallback(trainer)
                with patch.object(checkpointer, "load", wraps=checkpointer.load) as load, \
                        patch(f"{_CALLBACK_MODULE}.is_recovery_reboot", return_value=False):
                    callback.on_train_begin(trainer.state)
                    trainer.state.global_step = 8
                    callback.on_train_begin(trainer.state)
                load.assert_called_once()
                self.assertEqual(trainer.state.global_step, 8)
                self.assertTrue(callback._initial_checkpoint_processed)

    def test_graph_reshard_hook_is_registered_once_after_restore(self) -> None:
        """A restored optimizer registers one post-compile reshard hook.

        Feature: Graph-mode optimizer-state resharding on resume.
        Description: Start a checkpoint callback whose trainer owns an uncompiled
            graph compiler and reenter the start hook.
        Expectation: The optimizer restore stays single-shot while exactly one
            reshard hook is queued for the lazy compile.
        """
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, False)
            hooks = []
            trainer.graph_compiler = SimpleNamespace(
                is_compiled=False,
                add_post_compile_hook=hooks.append,
            )
            checkpointer = _FakeCheckpointer()
            with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer), \
                    patch(f"{_CALLBACK_MODULE}.initialize_optimizer_state", return_value=True), \
                    patch(f"{_CALLBACK_MODULE}.get_device_rng_state", return_value=None), \
                    patch(f"{_CALLBACK_MODULE}.is_recovery_reboot", return_value=False):
                callback = CheckpointerCallback(trainer)
                callback.on_train_begin(trainer.state)
                callback.on_train_begin(trainer.state)
        self.assertEqual(len(hooks), 1)

    def test_initial_checkpoint_absence_is_processed_once(self) -> None:
        """Feature: An initial start without a checkpoint is still handled once.

        Description: Complete the start callback without a restore path and enter it again.
        Expectation: Path discovery is not repeated during recovery reentry.
        """
        trainer = self._build_trainer("/unused/checkpoints", False)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer"):
            callback = CheckpointerCallback(trainer)
            with patch.object(callback, "_resolve_restore_path", return_value=None) as resolve:
                callback.on_train_begin(trainer.state)
                callback.on_train_begin(trainer.state)
            resolve.assert_called_once()
            callback.checkpointer.load.assert_not_called()
            self.assertTrue(callback._initial_checkpoint_processed)

    def test_reentry_refreshes_time_deadline_without_loading_again(self) -> None:
        """Feature: Early return preserves normal time-based checkpoint initialization.

        Description: Enter the callback twice with time-based saving enabled and no restore path.
        Expectation: Initial path discovery runs once while the deadline refreshes on both entries.
        """
        trainer = self._build_trainer("/unused/checkpoints", False)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer"):
            callback = CheckpointerCallback(trainer)
            callback._save_time_interval_seconds = 60

            def _resolve() -> None:
                self.assertEqual(callback._next_time_save, 160.0)

            with (
                patch.object(callback, "_resolve_restore_path", side_effect=_resolve) as resolve,
                patch(f"{_CALLBACK_MODULE}.is_recovery_reboot", return_value=False) as reboot,
                patch(f"{_CALLBACK_MODULE}.time.monotonic", side_effect=[100.0, 200.0]),
            ):
                callback.on_train_begin(trainer.state)
                self.assertEqual(callback._next_time_save, 160.0)
                callback.on_train_begin(trainer.state)
                self.assertEqual(callback._next_time_save, 260.0)
            resolve.assert_called_once_with()
            reboot.assert_called_once_with()

    def test_failed_initial_checkpoint_can_be_retried(self) -> None:
        """Feature: Failed initialization is not marked as completed.

        Description: Fail path discovery, retry successfully without a checkpoint, then reenter again.
        Expectation: The failure propagates, the retry executes, and later calls skip loading.
        """
        trainer = self._build_trainer("/unused/checkpoints", False)
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer"):
            callback = CheckpointerCallback(trainer)
            with patch.object(callback, "_resolve_restore_path",
                              side_effect=[RuntimeError("restore failed"), None]) as resolve:
                with self.assertRaisesRegex(RuntimeError, "restore failed"):
                    callback.on_train_begin(trainer.state)
                self.assertFalse(callback._initial_checkpoint_processed)
                callback.on_train_begin(trainer.state)
                callback.on_train_begin(trainer.state)
            self.assertEqual(resolve.call_count, 2)
            self.assertTrue(callback._initial_checkpoint_processed)

    def test_replacement_skips_disk_restore_after_replica_rollback(self) -> None:
        """Feature: Checkpoint callback initialization on a replacement worker.

        Description: Run the original begin hook with a configured checkpoint after device repair.
        Expectation: Configuration logging executes without path discovery or disk load, preserving restored state.
        """
        trainer = self._build_trainer("/unused/checkpoints", True)
        trainer.state.global_step = 8
        checkpointer = MagicMock()
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer), \
                patch(f"{_CALLBACK_MODULE}.logger") as log:
            callback = CheckpointerCallback(trainer)
            with GroupRegistry() as registry, \
                    patch.object(callback, "_resolve_restore_path", return_value=None) as resolve:
                registry.reboot = True
                registry.sealed = True
                callback.on_train_begin(trainer.state)
            resolve.assert_not_called()
            self.assertTrue(callback._initial_checkpoint_processed)
            with patch.object(callback, "_resolve_restore_path") as resolve_again:
                callback.on_train_begin(trainer.state)
            resolve_again.assert_not_called()
        checkpointer.load.assert_not_called()
        self.assertEqual(trainer.state.global_step, 8)
        self.assertEqual(trainer.model.state_dict(), {"weight": 1})
        self.assertTrue(any(str(call.args[0]).startswith("Checkpoint configuration:")
                            for call in log.info.call_args_list))

    def test_global_row_cursor_reads_one_producing_rank(self) -> None:
        """A topology change only needs one canonical packing state."""
        trainer = self._build_trainer("checkpoint", True)
        trainer.mesh = SimpleNamespace(dp_size=4, cp_size=1, tp_size=2, pp_size=1, ep_size=1)
        trainer.dataloader_context = SimpleNamespace(tp_source_rank=1)
        trainer.train_dataloader = MagicMock(global_row_cursor=True)
        checkpointer = MagicMock()
        checkpointer.load_rank_dataloader_states.return_value = [{"consumed_rows": 8}]
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer):
            callback = CheckpointerCallback(trainer)
            saved = dict(callback._online_reader_layout(), dp=2)
            extra = {"global_step": 1, "online_reader_layout": saved}
            callback._restore_rank_data_state("checkpoint", {"extra_state": extra})
        checkpointer.load_rank_dataloader_states.assert_called_once_with("checkpoint", 1, range(1, 3, 2))
        self.assertEqual(extra["train_dataloader"], {"rank_states": [{"consumed_rows": 8}]})

    @staticmethod
    def _build_trainer(restore_from: str, restore_train_state: bool) -> SimpleNamespace:
        """Build the callback's minimal Trainer dependency surface."""
        checkpoint = CheckpointingConfig(
            save_ckpt=False,
            checkpoint_dir=restore_from,
            restore_from=restore_from,
            restore_optimizer=True,
            restore_train_state=restore_train_state,
        )
        return SimpleNamespace(
            mesh=None,
            config=SimpleNamespace(checkpoint=checkpoint, model_init_dtype=None),
            state=TrainerState(global_step=0, epoch=0),
            model=_FakeStateful({"weight": 1}),
            optimizer=_FakeStateful({"state": {}}),
            lr_scheduler=_FakeStateful({"last_epoch": 0}),
            # Deliberately unequal: train_steps counts optimizer steps per epoch,
            # the loader counts micro-batches, and only the former sets the
            # position. Deriving it from len(loader) would report (0, 7) below.
            train_dataloader=_FakeDataLoader(8),
            train_steps=4,
        )

    @staticmethod
    def _restore(trainer: SimpleNamespace, checkpointer: _FakeCheckpointer) -> Any:
        """Run the callback's restore hook and return the stubbed module logger."""
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer), \
                patch(f"{_CALLBACK_MODULE}.initialize_optimizer_state", return_value=True), \
                patch(f"{_CALLBACK_MODULE}.get_device_rng_state", return_value=None), \
                patch(f"{_CALLBACK_MODULE}.logger") as log:
            callback = CheckpointerCallback(trainer)
            callback.on_train_begin(trainer.state)
        return log

    def _reported_position(self, log: Any) -> Tuple[int, int, int]:
        """Return the (global_step, start_epoch, start_step) the success log reports.

        The log is the only consumer of the resume position now, so it is also the
        only place a test can observe it.
        """
        for call in log.info.call_args_list:
            if call.args and str(call.args[0]).startswith(_SUCCESS_LOG):
                return call.args[2], call.args[3], call.args[4]
        emitted = [str(call.args[0])[:40] for call in log.info.call_args_list if call.args]
        raise AssertionError(f"no {_SUCCESS_LOG!r} log was emitted, got={emitted}")

    def test_weights_only_restore_reports_a_fresh_position(self) -> None:
        """Load weights without the extra_state bundle and still report a position.

        Feature: Weights-only checkpoint restore.
        Description: Restore with ``restore_train_state=false``, the mode the checkpointer
            itself recommends when a checkpoint carries no training state.
        Expectation: The restore completes, the weights are applied, and it reports step 0
            rather than failing on state that only the extra_state path would produce.
        """
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, restore_train_state=False)
            checkpointer = _FakeCheckpointer()
            log = self._restore(trainer, checkpointer)

        self.assertIsNone(
            checkpointer.skeleton_seen,
            f"weights-only restore must not request an extra_state skeleton, "
            f"got={checkpointer.skeleton_seen!r}",
        )
        self.assertEqual(
            trainer.model.loaded,
            {"weight": 1},
            f"weights were not applied: expected={{'weight': 1}}, got={trainer.model.loaded!r}",
        )
        self.assertEqual(
            trainer.state.global_step,
            0,
            f"weights-only restore must leave progress fresh: expected=0, "
            f"got={trainer.state.global_step}",
        )
        reported = self._reported_position(log)
        self.assertEqual(
            reported,
            (0, 0, 0),
            f"weights-only restore must report a fresh position: expected=(0, 0, 0), got={reported}",
        )

    def test_train_state_restore_maps_the_step_onto_an_epoch_position(self) -> None:
        """Map a restored global step onto its epoch and offset within that epoch.

        Feature: Checkpoint restore of training progress.
        Description: Restore step 7 of epoch 1 with ``restore_train_state=true``, against a
            four-optimizer-step epoch fed by an eight-micro-batch loader.
        Expectation: Progress is restored, the reported position is the loop's own
            ``(state.epoch, global_step - epoch * train_steps)``, and the trainer gains no
            attribute carrying it.
        """
        with tempfile.TemporaryDirectory() as restore_from:
            trainer = self._build_trainer(restore_from, restore_train_state=True)
            checkpointer = _FakeCheckpointer(
                {
                    "global_step": 7,
                    "epoch": 1,
                    "lr_scheduler": {},
                    "train_dataloader": {"consumed_samples": 7},
                    "rng_state": {},
                }
            )
            log = self._restore(trainer, checkpointer)

        self.assertEqual(
            trainer.state.global_step,
            7,
            f"restored step mismatch: expected=7, got={trainer.state.global_step}",
        )
        reported = self._reported_position(log)
        self.assertEqual(
            reported,
            (7, 1, 3),
            f"reported resume position mismatch: expected=(7, 1, 3), got={reported}",
        )
        # The loops derive their own position from state, so a restore that also
        # parked it on the trainer would be reintroducing state nobody reads.
        carried = [name for name in ("start_epoch", "start_step") if hasattr(trainer, name)]
        self.assertEqual(
            carried,
            [],
            f"restore must not carry the resume position on the trainer, got={carried}",
        )

    def test_restore_uses_loader_owned_state_template(self) -> None:
        """Feature: Loader-owned checkpoint restoration.
        Description: Supply an optional loading template while toggling loader-state restoration.
        Expectation: The checkpointer receives the template only when loader restoration is enabled.
        """
        for restore_loader in (False, True):
            with self.subTest(restore_loader=restore_loader), tempfile.TemporaryDirectory() as restore_from:
                trainer = self._build_trainer(restore_from, restore_train_state=True)
                trainer.config.checkpoint.restore_dataloader_state = restore_loader
                template = {"_index_sampler_state": {"consumed_samples": None}}
                checkpointer = _FakeCheckpointer({"global_step": 1, "epoch": 0,
                                                 "train_dataloader": {"consumed_samples": 1}})
                with patch.object(trainer.train_dataloader, "state_dict_for_load", create=True,
                                  return_value=template) as load_template:
                    self._restore(trainer, checkpointer)
                expected = template if restore_loader else trainer.train_dataloader.state_dict()
                self.assertEqual(checkpointer.skeleton_seen["train_dataloader"], expected)
                self.assertEqual(load_template.call_count, int(restore_loader))


class TestCheckpointDataRestore(unittest.TestCase):
    """Require actual data restoration and preserve cumulative training metrics."""

    @staticmethod
    def _callback(loader: Any, restore_data: bool = True) -> Any:
        """Build a callback without distributed model initialization."""
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback._restore_dataloader_state = restore_data
        callback.trainer = SimpleNamespace(
            state=TrainerState(), train_dataloader=loader, lr_scheduler=None,
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]), mesh=None,
        )
        callback.trainer.environ_meter_callback = EnvironMeterCallback(callback.trainer)
        return callback

    def test_missing_or_unsupported_cursor_fails_before_progress_changes(self) -> None:
        """Feature: Strict resume.

        Description: Request absent or unloadable data state.

        Expectation: Resume fails instead of training from zero at a restored global step.
        """
        for saved in (None, {}, [], {"cursor": 2}):
            loader = object() if saved else _FakeDataLoader(10)
            with self.subTest(saved=saved):
                callback = self._callback(loader)
                with self.assertRaisesRegex(ValueError, "restore_dataloader_state=True"):
                    callback._apply_extra_state({"global_step": 2, "train_dataloader": saved})
                self.assertEqual(callback.trainer.state.global_step, 0)

    def test_non_owner_and_explicit_data_restart_remain_supported(self) -> None:
        """Feature: Ownership.

        Description: Restore without a local loader or cursor request.

        Expectation: Non-owning model ranks and intentional data restarts remain valid.
        """
        for loader, restore_data in ((None, True), (_FakeDataLoader(10), False)):
            with self.subTest(restore_data=restore_data, loader=loader):
                callback = self._callback(loader, restore_data)
                with patch(f"{_CALLBACK_MODULE}.set_device_rng_state"):
                    callback._apply_extra_state({"global_step": 2})
                self.assertEqual(callback.trainer.state.global_step, 2)

    @patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_device_type", return_value="cpu")
    @patch("hyper_parallel.trainer.callbacks.environ_meter_callback.get_world_size_safe", return_value=1)
    def test_metrics_roundtrip_continues_at_48_samples(self, mock_world: Any, mock_device: Any) -> None:
        """Feature: Metric resume.

        Description: Save forty samples and consume eight more.

        Expectation: The resumed metric reports forty-eight instead of restarting at eight.
        """
        del mock_world, mock_device
        source = self._callback(_FakeDataLoader(10))
        source.trainer.environ_meter_callback.load_state_dict({"consumed_samples": 40, "consumed_tokens": 80})
        with patch(f"{_CALLBACK_MODULE}.get_device_rng_state", return_value=None):
            extra = source._collect_extra_state(TrainerState(global_step=5))
        target = self._callback(_FakeDataLoader(10))
        with patch(f"{_CALLBACK_MODULE}.set_device_rng_state"):
            target._apply_extra_state(extra)
        meter = target.trainer.environ_meter_callback
        state = target.trainer.state
        meter.on_step_begin(state)
        meter.on_micro_step_begin(state, {"input_ids": torch.ones(8, 2, dtype=torch.long),
                                         "labels": torch.ones(8, 2, dtype=torch.long)})
        meter.on_step_end(state, loss=1.0, loss_dict={}, grad_norm=1.0)
        self.assertEqual(target.trainer.step_env_metrics["data/consumed_samples"], 48)
        self.assertGreater(meter.state_dict()["consumed_tokens"], 80)

    def test_old_checkpoint_reports_missing_cumulative_metrics(self) -> None:
        """Feature: Legacy metrics.

        Description: Restore a checkpoint without metric counters.

        Expectation: The lack of historical metric state is explicitly reported.
        """
        callback = self._callback(_FakeDataLoader(10))
        with patch(f"{_CALLBACK_MODULE}.logger") as logger, \
                patch(f"{_CALLBACK_MODULE}.set_device_rng_state"):
            callback._apply_extra_state({"global_step": 5, "train_dataloader": {"consumed_samples": 40}})
        logger.warning.assert_called_once()
        self.assertEqual(callback.trainer.environ_meter_callback.state_dict()["consumed_samples"], 0)


class TestCheckpointerCallbackAsyncFailure(unittest.TestCase):
    """Verify when a failed asynchronous save reaches the training loop."""

    def test_step_end_reports_a_failed_async_save_before_the_next_save(self) -> None:
        """Raise a failed async save at the next step, not at the next save.

        Feature: Early reporting of a failed asynchronous save.
        Description: End a step that the save cadence does not land on, while an async
            save has already failed.
        Expectation: The step raises that failure, so a long ``save_steps`` interval
            cannot spend thousands of steps on a run whose checkpoint is already lost.
        """
        checkpointer = _FakeCheckpointer()
        trainer = SimpleNamespace(
            mesh=None,
            config=SimpleNamespace(
                checkpoint=CheckpointingConfig(
                    save_ckpt=True,
                    save_steps=1000,
                    checkpoint_dir="unused",
                    is_async=True,
                ),
                model_init_dtype=None,
            ),
            state=TrainerState(global_step=7, epoch=0),
        )
        with patch(f"{_CALLBACK_MODULE}.build_checkpointer", return_value=checkpointer):
            callback = CheckpointerCallback(trainer)

        checkpointer.async_failure = OSError("No space left on device")
        with self.assertRaises(OSError) as ctx:
            callback.on_step_end(trainer.state)
        self.assertIn(
            "No space left on device",
            str(ctx.exception),
            f"the async failure must reach the training loop, got={ctx.exception!r}",
        )

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.set_device_rng_state")
    def test_train_state_restore_can_replay_from_configured_data_start(
            self,
            mock_set_device_rng_state: MagicMock,
    ) -> None:
        """Warm-start restore keeps progress and RNG without loading the cursor."""
        dataloader = MagicMock()
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback._restore_dataloader_state = False
        callback.trainer = SimpleNamespace(
            state=TrainerState(),
            train_dataloader=dataloader,
            train_steps=4,
            lr_scheduler=None,
        )

        callback._apply_extra_state({
            "global_step": 1,
            "epoch": 0,
            "lr_scheduler": None,
            "train_dataloader": {"cursor": 7},
            "rng_state": {},
        })

        self.assertEqual(callback.trainer.state.global_step, 1)
        dataloader.load_state_dict.assert_not_called()
        mock_set_device_rng_state.assert_called_once_with(None)


class _FakeExternalState:
    """Minimal host external-state surface the callback interacts with."""

    def checkpoint_backend_options(self) -> Dict[str, Any]:
        """Leave storage selection to the ordinary backend in these callback tests."""
        return {}


class _FakeMixedPrecision:
    """Stand-in for MixedPrecisionOptimizer isinstance checks."""

    def __init__(self) -> None:
        """Track main-parameter reloads."""
        self.reloads = 0

    def reload_model_params(self) -> None:
        """Count each main-parameter reload."""
        self.reloads += 1


def _external_trainer(checkpoint: CheckpointingConfig, pp_size: int = 1) -> SimpleNamespace:
    """Build the trainer surface the callback's external paths read."""
    return SimpleNamespace(
        mesh=SimpleNamespace(pp_size=pp_size),
        config=SimpleNamespace(checkpoint=checkpoint, model_init_dtype=None),
        state=TrainerState(global_step=0, epoch=0),
        model=_FakeStateful({"dense": 1, "host": 2}),
        optimizer=_FakeStateful({"state": {}}),
        lr_scheduler=_FakeStateful({"last_epoch": 0}),
        train_dataloader=None,
        data_iterator=None,
        model_integration=None,
        train_steps=4,
    )


def _bare_callback(trainer: SimpleNamespace) -> Any:
    """Create a callback without __init__ for direct method-level checks."""
    callback = CheckpointerCallback.__new__(CheckpointerCallback)
    callback.trainer = trainer
    callback._pending_optimizer_restore = None
    callback._pending_optimizer_load_plan = None
    callback._pending_scheduler_state = None
    callback._is_peft = False
    callback._is_async = False
    callback._save_ckpt = True
    callback._save_optimizer = True
    callback._save_train_state = True
    callback._save_extra_state_per_rank = True
    callback._checkpoint_dir = "unused"
    callback._save_total_limit = None
    callback._save_hf_weights = False
    callback._restore_optimizer = True
    callback._restore_train_state = False
    callback.checkpointer = MagicMock()
    return callback


class TestCheckpointerCallbackExternalConfiguration(unittest.TestCase):
    """Host state follows the same checkpoint configuration as ordinary model state."""

    def test_external_state_does_not_restrict_checkpoint_modes(self) -> None:
        """Accept independent save and restore options, PEFT, async and shared extra state."""
        cases = (
            {},
            {"is_async": True},
            {"is_peft": True},
            {"save_optimizer": False},
            {"save_train_state": False},
            {"save_optimizer": False, "save_train_state": False},
            {"restore_from": "x", "restore_optimizer": False},
            {"restore_from": "x", "restore_train_state": False},
            {"save_extra_state_per_rank": False},
        )
        for options in cases:
            with self.subTest(options=options), patch(f"{_CALLBACK_MODULE}.build_checkpointer") as build:
                config = CheckpointingConfig(**options)
                trainer = _external_trainer(config, pp_size=2)
                trainer.model._hp_external_state = _FakeExternalState()
                callback = CheckpointerCallback(trainer)
                self.assertEqual(callback._is_async, config.is_async)
                self.assertEqual(callback._is_peft, config.is_peft)
                self.assertEqual(callback._save_optimizer, config.save_optimizer)
                self.assertEqual(callback._save_train_state, config.save_train_state)
                self.assertEqual(callback._restore_optimizer, config.restore_optimizer)
                self.assertEqual(callback._restore_train_state, config.restore_train_state)
                self.assertEqual(build.call_args.kwargs["extra_state_per_rank"], config.save_extra_state_per_rank)


class TestModelStateDictExternal(unittest.TestCase):
    """Host keys take the same model state path as dense keys."""

    def test_external_parameters_are_retained(self) -> None:
        callback = _bare_callback(_external_trainer(CheckpointingConfig()))
        self.assertEqual(callback._model_state_dict(), {"dense": 1, "host": 2})


class TestLoadOptimizerPayloadExternal(unittest.TestCase):
    """Dense optimizer restore with external-state priming."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
    def test_quantized_restore_skeleton_owns_main_weights(self) -> None:
        """Feature: Preserve loaded FP32 main weights while loading model weights.

        Description: Build the restore template, then simulate BF16 model copy-back.
        Expectation: The template retains FP32 values independently of live main weights.
        """
        main = torch.tensor([1.0001], dtype=torch.float32)
        trainer = _external_trainer(CheckpointingConfig())
        trainer.model.parameters = lambda: iter([SimpleNamespace(_hp_fsdp_extension=True)])
        trainer.optimizer = _FakeStateful({
            MIXED_PRECISION_OPTIMIZER_STATE_KEY: {FP32_MAIN_PARAM_STATE_KEY: {"dense": main}},
        })
        callback = _bare_callback(trainer)
        with patch(f"{_CALLBACK_MODULE}.initialize_optimizer_state", return_value=True):
            state, _ = callback._build_restore_skeleton("unused")
        saved = state["optimizer"][MIXED_PRECISION_OPTIMIZER_STATE_KEY][FP32_MAIN_PARAM_STATE_KEY]["dense"]
        main.copy_(main.to(torch.bfloat16))
        torch.testing.assert_close(saved, torch.tensor([1.0001]), rtol=0, atol=0)
        self.assertFalse(torch.equal(saved, main))

    def test_weights_only_reload_restores_main_params(self) -> None:
        """Without optimizer leaves, mixed-precision main params are reloaded."""
        callback = _bare_callback(_external_trainer(CheckpointingConfig()))
        mixed = _FakeMixedPrecision()
        callback.trainer.optimizer = [mixed]
        with patch(f"{_CALLBACK_MODULE}.MixedPrecisionOptimizer", _FakeMixedPrecision):
            callback._load_optimizer_payload({"model": {}}, [])
        self.assertEqual(mixed.reloads, 1)


class TestRestoreModelPayload(unittest.TestCase):
    """All ordinary model keys, including Host tables, are required."""

    def test_strict_module_loading_rejects_missing_host_weight(self) -> None:
        callback = _bare_callback(_external_trainer(CheckpointingConfig()))
        callback.trainer.model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(RuntimeError, "Missing key"):
            callback._restore_model_payload({"weight": torch.ones(2, 2)})

    def test_weights_only_uses_optimizer_reload_interface(self) -> None:
        callback = _bare_callback(_external_trainer(CheckpointingConfig()))
        optimizer = _FakeMixedPrecision()
        callback.trainer.optimizer = optimizer
        callback._load_optimizer_payload({"model": {}}, [])
        self.assertEqual(optimizer.reloads, 1)


class TestHuggingFaceCheckpointCallback(unittest.TestCase):
    """Verify DCP and Hugging Face checkpoint orchestration."""

    def test_yaml_async_coordination_reaches_dcp_api(self) -> None:
        """YAML selects Gloo or storage through the callback and real checkpointer."""
        for setting, expected in (("", False), ("use_gloo: false\n", False), ("use_gloo: true\n", True)):
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as directory:
                config = resolve_component(
                    yaml.safe_load("is_async: true\nsave_extra_state_per_rank: false\n" + setting),
                    annotation=CheckpointingConfig,
                    path="$.checkpoint",
                )
                callback = CheckpointerCallback(self._build_trainer(config))
                with patch("hyper_parallel.components.checkpoint.dcp_checkpointer._barrier"), \
                        patch("hyper_parallel.components.checkpoint.dcp_checkpointer._empty_cache"), \
                        patch("hyper_parallel.components.checkpoint.dcp_checkpointer.dcp_async_save") as save:
                    callback.checkpointer.save(directory, {"model": {"weight": 1}}, global_step=1, save_async=True)
                actual = save.call_args.kwargs["use_gloo"]
                self.assertEqual(actual, expected, f"Expected use_gloo={expected}, got {actual}")

    def test_yaml_partial_load_mode_reaches_restore_planner(self) -> None:
        """Validate namespace choices and pass the selected policy through the Trainer backend."""
        self.assertEqual(CheckpointingConfig().partial_load_mode, "none")
        for mode in ("none", "model", "optimizer", "all"):
            with self.subTest(mode=mode):
                config = resolve_component(yaml.safe_load(f"partial_load_mode: {mode}"),
                                           annotation=CheckpointingConfig, path="$.checkpoint")
                callback = CheckpointerCallback(self._build_trainer(config))
                with patch("hyper_parallel.components.checkpoint.dcp_checkpointer.dcp_load") as restore, \
                        patch("hyper_parallel.components.checkpoint.dcp_checkpointer._barrier"):
                    callback.checkpointer.load("unused", {"model": {}})
                self.assertEqual(restore.call_args.kwargs["planner"].partial_load_mode, mode)
        for invalid in ("true", "null", "invalid"):
            with self.subTest(invalid=invalid), self.assertRaises(ConfigResolutionError):
                resolve_component(yaml.safe_load(f"partial_load_mode: {invalid}"),
                                  annotation=CheckpointingConfig, path="$.checkpoint")

    def test_yaml_consistency_switch_reaches_sync_and_async_save_planners(self) -> None:
        """One typed switch controls the same DCP checks for either persistence path."""
        self.assertFalse(CheckpointingConfig().dcp_consistency_check)
        for enabled in (False, True):
            for asynchronous in (False, True):
                with self.subTest(enabled=enabled, asynchronous=asynchronous), \
                        tempfile.TemporaryDirectory() as directory:
                    config = resolve_component(
                        yaml.safe_load(f"dcp_consistency_check: {str(enabled).lower()}\n"
                                       f"is_async: {str(asynchronous).lower()}\n"
                                       "save_extra_state_per_rank: false\n"),
                        annotation=CheckpointingConfig, path="$.checkpoint",
                    )
                    callback = CheckpointerCallback(self._build_trainer(config))
                    with patch("hyper_parallel.components.checkpoint.dcp_checkpointer._barrier"), \
                            patch("hyper_parallel.components.checkpoint.dcp_checkpointer._empty_cache"), \
                            patch("hyper_parallel.components.checkpoint.dcp_checkpointer.dcp_save") as sync_save, \
                            patch("hyper_parallel.components.checkpoint.dcp_checkpointer.dcp_async_save") as async_save:
                        callback.checkpointer.save(directory, {"model": {"weight": torch.ones(2)}},
                                                   global_step=1, save_async=asynchronous)
                    save = async_save if asynchronous else sync_save
                    self.assertEqual(save.call_args.kwargs["enable_consistency_check"], enabled)
        with self.assertRaisesRegex(ConfigResolutionError, "dcp_consistency_check"):
            resolve_component(yaml.safe_load('dcp_consistency_check: "yes"'),
                              annotation=CheckpointingConfig, path="$.checkpoint")

    def test_yaml_rejects_invalid_async_coordination(self) -> None:
        """Reject a string backend flag instead of silently treating it as true."""
        with self.assertRaisesRegex(ConfigResolutionError, "use_gloo"):
            resolve_component(
                yaml.safe_load("use_gloo: storage"), annotation=CheckpointingConfig, path="$.checkpoint",
            )

    @staticmethod
    def _build_trainer(checkpoint_config: CheckpointingConfig) -> SimpleNamespace:
        """Build the minimum Trainer surface consumed by the callback."""
        model = MagicMock(spec=["state_dict"])
        model.state_dict.return_value = {"weight": MagicMock()}
        tokenizer = MagicMock()
        return SimpleNamespace(
            config=SimpleNamespace(checkpoint=checkpoint_config),
            mesh=None,
            model=model,
            optimizer=None,
            lr_scheduler=None,
            train_dataloader=None,
            tokenizer=tokenizer,
            processor=None,
            chat_template=None,
            train_steps=1,
        )

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_async_save_interrupted_before_return_keeps_previous_marker(self, build_checkpointer: MagicMock) -> None:
        """Feature: Async deduplication. Description: Interrupt save before it returns.
        Expectation: The marker stays unchanged, allowing this step to be retried.
        """
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config = CheckpointingConfig(
                save_ckpt=True,
                is_async=True,
                checkpoint_dir=checkpoint_dir,
                save_optimizer=False,
                save_train_state=False,
            )
            trainer = self._build_trainer(config)
            callback = CheckpointerCallback(trainer)

            def interrupted(*args, **kwargs):
                del args, kwargs
                self.assertEqual(callback._last_saved_step, -1)
                raise RuntimeError("FORCE STOP")

            build_checkpointer.return_value.save.side_effect = interrupted
            with self.assertRaisesRegex(RuntimeError, "FORCE STOP"):
                callback._save_checkpoint(TrainerState(global_step=8))
            self.assertEqual(callback._last_saved_step, -1)

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_async_save_timing_does_not_add_a_wait(self, build_checkpointer: MagicMock) -> None:
        """Async DCP logs one host interval without waiting for persistence just to time it."""
        config = CheckpointingConfig(is_async=True, save_optimizer=False, save_train_state=False)
        callback = CheckpointerCallback(self._build_trainer(config))
        with patch(f"{_CALLBACK_MODULE}.get_timers", return_value=Timers(enabled=True)), \
                self.assertLogs("hyper_parallel.trainer.runtime.timers") as logs:
            callback._save_checkpoint(TrainerState(global_step=1))  # pylint: disable=protected-access
        self.assertEqual(len(logs.output), 1)
        self.assertIn("phase=checkpoint_save", logs.output[0])
        build_checkpointer.return_value.maybe_wait_for_async_save.assert_not_called()
        self.assertTrue(build_checkpointer.return_value.save.call_args.kwargs["save_async"])

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.CheckpointManager")
    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_step_save_writes_dcp_and_hf_weights(
            self, build_checkpointer: MagicMock, checkpoint_manager: MagicMock
    ) -> None:
        """A scheduled save should persist DCP first and then export HF weights."""
        dcp = build_checkpointer.return_value
        checkpoint_manager.return_value.save_pretrained.return_value = True

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config = CheckpointingConfig(
                save_ckpt=True,
                save_hf_weights=True,
                checkpoint_dir=checkpoint_dir,
                save_steps=1,
                save_epochs=0,
                save_optimizer=False,
                save_train_state=False,
            )
            trainer = self._build_trainer(config)
            callback = CheckpointerCallback(trainer)
            state = TrainerState(global_step=1)
            with patch(f"{_CALLBACK_MODULE}.get_timers", return_value=Timers(enabled=True)), \
                    self.assertLogs("hyper_parallel.trainer.runtime.timers") as logs:
                callback.on_step_end(state)
                callback.on_train_end(state)
            self.assertEqual(len(logs.output), 1)
            self.assertIn("phase=checkpoint_save", logs.output[0])

            step_dir = os.path.join(checkpoint_dir, "global_step_1")
            dcp.save.assert_called_once()
            self.assertEqual(dcp.maybe_wait_for_async_save.call_count, 2)
            checkpoint_manager.return_value.save_pretrained.assert_called_once_with(
                os.path.join(step_dir, "hf_ckpt")
            )
            trainer.tokenizer.save_pretrained.assert_called_once_with(
                os.path.join(step_dir, "hf_ckpt")
            )

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.CheckpointManager")
    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_train_end_supports_hf_only_export(
            self, build_checkpointer: MagicMock, checkpoint_manager: MagicMock
    ) -> None:
        """A restored run may export HF weights without writing another DCP."""
        dcp = build_checkpointer.return_value
        checkpoint_manager.return_value.save_pretrained.return_value = True

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config = CheckpointingConfig(
                save_ckpt=False,
                save_hf_weights=True,
                checkpoint_dir=checkpoint_dir,
            )
            trainer = self._build_trainer(config)
            callback = CheckpointerCallback(trainer)
            with patch(f"{_CALLBACK_MODULE}.get_timers", return_value=Timers(enabled=True)), \
                    self.assertLogs("hyper_parallel.trainer.runtime.timers") as logs:
                callback.on_train_end(TrainerState(global_step=7))
            self.assertEqual(len(logs.output), 1)
            self.assertIn("phase=checkpoint_save", logs.output[0])

            dcp.save.assert_not_called()
            checkpoint_manager.return_value.save_pretrained.assert_called_once_with(
                os.path.join(checkpoint_dir, "global_step_7", "hf_ckpt")
            )

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_peft_hf_export_is_rejected(self, build_checkpointer: MagicMock) -> None:
        """PEFT export must not silently write an invalid full-model checkpoint."""
        config = CheckpointingConfig(
            save_ckpt=True,
            save_hf_weights=True,
            is_peft=True,
        )
        trainer = self._build_trainer(config)

        with self.assertRaisesRegex(ValueError, "does not yet support PEFT"):
            CheckpointerCallback(trainer)
        build_checkpointer.assert_not_called()

    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.CheckpointManager")
    @patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer")
    def test_pretokenized_dataset_exports_weights_without_tokenizer_assets(
            self, build_checkpointer: MagicMock, checkpoint_manager: MagicMock
    ) -> None:
        """Offline token IDs need no tokenizer files, but must still allow HF weight export."""
        checkpoint_manager.return_value.save_pretrained.return_value = True
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config = CheckpointingConfig(
                save_ckpt=False, save_hf_weights=True, checkpoint_dir=checkpoint_dir,
            )
            trainer = self._build_trainer(config)
            trainer.tokenizer = AutoTokenizer.from_pretrained(
                "offline", tokenizer_type="pretokenized", vocab_size=64, eod_token_id=2,
            )
            callback = CheckpointerCallback(trainer)
            state = TrainerState(global_step=2)
            callback.on_train_end(state)
            callback.on_train_end(state)
            checkpoint_manager.return_value.save_pretrained.assert_called_once_with(
                os.path.join(checkpoint_dir, "global_step_2", "hf_ckpt")
            )
            build_checkpointer.return_value.save.assert_not_called()


def _replica_muon(optimizer_type=Muon):
    """Provide one authoritative and one checkpoint-only momentum copy."""
    owner = torch.nn.Parameter(torch.ones(2, 2))
    replica = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = optimizer_type([owner, replica])
    records = [ParamRecord(0, owner), ParamRecord(1, replica)]
    assignment = HSDPGroupAssignment(
        owned_records=records[:1], all_records=records,
        owner_by_index={0: (0,), 1: (1,)},
        replicate_group_ranks=(0,), replicate_sizes=(2,),
    )
    optimizer._hsdp_assignment_batches = {
        0: {"batch_groups": [{"sub_batches": [assignment]}]},
    }
    optimizer.state[owner]["momentum_buffer"] = torch.ones_like(owner)
    optimizer.state[replica]["momentum_buffer"] = torch.full_like(replica, 2)
    return optimizer, owner, replica, assignment


def _callback(optimizer):
    """Reuse the trainer fixture for optimizer snapshot lifecycle checks."""
    trainer = _external_trainer(CheckpointingConfig())
    trainer.optimizer = optimizer
    callback = _bare_callback(trainer)
    callback._save_train_state = False
    callback._last_saved_step = -1
    callback._model_state_dict = lambda: {"ephemeral": torch.ones(2)}
    return callback


class TestMuonCheckpointState(unittest.TestCase):
    """Snapshotting separates writer state from live Muon replica cleanup."""

    def test_save_releases_copies_after_snapshotting_without_waiting(self) -> None:
        """A staged payload survives cleanup and subsequent owner updates."""
        for save_async in (False, True):
            with self.subTest(save_async=save_async):
                self._check_snapshot_cleanup(save_async)

    def _check_snapshot_cleanup(self, save_async: bool) -> None:
        """Give each save mode its own writer state and callbacks."""
        optimizer, owner, replica, _ = _replica_muon()
        callback = _callback(optimizer)
        callback._is_async = save_async
        staged, payload_ref = [], []

        def _write(_: str, payload: Dict[str, Any], **_kwargs: Any) -> None:
            self.assertIn(replica, optimizer.state)
            payload_ref.append(weakref.ref(payload["model"]["ephemeral"]))
            staged.append(build_staged_state_dict(payload))

        callback.checkpointer = SimpleNamespace(
            save=_write, maybe_wait_for_async_save=MagicMock(),
        )
        momentum = optimizer.state[owner]["momentum_buffer"]
        callback._save_checkpoint(TrainerState(global_step=3))
        self.assertIsNone(payload_ref[0]())
        self.assertNotIn(replica, optimizer.state)
        self.assertIs(optimizer.state[owner]["momentum_buffer"], momentum)
        callback.checkpointer.maybe_wait_for_async_save.assert_not_called()
        momentum.add_(10)
        for index, expected in ((0, 1), (1, 2)):
            torch.testing.assert_close(
                staged[0]["optimizer"]["state"][index]["momentum_buffer"],
                torch.full_like(owner, expected),
            )

    def test_failed_save_keeps_live_replica_state(self) -> None:
        """No successful snapshot handoff occurs when save raises."""
        optimizer, _, replica, _ = _replica_muon()
        callback = _callback(optimizer)
        callback.checkpointer.save.side_effect = OSError("save failed")
        with self.assertRaisesRegex(OSError, "save failed"):
            callback._save_checkpoint(TrainerState(global_step=3))
        self.assertIn(replica, optimizer.state)

    def test_restore_cleans_after_apply_and_uses_external_dense_target(self) -> None:
        """All restore consumers finish before ordinary or external dense cleanup."""
        for external_state in (False, True):
            with self.subTest(external_state=external_state):
                self._check_restore_cleanup(external_state)

    def _check_restore_cleanup(self, external_state: bool) -> None:
        """Give each restore mode its own optimizer and consumers."""
        optimizer, owner, replica, _ = _replica_muon()
        outer = SimpleNamespace(chained_optimizers=[optimizer]) if external_state else optimizer
        callback = _callback(outer)
        callback._resolve_restore_path = lambda: "ckpt"
        callback._build_restore_skeleton = lambda *_args, **_kwargs: ({"model": {}}, [outer])
        callback._resume_position = lambda: (0, 0)
        external = _FakeExternalState() if external_state else None
        callback._apply_restored_payload = lambda *_args: self.assertIn(replica, optimizer.state)
        callback.trainer.model._hp_external_state = external
        with patch(f"{_CALLBACK_MODULE}.empty_cache"):
            callback._load_checkpoint()
        self.assertIn(owner, optimizer.state)
        self.assertNotIn(replica, optimizer.state)

    def test_external_save_cleans_the_actual_dense_target(self) -> None:
        """An opaque host coordinator exposes its ordinary dense Muon explicitly."""
        optimizer, owner, replica, _ = _replica_muon()
        callback = _callback(SimpleNamespace(state_dict=optimizer.state_dict, chained_optimizers=[optimizer]))
        external = _FakeExternalState()
        callback.trainer.model._hp_external_state = external
        callback._save_checkpoint(TrainerState(global_step=3))
        self.assertIn(owner, optimizer.state)
        self.assertNotIn(replica, optimizer.state)

    def test_frozen_parameter_without_an_owner_keeps_restored_momentum(self) -> None:
        """An absent assignment is not evidence that a frozen state is a replica."""
        optimizer, frozen, replica, assignment = _replica_muon()
        frozen.requires_grad_(False)
        assignment.owner_by_index = build_owner_by_size(assignment.all_records, assignment.replicate_sizes)
        assignment.replicate_group_ranks = (1,)
        self.assertNotIn(0, assignment.owner_by_index)
        self.assertFalse(assignment.is_owned(assignment.all_records[1]))
        momentum = optimizer.state[frozen]["momentum_buffer"]
        _cleanup_muon_checkpoint_state(optimizer)
        self.assertIs(optimizer.state[frozen]["momentum_buffer"], momentum)
        self.assertNotIn(replica, optimizer.state)

    def test_subclasses_and_unknown_wrappers_keep_their_lifecycle(self) -> None:
        """Only exact native Muon leaves are cleaned by this helper."""
        class ExtendedMuon(Muon):
            """Custom state lifetimes are outside ordinary Muon cleanup."""

        for optimizer_type in (Muon, ExtendedMuon):
            optimizer, _, replica, _ = _replica_muon(optimizer_type)
            target = SimpleNamespace(optimizer=optimizer) if optimizer_type is Muon else optimizer
            _cleanup_muon_checkpoint_state(target)
            self.assertIn(replica, optimizer.state)

    def test_mixed_precision_chain_preserves_owner_and_adam_state(self) -> None:
        """Reuse existing wrapper traversal without touching Adam or owner values."""
        optimizer, owner, replica, _ = _replica_muon()
        model = torch.nn.Module()
        model.register_parameter("owner", owner)
        model.register_parameter("replica", replica)
        bias = torch.nn.Parameter(torch.ones(1))
        model.register_parameter("bias", bias)
        adam = torch.optim.AdamW([bias])
        adam.state[bias]["exp_avg"] = torch.ones(1)
        momentum = optimizer.state[owner]["momentum_buffer"]
        exp_avg = adam.state[bias]["exp_avg"]
        chain = ChainedOptimizer(model, {"muon": optimizer, "adamw": adam})
        assignments = optimizer._hsdp_assignment_batches
        wrapped = Float16OptimizerWithFloat16Params(chain, model)
        optimizer._hsdp_assignment_batches = assignments
        _cleanup_muon_checkpoint_state(wrapped)
        self.assertIs(optimizer.state[owner]["momentum_buffer"], momentum)
        self.assertNotIn(replica, optimizer.state)
        self.assertIs(adam.state[bias]["exp_avg"], exp_avg)


if __name__ == "__main__":
    unittest.main()
