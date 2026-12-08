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
"""Unit tests for when the DCP checkpointer publishes its latest-checkpoint pointer."""

import os
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.components.checkpoint.dcp_checkpointer import (
    LATEST_CHECKPOINT_FILE,
    STEP_PREFIX,
    DistributedCheckpointer,
    _ModelStrictLoadPlanner,
    initialize_optimizer_state,
)
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.core.distributed_checkpoint import load as dcp_load, save as dcp_save
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer

_CHECKPOINTER_MODULE = "hyper_parallel.components.checkpoint.dcp_checkpointer"


class TestOptimizerStateInitialization(unittest.TestCase):
    """Inactive optimizer leaves do not prevent active moments from being restored."""

    def test_inactive_leaf_does_not_block_trainable_muon(self) -> None:
        """Empty and frozen leaves need no allocation, while Muon still gets momentum."""
        for inactive in ("empty", "frozen"):
            with self.subTest(inactive=inactive):
                model = torch.nn.Linear(4, 4)
                muon = Muon([model.weight], lr=0.01)
                adamw = AdamW([model.bias] if inactive == "frozen" else [{"params": []}], lr=0.01)
                if inactive == "frozen":
                    model.bias.requires_grad_(False)
                optimizer = ChainedOptimizer(model, {"muon": muon, "adamw": adamw})
                optimizer.defer_parameter_binding()
                optimizer.bind_parameter_layouts(None)
                with patch.object(muon, "step") as muon_step, patch.object(adamw, "step") as adamw_step:
                    self.assertTrue(initialize_optimizer_state(optimizer))
                muon_step.assert_not_called()
                adamw_step.assert_not_called()
                self.assertFalse(adamw.state)
                torch.testing.assert_close(muon.state[model.weight]["momentum_buffer"],
                                           torch.zeros_like(model.weight), rtol=0, atol=0)

    def test_fully_inactive_optimizer_needs_no_state(self) -> None:
        """An optimizer with no trainable parameters is ready without a dummy step."""
        for params in ([], [torch.nn.Parameter(torch.ones(2), requires_grad=False)]):
            with self.subTest(empty=not params):
                optimizer = AdamW([{"params": params}], lr=0.01)
                with patch.object(optimizer, "step") as step:
                    self.assertTrue(initialize_optimizer_state(optimizer))
                step.assert_not_called()
                self.assertFalse(optimizer.state)

    def test_inactive_leaf_does_not_hide_active_initialization_failure(self) -> None:
        """Existing gradients still block priming when an inactive leaf is also present."""
        model = torch.nn.Linear(4, 4)
        muon = Muon([model.weight], lr=0.01)
        empty = AdamW([{"params": []}], lr=0.01)
        optimizer = ChainedOptimizer(model, {"muon": muon, "empty": empty})
        model.weight.grad = torch.ones_like(model.weight)
        self.assertFalse(initialize_optimizer_state(optimizer))
        self.assertFalse(muon.state)
        torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight), rtol=0, atol=0)


class _SingleProcessCheckpointTest(unittest.TestCase):
    """Read and write native DCP files without setting up a process group."""

    def setUp(self) -> None:
        """Exercise checkpoint files without creating a distributed process group."""
        for target, kwargs in (
            ("torch.distributed.get_rank", {"return_value": 0}),
            ("torch.distributed.get_world_size", {"return_value": 1}),
            ("torch.distributed.barrier", {}),
        ):
            patcher = patch(target, **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)


class TestPartialOptimizerRestore(_SingleProcessCheckpointTest):
    """Partial loading preserves initialized slots and ignores unrequested saved keys."""

    def test_partial_optimizer_payload_preserves_missing_slots(self) -> None:
        """Feature: Existing partial optimizer loading semantics.

        Description: Read real DCP files with absent, partial or extra optimizer state.
        Expectation: Available requested slots load; absent slots keep their initial values.
        """
        for variant in ("absent", "partial", "extra"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                saved = {"model": {"weight": torch.ones(2)}}
                if variant != "absent":
                    saved["optimizer"] = {"momentum": torch.full((2,), 3.0)}
                if variant == "extra":
                    saved["optimizer"]["unrequested"] = torch.full((2,), 7.0)
                dcp_save(saved, checkpoint_id=directory, no_dist=True)
                payload = {"optimizer": {"momentum": torch.zeros(2), "missing": torch.zeros(2)}}
                dcp_load(payload, checkpoint_id=directory, no_dist=True,
                     planner=_ModelStrictLoadPlanner(strict_model=False))
                torch.testing.assert_close(payload["optimizer"]["momentum"],
                                           torch.full((2,), 0.0 if variant == "absent" else 3.0), rtol=0, atol=0)
                torch.testing.assert_close(payload["optimizer"]["missing"], torch.zeros(2), rtol=0, atol=0)
                self.assertNotIn("unrequested", payload["optimizer"])


class TestPipelineOptimizerGroups(_SingleProcessCheckpointTest):
    """Restore actual PyTorch FQN optimizer states across both DCP group encodings."""

    @staticmethod
    def _optimizer(groups, flat):
        model = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2, bias=False)
                                     for names, _ in groups for name in names})
        configured = [{"params": [model[name].weight for name in names], "lr": lr, "step": 0}
                      for names, lr in groups]
        adam = torch.optim.AdamW(configured, foreach=False, fused=False)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        adam.step()
        return ChainedOptimizer(model, {"adam": adam}, flatten=flat)

    @staticmethod
    def _restore(directory, optimizer):
        payload = {"optimizer": optimizer.state_dict()}
        dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
        optimizer.load_state_dict(payload["optimizer"])

    def test_both_formats_restore_local_members_and_all_group_fields(self):
        for flat_source in (True, False):
            with self.subTest(flat_source=flat_source), tempfile.TemporaryDirectory() as directory:
                members = [(("a", "b"), 0.03), (("c", "d"), 0.07)]
                source = self._optimizer(members, flat_source)
                for number, group in enumerate(source.param_groups):
                    group.update(step=7, eps=0.01 * (number + 1), betas=(0.8, 0.91), weight_decay=0.17)
                    for parameter in group["params"]:
                        source.optimizer.state[parameter]["exp_avg"].fill_(number + 3)
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                # Local groups can be reordered, omit remote parameters and split an old group.
                target = self._optimizer([(("c",), 1.0), (("b",), 1.0), (("a",), 1.0)], not flat_source)
                self._restore(directory, target)
                for actual, source_index in zip(target.param_groups, (1, 0, 0)):
                    expected = source.param_groups[source_index]
                    self.assertEqual({k: v for k, v in actual.items() if k != "params"},
                                     {k: v for k, v in expected.items() if k != "params"})
                    moment = target.optimizer.state[actual["params"][0]]["exp_avg"]
                    torch.testing.assert_close(moment, torch.full_like(moment, source_index + 3), rtol=0, atol=0)

    def test_unmappable_groups_fail_in_both_directions(self):
        for flat_source in (True, False):
            with self.subTest(flat_source=flat_source), tempfile.TemporaryDirectory() as directory:
                source = self._optimizer([(("a",), 0.03), (("b",), 0.07)], flat_source)
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                conflicting = self._optimizer([(("a", "b"), 0.5)], not flat_source)
                with self.assertRaisesRegex(ValueError, "Incompatible checkpoint optimizer groups"):
                    self._restore(directory, conflicting)
                absent = self._optimizer([(("missing",), 0.5)], not flat_source)
                with self.assertRaisesRegex(ValueError, "Checkpoint lacks required optimizer group"):
                    self._restore(directory, absent)

    def test_swap_context_receives_the_stored_format(self):
        for flat_source in (False, True):
            with self.subTest(flat_source=flat_source), tempfile.TemporaryDirectory() as directory:
                source = self._optimizer([(("a",), 0.03)], flat_source)
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                target = self._optimizer([(("a",), 0.07)], not flat_source)
                with patch.object(target.optimizer, "_swap_checkpoint_load_context",
                                  return_value=nullcontext(), create=True) as context:
                    self._restore(directory, target)
                state, flat = context.call_args.args
                self.assertEqual(flat, flat_source)
                self.assertEqual("param_groups" in state, not flat_source)

    def test_named_groups_preserve_aliases_and_report_lost_order(self):
        for flat_source in (False, True):
            with self.subTest(flat_source=flat_source), tempfile.TemporaryDirectory() as directory:
                source = self._optimizer([(("a", "b"), 0.03)], flat_source)
                source.param_groups[0]["param_names"] = ["first", "second"]
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                target = self._optimizer([(("b",), 0.07)], not flat_source)
                if flat_source:
                    with self.assertRaisesRegex(ValueError, "Cannot map flattened optimizer param_names"):
                        self._restore(directory, target)
                else:
                    self._restore(directory, target)
                    self.assertEqual(target.param_groups[0]["param_names"], ["second"])

    def test_old_metadata_can_restore_each_optimizer_in_a_list(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = [self._optimizer([(("a",), 0.03)], flat) for flat in (True, False)]
            dcp_save({"optimizer": [source.state_dict() for source in sources]}, checkpoint_id=directory, no_dist=True)
            targets = [self._optimizer([(("a",), 0.07)], flat) for flat in (False, True)]
            payload = {"optimizer": [target.state_dict() for target in targets]}
            configure = _ModelStrictLoadPlanner.configure_planner

            def without_paths(planner, state_dict, metadata, **kwargs):
                metadata.planner_data = None
                return configure(planner, state_dict, metadata, **kwargs)

            with patch.object(_ModelStrictLoadPlanner, "configure_planner", without_paths):
                dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
            for target, state in zip(targets, payload["optimizer"]):
                target.load_state_dict(state)
                self.assertEqual(target.param_groups[0]["lr"], 0.03)

    def test_empty_group_requires_a_persisted_group_identity(self):
        for flat_source in (False, True):
            with self.subTest(flat_source=flat_source), tempfile.TemporaryDirectory() as directory:
                source = self._optimizer([(("a",), 0.03), ((), 0.05)], flat_source)
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                target = self._optimizer([((), 0.1), (("a",), 0.2)], not flat_source)
                if flat_source:
                    with self.assertRaisesRegex(ValueError, "Cannot identify an empty"):
                        self._restore(directory, target)
                else:
                    self._restore(directory, target)
                    self.assertEqual([group["lr"] for group in target.param_groups], [0.05, 0.03])

    def test_tensor_group_options_require_the_same_type_and_values(self):
        for same_type in (True, False):
            with self.subTest(same_type=same_type), tempfile.TemporaryDirectory() as directory:
                source = self._optimizer([(("a",), 0.03), (("b",), 0.03)], False)
                scales = torch.tensor([1.0, 2.0])
                source.param_groups[0]["scales"] = scales
                source.param_groups[1]["scales"] = scales.clone() if same_type else scales.tolist()
                dcp_save({"optimizer": source.state_dict()}, checkpoint_id=directory, no_dist=True)
                target = self._optimizer([(("a", "b"), 0.1)], True)
                if same_type:
                    self._restore(directory, target)
                    torch.testing.assert_close(target.param_groups[0]["scales"], scales, rtol=0, atol=0)
                else:
                    with self.assertRaisesRegex(ValueError, "Incompatible checkpoint optimizer groups"):
                        self._restore(directory, target)


def _pointer_value(checkpoint_dir: str) -> Optional[int]:
    """Return the step the pointer file names, or None while it does not exist."""
    pointer_path = os.path.join(checkpoint_dir, LATEST_CHECKPOINT_FILE)
    if not os.path.isfile(pointer_path):
        return None
    with open(pointer_path, encoding="utf-8") as handle:
        return int(handle.read().strip())


class TestCheckpointRestorePath(unittest.TestCase):
    """Resolve trainer restore paths before dense and external state loading."""

    def test_explicit_root_resolves_pointer_and_scan_fallback(self) -> None:
        """Feature: Root restore.

        Description: Resolve valid and stale pointers.

        Expectation: The callback selects a complete step, skipping incomplete saves.
        """
        with tempfile.TemporaryDirectory() as root:
            steps = {}
            for step in (5, 10):
                path = os.path.join(root, f"{STEP_PREFIX}{step}")
                os.mkdir(path)
                with open(os.path.join(path, ".metadata"), "wb"):
                    pass
                steps[step] = path
            os.mkdir(os.path.join(root, f"{STEP_PREFIX}20"))
            callback = CheckpointerCallback.__new__(CheckpointerCallback)
            callback._restore_from = root
            callback.checkpointer = DistributedCheckpointer()
            for pointer, expected in (("5", 5), ("20", 10), ("invalid", 10), (None, 10)):
                with self.subTest(pointer=pointer):
                    pointer_path = os.path.join(root, LATEST_CHECKPOINT_FILE)
                    if pointer is None:
                        os.remove(pointer_path)
                    else:
                        with open(pointer_path, "w", encoding="utf-8") as handle:
                            handle.write(pointer)
                    self.assertEqual(callback._resolve_restore_path(), steps[expected])
            callback._restore_from = steps[5]
            self.assertEqual(callback._resolve_restore_path(), steps[5])

    def test_empty_root_is_rejected(self) -> None:
        """Feature: Root validation.

        Description: Resolve an empty directory.

        Expectation: DCP reports no complete checkpoint before loading external state.
        """
        with tempfile.TemporaryDirectory() as root:
            callback = CheckpointerCallback.__new__(CheckpointerCallback)
            callback._restore_from = root
            callback.checkpointer = DistributedCheckpointer()
            with self.assertRaisesRegex(FileNotFoundError, "No complete checkpoint"):
                callback._resolve_restore_path()


class TestOptionalExtraState(unittest.TestCase):
    """Do not mistake fresh loading templates for persisted data or metrics."""

    def test_legacy_and_current_optional_fields_roundtrip(self) -> None:
        """Feature: Extra-state migration.

        Description: Load old and new checkpoint metadata.

        Expectation: Both layouts restore saved metrics and never synthesize absent data state.
        """
        with ExitStack() as stack:
            stack.enter_context(patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0))
            stack.enter_context(patch(
                "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1))
            stack.enter_context(patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier"))
            for per_rank in (True, False):
                for mode in ("missing", "legacy", "current"):
                    with self.subTest(per_rank=per_rank, mode=mode), tempfile.TemporaryDirectory() as path:
                        extra = {"global_step": 5}
                        if mode != "missing":
                            extra["train_dataloader"] = {"consumed_samples": 40}
                        if mode == "current":
                            extra["environ_meter"] = {"consumed_samples": 40, "consumed_tokens": 80}
                        checkpointer = DistributedCheckpointer(extra_state_per_rank=per_rank)
                        checkpointer.save(path, {"model": {"weight": torch.ones(1)}, "extra_state": extra},
                                          global_step=5)
                        target = {"model": {"weight": torch.zeros(1)}}
                        checkpointer.load(path, target, extra_state_skeleton={
                            "global_step": 0,
                            "train_dataloader": {"consumed_samples": 0},
                            "environ_meter": {"consumed_samples": 0, "consumed_tokens": 0},
                        })
                        self.assertEqual(target["extra_state"], extra)


class TestDistributedCheckpointerPublish(unittest.TestCase):
    """Verify that a checkpoint is published as soon as it is durable."""

    @staticmethod
    def _state() -> Dict[str, Any]:
        """Return a payload shaped like the trainer's, small enough to ignore."""
        return {"model": {"weight": 1}, "extra_state": {"global_step": 7}}

    def test_recovery_aborts_only_the_pending_save(self) -> None:
        """Feature: Recovery cleanup. Description: Drop a pending checkpoint, then
        check and drain again. Expectation: No cancelled Future escapes into training.
        """
        checkpointer = DistributedCheckpointer()
        response = MagicMock()
        checkpointer._async_save_response = response
        checkpointer.abort_async_save()
        response.abort.assert_called_once_with()
        self.assertIsNone(checkpointer._async_save_response)
        checkpointer.raise_for_failed_async_save()
        checkpointer.maybe_wait_for_async_save()
        checkpointer.abort_async_save()
        response.abort.assert_called_once_with()

    def test_async_save_keeps_component_barrier_and_delegates_file_coordination(self) -> None:
        """Feature: Async coordination ownership. Description: Dispatch through the
        component. Expectation: Keep its existing barrier; DCP owns exchange-file coordination.
        """
        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as save_dir, \
                patch(f"{_CHECKPOINTER_MODULE}._barrier") as barrier, \
                patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save") as save:
            checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)
        save.assert_called_once()
        barrier.assert_called_once_with()

    def test_async_save_publishes_from_its_persist_callback(self) -> None:
        """Publish the pointer when persistence completes, not at the next save.

        Feature: Asynchronous checkpoint publication.
        Description: Dispatch an async save and let its persist callback fire while no
            drain has happened, the way a run continues training after dispatching a save.
        Expectation: The pointer is unwritten while persistence is in flight, the callback
            publishes it on completion, and the later drain leaves it alone.
        """
        captured: Dict[str, Any] = {}

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Record the dispatch without persisting anything."""
            del payload
            captured.update(kwargs)
            completion: Future = Future()
            completion.set_result(None)
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

                in_flight = _pointer_value(checkpoint_dir)
                self.assertIsNone(
                    in_flight,
                    f"pointer must not be published before persistence completes, got={in_flight!r}",
                )

                publish: Optional[Callable[[], None]] = captured.get("callback")
                self.assertIsNotNone(
                    publish,
                    f"async save must be handed a persist callback, got kwargs={sorted(captured)}",
                )

                publish()
                published = _pointer_value(checkpoint_dir)
                self.assertEqual(
                    published,
                    7,
                    f"persist callback must publish the checkpoint: expected=7, got={published!r}",
                )

                checkpointer.maybe_wait_for_async_save()
                after_drain = _pointer_value(checkpoint_dir)
                self.assertEqual(
                    after_drain,
                    7,
                    f"draining must leave the published pointer alone: expected=7, got={after_drain!r}",
                )

    def test_a_failed_async_save_is_raised_without_waiting(self) -> None:
        """Re-raise a failed async save on the asking thread, keeping its type.

        Feature: Early reporting of a failed asynchronous save.
        Description: Ask about an async save that is still running, then about one that
            has failed, the way a training loop asks once per step.
        Expectation: The unfinished save is left alone, and the failed one raises the
            exception it failed with rather than a flattened stand-in.
        """
        completion: Future = Future()

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Hand back a response whose future the test resolves by hand."""
            del payload, kwargs
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

            # Still running: asking must not block and must not raise.
            checkpointer.raise_for_failed_async_save()

            completion.set_exception(OSError("No space left on device"))
            with self.assertRaises(OSError) as ctx:
                checkpointer.raise_for_failed_async_save()
            self.assertIn(
                "No space left on device",
                str(ctx.exception),
                f"the original failure must reach the caller, got={ctx.exception!r}",
            )
            # Cleared, so the same failure is not reported twice.
            checkpointer.raise_for_failed_async_save()

    def test_a_finished_async_save_is_retired_by_whoever_notices_first(self) -> None:
        """Retire a save that succeeded without raising, leaving the drain nothing to do.

        Feature: Early reporting of a failed asynchronous save.
        Description: Ask about an async save that has completed successfully, the way the
            training loop asks once per step, then drain.
        Expectation: Nothing is raised and the drain turns into a no-op. A finished save
            needs no waiting, so the step that notices it is free to clear it --- what
            must not happen is a step raising on a save that went fine.
        """
        completion: Future = Future()
        completion.set_result(None)

        def _fake_async_save(payload: Dict[str, Any], **kwargs: Any) -> SimpleNamespace:
            """Hand back a response whose persistence already finished."""
            del payload, kwargs
            return SimpleNamespace(persist_completion=completion)

        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}7")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_async_save", _fake_async_save):
                checkpointer.save(save_dir, self._state(), global_step=7, save_async=True)

            checkpointer.raise_for_failed_async_save()

            with patch(f"{_CHECKPOINTER_MODULE}.logger") as log:
                checkpointer.maybe_wait_for_async_save()
            waited = [call.args[0] for call in log.info.call_args_list if call.args]
            self.assertEqual(
                waited,
                [],
                f"a retired save leaves the drain nothing to wait on, logged={waited}",
            )

    def test_sync_save_publishes_before_returning(self) -> None:
        """Keep the synchronous path publishing inline, under its barriers.

        Feature: Synchronous checkpoint publication.
        Description: Write a checkpoint with ``save_async=false``.
        Expectation: The pointer names the checkpoint by the time ``save`` returns.
        """
        checkpointer = DistributedCheckpointer(extra_state_per_rank=False)
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            save_dir = os.path.join(checkpoint_dir, f"{STEP_PREFIX}3")
            with patch(f"{_CHECKPOINTER_MODULE}.dcp_save") as fake_save:
                checkpointer.save(save_dir, self._state(), global_step=3, save_async=False)

            self.assertEqual(
                fake_save.call_count,
                1,
                f"sync save must reach the storage layer once, got={fake_save.call_count}",
            )
            published = _pointer_value(checkpoint_dir)
            self.assertEqual(
                published,
                3,
                f"sync save must publish before returning: expected=3, got={published!r}",
            )


if __name__ == "__main__":
    unittest.main()
