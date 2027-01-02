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
from contextlib import ExitStack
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
from hyper_parallel.core.distributed_checkpoint.metadata import Metadata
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


class TestStrictOptimizerRestore(unittest.TestCase):
    """Optimizer restore rejects missing requested slots before any tensor is written."""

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

    def test_save_before_first_gradient_preserves_adamw_step(self) -> None:
        """Saving an idle AdamW must not advance its step or change the next update."""
        for flat in (True, False):
            with self.subTest(flat=flat), tempfile.TemporaryDirectory() as directory:
                model = torch.nn.Linear(2, 1)
                torch.nn.init.ones_(model.bias)
                leaf = AdamW(model.parameters(), lr=0.01, weight_decay=0)
                original = ChainedOptimizer(model, {"adam": leaf}, flatten=flat)
                saved = original.state_dict()
                self.assertFalse(leaf.state)
                self.assertNotIn("step", leaf.param_groups[0])
                self.assertIn("_hp_lazy_state.bias", saved)
                dcp_save({"optimizer": saved}, checkpoint_id=directory, no_dist=True)

                restored = torch.nn.Linear(2, 1)
                restored.load_state_dict(model.state_dict())
                resumed_leaf = AdamW(restored.parameters(), lr=0.1, weight_decay=0)
                resumed = ChainedOptimizer(restored, {"adam": resumed_leaf}, flatten=flat)
                self.assertTrue(initialize_optimizer_state(resumed))
                payload = {"optimizer": resumed.state_dict()}
                dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                resumed.load_state_dict(payload["optimizer"])
                self.assertFalse(resumed_leaf.state)
                self.assertEqual(resumed_leaf.param_groups[0]["step"], 0)
                for layer, optimizer in ((model, original), (restored, resumed)):
                    layer.bias.grad = torch.ones_like(layer.bias)
                    optimizer.step()
                    torch.testing.assert_close(layer.bias, torch.full_like(layer.bias, 0.99))

    def test_save_idle_adamw_alongside_active_leaf(self) -> None:
        """An idle leaf keeps its real step while another leaf retains zero-valued moments."""
        model = torch.nn.Linear(2, 1)
        active = AdamW([model.weight])
        idle = AdamW([model.bias])
        chain = ChainedOptimizer(model, {"active": active, "idle": idle}, flatten=True)
        model.weight.grad = torch.zeros_like(model.weight)
        chain.step()
        model.weight.grad = None
        saved = chain.state_dict()
        self.assertEqual(idle.param_groups[0]["step"], 1)
        self.assertEqual(saved["param_groups.bias.step"], 1)
        self.assertFalse(idle.state)
        self.assertIn("_hp_lazy_state.bias", saved)
        self.assertNotIn("_hp_lazy_state.weight", saved)
        torch.testing.assert_close(saved["state.weight.exp_avg"], torch.zeros_like(model.weight))

    def test_lazy_adamw_state_round_trip(self) -> None:
        """Restore only saved moments, including exact zeros, then initialize the idle parameter on first use."""
        for flat in (True, False):
            with self.subTest(flat=flat), tempfile.TemporaryDirectory() as directory:
                model = torch.nn.Sequential(torch.nn.Linear(2, 1))
                weight, bias = model.parameters()
                original = ChainedOptimizer(model, {"adam": AdamW(model.parameters())}, flatten=flat)
                weight.grad = torch.zeros_like(weight)
                original.step()
                weight.grad = None
                saved = original.state_dict()
                self.assertIn("_hp_lazy_state.0.bias", saved)
                self.assertNotIn("_hp_lazy_state.0.weight", saved)
                dcp_save({"optimizer": saved}, checkpoint_id=directory, no_dist=True)

                leaf = AdamW(model.parameters())
                resumed = ChainedOptimizer(model, {"adam": leaf}, flatten=flat)
                self.assertTrue(initialize_optimizer_state(resumed))
                payload = {"optimizer": resumed.state_dict()}
                dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                resumed.load_state_dict(payload["optimizer"])

                self.assertEqual(set(leaf.state), {weight})
                self.assertEqual(set(resumed.state_dict()), set(original.state_dict()))
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(leaf.state[weight][key], torch.zeros_like(weight))
                bias.grad = torch.ones_like(bias)
                resumed.step()
                self.assertIn("exp_avg", leaf.state[bias])
                self.assertIn("exp_avg_sq", leaf.state[bias])

    def test_compiled_adamw_lazy_state_round_trip(self) -> None:
        """Compiled models must use DCP names for both idle groups and individual lazy parameters."""
        for flat, active in ((True, True), (False, True), (True, False), (False, False)):
            with self.subTest(flat=flat, active=active), tempfile.TemporaryDirectory() as directory:
                model = torch.compile(torch.nn.Linear(4, 2), backend="eager")
                original = ChainedOptimizer(model, {"adam": AdamW(model.parameters())}, flatten=flat)
                if active:
                    model.weight.grad = torch.ones_like(model.weight)
                    original.step()
                saved = original.state_dict()
                dcp_save({"optimizer": saved}, checkpoint_id=directory, no_dist=True)

                restored = torch.compile(torch.nn.Linear(4, 2), backend="eager")
                leaf = AdamW(restored.parameters())
                resumed = ChainedOptimizer(restored, {"adam": leaf}, flatten=flat)
                self.assertTrue(initialize_optimizer_state(resumed))
                payload = {"optimizer": resumed.state_dict()}
                dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                resumed.load_state_dict(payload["optimizer"])

                self.assertIn("_hp_lazy_state.bias", saved)
                self.assertEqual(set(leaf.state), {restored.weight} if active else set())
                restored.bias.grad = torch.ones_like(restored.bias)
                resumed.step()
                self.assertIn("exp_avg", leaf.state[restored.bias])
                self.assertIn("exp_avg_sq", leaf.state[restored.bias])

    def test_lazy_marker_cannot_hide_a_partial_moment(self) -> None:
        """Reject a marker that contradicts a persisted first moment."""
        planner = _ModelStrictLoadPlanner()
        available = Metadata({"optimizer._hp_lazy_state.x": None, "optimizer.state.x.exp_avg": None})
        with self.assertRaisesRegex(RuntimeError, "Conflicting lazy"):
            planner.configure_planner({"optimizer": {"state.x.exp_avg_sq": torch.zeros(1)}}, available)

    def test_lazy_state_is_scoped_to_its_optimizer(self) -> None:
        """A marker must not exempt the same parameter of a different optimizer."""
        payload = {"optimizer": [{"state.layer.bias.exp_avg": torch.zeros(1)} for _ in range(2)]}
        planner = _ModelStrictLoadPlanner()
        planner.configure_planner(payload, Metadata({"optimizer.0._hp_lazy_state.layer.bias": None}))
        with self.assertRaisesRegex(RuntimeError, "optimizer.1.state.layer.bias.exp_avg"):
            planner.build_local_plan()

    def test_unmarked_missing_moment_stays_strict(self) -> None:
        """A lazy bias cannot hide an incomplete AdamW weight."""
        state = {"state.bias.exp_avg": torch.zeros(1), "state.weight.exp_avg_sq": torch.zeros(1)}
        planner = _ModelStrictLoadPlanner()
        planner.configure_planner({"optimizer": state}, Metadata({"optimizer._hp_lazy_state.bias": None}))
        with self.assertRaisesRegex(RuntimeError, "optimizer.state.weight.exp_avg_sq"):
            planner.build_local_plan()

    def test_missing_optimizer_entries_fail_before_writes(self) -> None:
        """Reject absent or partial state; ignore checkpoint keys not requested for restore."""
        for variant in ("absent", "partial", "extra", "complete"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                saved = {"model": {"weight": torch.ones(2)}}
                if variant != "absent":
                    saved["optimizer"] = {"momentum": torch.full((2,), 3.0)}
                if variant == "extra":
                    saved["optimizer"]["unrequested"] = torch.full((2,), 7.0)
                if variant == "complete":
                    saved["optimizer"]["missing"] = torch.full((2,), 4.0)
                dcp_save(saved, checkpoint_id=directory, no_dist=True)
                payload = {"model": {"weight": torch.zeros(2)},
                           "optimizer": {"momentum": torch.zeros(2), "missing": torch.zeros(2)}}
                if variant != "complete":
                    with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete.*optimizer"):
                        dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                    torch.testing.assert_close(payload["model"]["weight"], torch.zeros(2))
                    torch.testing.assert_close(payload["optimizer"]["momentum"], torch.zeros(2))
                else:
                    dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                    torch.testing.assert_close(payload["optimizer"]["momentum"], torch.full((2,), 3.0))
                    torch.testing.assert_close(payload["optimizer"]["missing"], torch.full((2,), 4.0))

    def test_weights_only_restore_does_not_require_optimizer(self) -> None:
        """An optimizer-free restore remains valid for a weights-only checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            dcp_save({"model": {"weight": torch.ones(2)}}, checkpoint_id=directory, no_dist=True)
            payload = {"model": {"weight": torch.zeros(2)}}
            dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
            torch.testing.assert_close(payload["model"]["weight"], torch.ones(2))

    def test_extra_state_leaf_templates_do_not_request_saved_subtree_parents(self) -> None:
        """Restore shared progress without requesting scalar placeholders for saved subtrees."""
        for placeholder in (None, {}):
            with self.subTest(placeholder=placeholder), tempfile.TemporaryDirectory() as directory:
                dcp_save({"model": {"weight": torch.ones(2)}, "extra_state": {
                    "global_step": 7,
                    "lr_scheduler": [{"last_epoch": 6}, {"last_epoch": 7}],
                    "loader": {"cursor": 3, "dataset_state": {"part": 4}},
                }}, checkpoint_id=directory, no_dist=True)
                payload = {"model": {"weight": torch.zeros(2)}, "extra_state": {
                    "global_step": 0,
                    "lr_scheduler": [{"last_epoch": 0}, {"last_epoch": 0}],
                    "loader": {"cursor": 0, "dataset_state": placeholder},
                    "new_branch": {"unused": 0},
                }}
                dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=_ModelStrictLoadPlanner())
                self.assertEqual(payload["extra_state"], {
                    "global_step": 7, "loader": {"cursor": 3},
                    "lr_scheduler": [{"last_epoch": 6}, {"last_epoch": 7}],
                })
                torch.testing.assert_close(payload["model"]["weight"], torch.ones(2), rtol=0, atol=0)

    def test_partial_load_modes_control_only_selected_namespaces(self) -> None:
        """Permitted missing leaves retain their target values; required leaves fail before writes."""
        for mode in ("none", "model", "optimizer", "all"):
            for namespace in ("model", "optimizer", "other"):
                with self.subTest(mode=mode, namespace=namespace), tempfile.TemporaryDirectory() as directory:
                    dcp_save({"model": {"weight": torch.ones(2)},
                              "optimizer": {"momentum": torch.full((2,), 3.0)}},
                             checkpoint_id=directory, no_dist=True)
                    payload = {"model": {"weight": torch.zeros(2)},
                               "optimizer": {"momentum": torch.zeros(2)}}
                    if namespace == "other":
                        payload[namespace] = {}
                    payload[namespace]["missing"] = torch.full((2,), -7.0)
                    planner = _ModelStrictLoadPlanner(partial_load_mode=mode)
                    if mode in (namespace, "all"):
                        with self.assertLogs(_CHECKPOINTER_MODULE, level="WARNING") as warning:
                            dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=planner)
                        self.assertIn(f"{namespace}.missing", warning.output[0])
                        torch.testing.assert_close(payload["model"]["weight"], torch.ones(2))
                        torch.testing.assert_close(payload["optimizer"]["momentum"], torch.full((2,), 3.0))
                    else:
                        with self.assertRaisesRegex(RuntimeError, f"missing.*{namespace}.missing"):
                            dcp_load(payload, checkpoint_id=directory, no_dist=True, planner=planner)
                        torch.testing.assert_close(payload["model"]["weight"], torch.zeros(2))
                        torch.testing.assert_close(payload["optimizer"]["momentum"], torch.zeros(2))
                    torch.testing.assert_close(payload[namespace]["missing"], torch.full((2,), -7.0))

    def test_missing_optimizer_leaf_rules_apply_to_every_optimizer_kind(self) -> None:
        """Dense, sparse, main-parameter and list payloads follow the same strict policy."""
        cases = (
            ({"state": {"weight": {"exp_avg": torch.zeros(2)}}}, "optimizer.state.weight.exp_avg"),
            ({"host_sparse": {"state": {"embed": {"step": torch.tensor(0)}}}},
             "optimizer.host_sparse.state.embed.step"),
            ({"_mixed_precision_optimizer": {"fp32_from_fp16_params": {"weight": torch.zeros(2)}}},
             "optimizer._mixed_precision_optimizer.fp32_from_fp16_params.weight"),
            ([{"state": {"weight": {"exp_avg_sq": torch.zeros(2)}}}],
             "optimizer.0.state.weight.exp_avg_sq"),
        )
        for optimizer, missing in cases:
            with self.subTest(missing=missing):
                planner = _ModelStrictLoadPlanner(partial_load_mode="model")
                planner.configure_planner({"optimizer": optimizer}, Metadata({}))
                with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete") as error:
                    planner.build_local_plan()
                self.assertIn(missing, str(error.exception))

    def test_model_and_optimizer_missing_keys_share_one_error(self) -> None:
        """Report both namespaces together while honoring optional model restores."""
        for mode in ("model", "none"):
            with self.subTest(mode=mode):
                planner = _ModelStrictLoadPlanner(partial_load_mode=mode)
                planner.configure_planner(
                    {"model": {"weight": torch.zeros(2)}, "optimizer": {"momentum": torch.zeros(2)}},
                    Metadata({}),
                )
                with self.assertRaisesRegex(RuntimeError, "Checkpoint is incomplete") as error:
                    planner.build_local_plan()
                message = str(error.exception)
                self.assertIn("optimizer.momentum", message)
                self.assertEqual("model.weight" in message, mode == "none")


def _pointer_value(checkpoint_dir: str) -> Optional[int]:
    """Return the step the pointer file names, or None while it does not exist."""
    pointer_path = os.path.join(checkpoint_dir, LATEST_CHECKPOINT_FILE)
    if not os.path.isfile(pointer_path):
        return None
    with open(pointer_path, encoding="utf-8") as handle:
        return int(handle.read().strip())


class TestCheckpointRestorePath(unittest.TestCase):
    """Resolve trainer restore paths before dense and external state loading."""

    def test_invalid_partial_load_mode_fails_before_io(self) -> None:
        """Reject invalid direct-call policies as well as invalid YAML choices."""
        for value in (True, None, "invalid"):
            for factory in (DistributedCheckpointer, _ModelStrictLoadPlanner):
                with self.subTest(value=value, factory=factory), \
                        self.assertRaisesRegex(ValueError, "partial_load_mode"):
                    factory(partial_load_mode=value)

    def test_load_passes_consistency_switch_to_api(self) -> None:
        """The configured consistency switch controls metadata checks during restore."""
        for enabled in (False, True):
            with self.subTest(enabled=enabled), \
                    patch(f"{_CHECKPOINTER_MODULE}.dcp_load") as restore, \
                    patch(f"{_CHECKPOINTER_MODULE}._barrier"):
                checkpointer = DistributedCheckpointer(enable_consistency_check=enabled)
                checkpointer.load("unused", {"model": {}})
                self.assertEqual(restore.call_args.kwargs["enable_consistency_check"], enabled)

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
