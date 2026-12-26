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
"""UT for :mod:`hyper_parallel.core.distributed_checkpoint.api`."""
# pylint: disable=wrong-import-position
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock, patch
from contextlib import ExitStack

import torch



import hyper_parallel.core.distributed_checkpoint.api as api_mod
import hyper_parallel.core.distributed_checkpoint.standard_planner as planner_mod

importlib.reload(planner_mod)
importlib.reload(api_mod)

from hyper_parallel.core.distributed_checkpoint.api import (
    load,
    save,
)
from hyper_parallel.core.distributed_checkpoint.utils import all_gather_object
from hyper_parallel.core.distributed_checkpoint.storage import METADATA_FILE_NAME


class TestApi(unittest.TestCase):
    """Tests for distributed checkpoint save/load API."""

    def setUp(self) -> None:
        """Rebuild the api and planner modules so each case starts from a clean plan cache."""
        importlib.reload(planner_mod)
        importlib.reload(api_mod)
        planner_mod.StandardSavePlanner.cached_save_result.clear()

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    def test_save_requires_checkpoint_id_or_writer(self, mock_barrier):
        """
        Feature: save input validation.
        Description: Call save without checkpoint_id or storage_writer.
        Expectation: ValueError is raised.
        """
        with self.assertRaises(ValueError) as ctx:
            save({"w": torch.zeros(1)}, no_dist=True)
        self.assertIn("checkpoint_id", str(ctx.exception))
        mock_barrier.assert_not_called()

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0)
    def test_load_requires_checkpoint_id_or_reader(self, mock_rank):
        """
        Feature: load input validation.
        Description: Call load without checkpoint_id or storage_reader.
        Expectation: ValueError is raised, before anything that needs a live process group.
        """
        with self.assertRaises(ValueError) as ctx:
            load({"w": torch.zeros(1)}, no_dist=True)
        self.assertIn("checkpoint_id", str(ctx.exception))
        mock_rank.assert_not_called()

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1)
    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0)
    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    def test_save_load_roundtrip_no_dist(self, mock_barrier, mock_rank, mock_world_size):
        """
        Feature: save and load round-trip in single-process mode.
        Description: Save nested state dict then load into a fresh dict with no_dist=True.
        Expectation: Tensor and byte leaves match after load.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            weight = torch.nn.Parameter(torch.randn(3, 4))
            step = 7
            save({"weight": weight, "step": step}, checkpoint_id=tmpdir, no_dist=True)
            rank_meta = Path(tmpdir, f"0{METADATA_FILE_NAME}")
            self.assertTrue(rank_meta.exists() or Path(tmpdir, METADATA_FILE_NAME).exists())

            loaded = {"weight": torch.zeros(3, 4), "step": None}
            load(loaded, checkpoint_id=tmpdir, no_dist=True)
            torch.testing.assert_close(loaded["weight"], weight)
            self.assertEqual(loaded["step"], step)
        mock_barrier.assert_called()
        mock_rank.assert_called()
        mock_world_size.assert_called()

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.is_initialized", return_value=False)
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
        side_effect=RuntimeError("no process group"),
    )
    @patch(
        "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
        side_effect=ValueError("no process group"),
    )
    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    def test_load_no_dist_without_process_group(
        self,
        mock_barrier,
        mock_rank,
        mock_world_size,
        mock_is_initialized,
    ):
        """A no-dist load should work without initializing torch.distributed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch(
                "hyper_parallel.core.distributed_checkpoint.api.dist.get_rank",
                return_value=0,
            ), patch(
                "hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
                return_value=1,
            ):
                save({"weight": torch.ones(2)}, checkpoint_id=tmpdir, no_dist=True)

            loaded = {"weight": torch.zeros(2)}
            load(loaded, checkpoint_id=tmpdir, no_dist=True)

        torch.testing.assert_close(loaded["weight"], torch.ones(2))
        # DCP timing wrappers tolerate an uninitialized group and record rank 0.
        mock_rank.assert_called()
        mock_world_size.assert_not_called()
        mock_is_initialized.assert_called_once()
        mock_barrier.assert_called_once()

    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size", return_value=1)
    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=0)
    @patch("hyper_parallel.core.distributed_checkpoint.api.dist.barrier")
    def test_save_returns_metadata_with_tensor_entries(self, mock_barrier, mock_rank, mock_world_size):
        """
        Feature: save return value.
        Description: Save a single-parameter checkpoint with no_dist=True.
        Expectation: Returned Metadata lists the weight FQN in state_dict_metadata.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata = save({"weight": torch.zeros(2, 2)}, checkpoint_id=tmpdir, no_dist=True)
            self.assertIn("weight", metadata.state_dict_metadata)
        mock_barrier.assert_called_once()
        mock_rank.assert_called()
        mock_world_size.assert_called()

    def test_gather_from_all_ranks_single_process(self):
        """
        Feature: all_gather_object without collectives.
        Description: use_collectives=False with world_size implied as 1.
        Expectation: Returns a one-element list containing the local object.
        """
        result = all_gather_object({"plan": 1}, world_size=1, use_collectives=False)
        self.assertEqual(result, [{"plan": 1}])

    @patch("hyper_parallel.core.distributed_checkpoint.utils.dist.all_gather_object")
    def test_gather_from_all_ranks_uses_collectives(self, mock_all_gather):
        """
        Feature: all_gather_object collective path.
        Description: use_collectives=True with world_size > 1.
        Expectation: platform.all_gather_object is invoked and its output is returned.
        """
        expected = [{"a": 1}, {"a": 2}]

        def gather_side_effect(out: list, local_obj: Any) -> None:
            """Fill the output list as a real all-gather would, ignoring the local object."""
            del local_obj
            out[0] = expected[0]
            out[1] = expected[1]

        mock_all_gather.side_effect = gather_side_effect
        result = all_gather_object({"a": 1}, world_size=2, use_collectives=True)
        mock_all_gather.assert_called_once()
        self.assertEqual(result, expected)


class TestAsyncSaveStoragePreparation(unittest.TestCase):
    """Storage exchange cleanup belongs to DCP, including direct API callers."""

    def test_sync_save_does_not_cleanup_storage_exchange_files(self) -> None:
        """Collective synchronous saves do not need storage exchange cleanup."""
        with patch.object(api_mod, "_cleanup_stale_communication_files") as cleanup, \
                patch.object(api_mod, "_save_impl", return_value="metadata"), \
                patch.object(api_mod.dist, "get_world_size", return_value=2), \
                patch.object(api_mod.dist, "barrier") as barrier:
            self.assertEqual(api_mod.save({}, checkpoint_id="unused"), "metadata")
        cleanup.assert_not_called()
        barrier.assert_called_once_with()

    def _mock_persistence(self, stack: ExitStack) -> Mock:
        """Provide a persistence process and completion queue without starting a child."""
        proc = Mock()
        stack.enter_context(patch.object(api_mod.mp, "Process", return_value=proc))
        stack.enter_context(patch.object(api_mod.threading, "Thread"))
        stack.enter_context(patch.object(api_mod.mp, "Queue"))
        stack.enter_context(patch.object(api_mod, "build_staged_state_dict", return_value={}))
        stack.enter_context(patch.object(api_mod.dist, "get_world_size", return_value=2))
        stack.enter_context(patch.object(api_mod.dist, "get_rank", return_value=0))
        stack.enter_context(patch.object(api_mod.dist, "barrier"))
        stack.enter_context(patch.dict(os.environ, {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}))
        return proc

    def test_cleanup_precedes_starting_persistence(self) -> None:
        """Feature: Same-step retry. Description: Start via either checkpoint_id or
        a writer directory. Expectation: Delete own stale files before starting the child.
        """
        for use_writer in (False, True):
            with self.subTest(use_writer=use_writer), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                own_files = [Path(directory) / name for name in (
                    "LOCAL_PLAN_0.pkl", "STORAGE_DATA_0.pkl", "CONSISTENCY_0.pkl", "CONSISTENCY_RESULT_0.pkl",
                )]
                peer = Path(directory) / "LOCAL_PLAN_1.pkl"
                for filename in own_files + [peer]:
                    filename.write_text("old", encoding="utf-8")
                proc = self._mock_persistence(stack)

                sync = stack.enter_context(patch.object(api_mod.dist, "barrier"))

                def start_persistence(own_files=own_files, peer=peer):
                    self.assertTrue(all(not filename.exists() for filename in own_files))
                    self.assertTrue(peer.exists())

                proc.start.side_effect = start_persistence
                api_mod.async_save(
                    {},
                    checkpoint_id=None if use_writer else directory,
                    storage_writer=Mock(checkpoint_dir=directory) if use_writer else None,
                )
                sync.assert_called_once_with()
                proc.start.assert_called_once_with()

    def test_startup_failure_cleans_up_before_returning_response(self) -> None:
        """Feature: Startup recovery. Description: Process or result thread startup fails.
        Expectation: Clean up the task and propagate the original startup error.
        """
        for stage in ("process", "thread"):
            with self.subTest(stage=stage), ExitStack() as stack:
                proc = self._mock_persistence(stack)
                thread = Mock()
                thread.is_alive.return_value = False
                result_queue = Mock()
                stack.enter_context(patch.object(api_mod.threading, "Thread", return_value=thread))
                stack.enter_context(patch.object(api_mod.mp, "Queue", return_value=result_queue))
                failure = RuntimeError("startup failed")
                if stage == "process":
                    proc.start.side_effect = failure
                    proc.is_alive.return_value = False
                else:
                    thread.start.side_effect = failure
                    proc.is_alive.side_effect = [True, False, False]
                with self.assertRaises(RuntimeError) as ctx:
                    api_mod.async_save({}, checkpoint_id="unused", no_dist=True)
                self.assertIs(ctx.exception, failure)
                proc.start.assert_called_once_with()
                thread.join.assert_not_called()
                result_queue.close.assert_called_once_with()
                if stage == "thread":
                    proc.terminate.assert_called_once_with()
                    proc.join.assert_called_once_with(5.0)
                else:
                    thread.start.assert_not_called()
                    proc.terminate.assert_not_called()
                    proc.join.assert_not_called()

    def test_other_persist_modes_do_not_cleanup_stale_communication_files(self) -> None:
        """Feature: Coordination mode. Description: Use Gloo, rank-local or single-rank
        persistence. Expectation: No storage exchange cleanup or preparation barrier.
        """
        for options in ({"no_dist": True}, {"use_collectives": False}, {"use_gloo": True}, {}):
            with self.subTest(options=options), ExitStack() as stack:
                proc = self._mock_persistence(stack)
                if not options:
                    stack.enter_context(patch.object(api_mod.dist, "get_world_size", return_value=1))
                cleanup = stack.enter_context(patch.object(api_mod, "_cleanup_stale_communication_files"))
                api_mod.async_save({}, checkpoint_id="unused", **options)
                cleanup.assert_not_called()
                proc.start.assert_called_once_with()

    def test_cleanup_failure_does_not_start_new_writers(self) -> None:
        """Feature: Failed preparation. Description: The old exchange file cannot be
        removed. Expectation: Surface the I/O error without starting a new persist child.
        """
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            (Path(directory) / "LOCAL_PLAN_0.pkl").write_text("old", encoding="utf-8")
            proc = self._mock_persistence(stack)
            sync = stack.enter_context(patch.object(api_mod.dist, "barrier"))
            stack.enter_context(patch.object(Path, "unlink", side_effect=PermissionError("read-only")))
            with self.assertRaisesRegex(PermissionError, "read-only"):
                api_mod.async_save({}, checkpoint_id=directory)
            sync.assert_not_called()
            proc.start.assert_not_called()

    def test_storage_exchange_requires_a_directory(self) -> None:
        """Feature: Directory resolution. Description: Omit checkpoint_id and writer.
        Expectation: Fail before creating or launching a storage-coordinated child.
        """
        with ExitStack() as stack:
            proc = self._mock_persistence(stack)
            with self.assertRaisesRegex(ValueError, "checkpoint_id"):
                api_mod.async_save({})
            proc.start.assert_not_called()


class TestCreatePersistProcess(unittest.TestCase):
    """Tests for the persist mode ``async_save`` picks for a given set of arguments.

    All three modes end up writing a correct checkpoint, so an end-to-end ST cannot tell them
    apart - a ``use_gloo=True`` that silently fell back to storage communication would still
    pass one. These tests pin which target the child process actually runs, and with which
    communication flag.
    """

    _MASTER_ENV = {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29500"}

    def setUp(self) -> None:
        """Rebuild the api module so the recorded targets are the objects it holds."""
        importlib.reload(planner_mod)
        importlib.reload(api_mod)

    @staticmethod
    def _create(
        no_dist: bool = False,
        use_collectives: bool = True,
        use_gloo: bool = False,
        world_size: int = 4,
        env: Optional[dict] = None,
        rank: int = 0,
        checkpoint_id: Optional[Any] = Path("ckpt"),
        storage_writer: Optional[Any] = None,
        enable_consistency_check: bool = False,
    ) -> Any:
        """Build the persist process with a recording ``mp.Process`` and return that recorder."""
        recorder = Mock(name="Process")
        with patch("hyper_parallel.core.distributed_checkpoint.api.mp.Process", recorder), \
                patch("hyper_parallel.core.distributed_checkpoint.api._cleanup_stale_communication_files"), \
                patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_world_size",
                      return_value=world_size), \
                patch("hyper_parallel.core.distributed_checkpoint.api.dist.get_rank", return_value=rank), \
                patch.dict(os.environ, env if env is not None else TestCreatePersistProcess._MASTER_ENV,
                           clear=True):
            api_mod._create_persist_process(
                None,
                {},
                checkpoint_id,
                storage_writer,
                None,
                no_dist,
                use_collectives,
                use_gloo,
                enable_consistency_check=enable_consistency_check,
            )
        return recorder

    def test_consistency_switch_is_passed_to_both_persist_targets(self):
        """Carry the per-save option into storage and Gloo persist children."""
        for use_gloo in (False, True):
            for enabled in (False, True):
                with self.subTest(use_gloo=use_gloo, enabled=enabled):
                    recorder = self._create(use_gloo=use_gloo, enable_consistency_check=enabled)
                    self.assertEqual(recorder.call_args.kwargs["kwargs"], {"enable_consistency_check": enabled})

    def _assert_plain_persist(self, recorder: Any, use_storage_comm: bool) -> None:
        """Assert the child runs the plain persist target with the expected comm flag."""
        kwargs = recorder.call_args.kwargs
        self.assertIs(kwargs["target"], api_mod.execute_async_persist)
        self.assertEqual(kwargs["args"][-1], use_storage_comm)

    def test_without_collectives_the_child_runs_without_comm(self):
        """
        Feature: persist mode for use_collectives=False.
        Description: Ask for an async save that does not coordinate with the other ranks.
        Expectation: The plain persist target runs with storage communication switched off.
        """
        self._assert_plain_persist(self._create(use_collectives=False), use_storage_comm=False)

    def test_with_collectives_the_child_exchanges_results_through_storage(self):
        """
        Feature: persist mode for use_collectives=True without gloo, the default.
        Description: Ask for a coordinated async save on four ranks.
        Expectation: The plain persist target runs with storage communication switched on.
        """
        self._assert_plain_persist(self._create(), use_storage_comm=True)

    def test_use_gloo_runs_the_gloo_target_with_the_rendezvous(self):
        """
        Feature: persist mode for use_gloo=True.
        Description: Ask for a coordinated async save over gloo, with the rendezvous in the env.
        Expectation: The gloo target runs, carrying this rank, the world size and MASTER_ADDR /
            MASTER_PORT, which the child needs to rebuild the process group.
        """
        recorder = self._create(use_gloo=True)

        kwargs = recorder.call_args.kwargs
        self.assertIs(kwargs["target"], api_mod.execute_async_persist_with_gloo)
        self.assertEqual(kwargs["args"][5:], (0, 4, "127.0.0.1", 29500))

    def test_gloo_save_namespace_matches_after_partial_recovery(self):
        """Feature: Recovery namespace. Description: Restart a rank with less save history.
        Expectation: The same checkpoint path produces the same process name.
        """
        self._create(use_gloo=True, checkpoint_id="step_1")
        root = self._create(use_gloo=True, checkpoint_id=Path("step_2"))
        importlib.reload(api_mod)
        recovered = self._create(use_gloo=True, rank=1, checkpoint_id="step_2")

        self.assertEqual(root.call_args.kwargs["name"], recovered.call_args.kwargs["name"])

    def test_gloo_different_checkpoints_use_different_namespaces(self):
        """Feature: Store isolation. Description: Save two distinct checkpoint paths.
        Expectation: Their process names differ.
        """
        previous = self._create(use_gloo=True, checkpoint_id="step_1")
        following = self._create(use_gloo=True, checkpoint_id="step_2")

        self.assertNotEqual(previous.call_args.kwargs["name"], following.call_args.kwargs["name"])

    def test_gloo_namespace_uses_writer_directory_when_id_is_none(self):
        """Feature: Writer fallback. Description: Omit checkpoint_id and supply a writer path.
        Expectation: The namespace matches the explicit checkpoint ID.
        """
        explicit = self._create(use_gloo=True, checkpoint_id="step_2")
        writer_only = self._create(use_gloo=True, checkpoint_id=None,
                                   storage_writer=Mock(checkpoint_dir=Path("step_2")))
        self.assertEqual(explicit.call_args.kwargs["name"], writer_only.call_args.kwargs["name"])

    def test_gloo_checkpoint_id_takes_precedence_over_writer_directory(self):
        """Feature: Path precedence. Description: Supply a checkpoint ID and a different writer path.
        Expectation: The checkpoint ID determines the namespace.
        """
        explicit = self._create(use_gloo=True, checkpoint_id="step_2")
        with_writer = self._create(use_gloo=True, checkpoint_id="step_2",
                                   storage_writer=Mock(checkpoint_dir="other"))
        self.assertEqual(explicit.call_args.kwargs["name"], with_writer.call_args.kwargs["name"])

    def test_gloo_requires_checkpoint_directory(self):
        """Feature: Path validation. Description: Omit both checkpoint ID and writer directory.
        Expectation: Raise ValueError before creating a child.
        """
        for writer in (None, object(), Mock(checkpoint_dir=None)):
            with self.subTest(writer=writer), self.assertRaisesRegex(ValueError, "checkpoint_id"):
                self._create(use_gloo=True, checkpoint_id=None, storage_writer=writer)

    def test_gloo_namespace_needs_no_broadcast(self):
        """Feature: Local namespace derivation. Description: Create a Gloo persistence process.
        Expectation: No parent broadcast is performed.
        """
        with patch.object(api_mod.dist, "broadcast_object_list") as broadcast:
            self._create(use_gloo=True)
        broadcast.assert_not_called()

    def test_use_gloo_is_ignored_when_no_coordination_is_needed(self):
        """
        Feature: use_gloo without collectives.
        Description: Ask for gloo on a save that does not coordinate at all.
        Expectation: The plain persist target runs and gloo is silently ignored - there is
            nothing to coordinate, so no process group is rebuilt.
        """
        self._assert_plain_persist(
            self._create(use_collectives=False, use_gloo=True), use_storage_comm=False
        )

    def test_a_single_rank_needs_no_coordination(self):
        """
        Feature: persist mode on a world of one.
        Description: Ask for collectives and gloo, but run on a single rank.
        Expectation: The plain persist target runs without storage communication.
        """
        self._assert_plain_persist(
            self._create(use_gloo=True, world_size=1), use_storage_comm=False
        )

    def test_no_dist_needs_no_coordination(self):
        """
        Feature: persist mode for no_dist=True.
        Description: Ask for collectives and gloo, but save in single process mode.
        Expectation: The plain persist target runs without storage communication.
        """
        self._assert_plain_persist(
            self._create(no_dist=True, use_gloo=True), use_storage_comm=False
        )

    def test_gloo_without_master_addr_raises(self):
        """
        Feature: gloo rendezvous validation.
        Description: Request gloo while MASTER_ADDR is missing from the environment.
        Expectation: AssertionError naming MASTER_ADDR, instead of a child that cannot connect.
        """
        with self.assertRaises(AssertionError) as ctx:
            self._create(use_gloo=True, env={"MASTER_PORT": "29500"})
        self.assertIn("MASTER_ADDR", str(ctx.exception))

    def test_gloo_without_master_port_raises(self):
        """
        Feature: gloo rendezvous validation.
        Description: Request gloo while MASTER_PORT is missing from the environment.
        Expectation: AssertionError naming MASTER_PORT, instead of a child that cannot connect.
        """
        with self.assertRaises(AssertionError) as ctx:
            self._create(use_gloo=True, env={"MASTER_ADDR": "127.0.0.1"})
        self.assertIn("MASTER_PORT", str(ctx.exception))


class TestSaveImplStorageComm(unittest.TestCase):
    """Tests for the checkpoint directory the storage based coordination needs."""

    def setUp(self) -> None:
        """Rebuild the api module before every case."""
        importlib.reload(planner_mod)
        importlib.reload(api_mod)

    def test_storage_comm_without_a_checkpoint_dir_raises(self):
        """
        Feature: _save_impl input validation for storage based coordination.
        Description: Pass a storage_writer that exposes no checkpoint_dir and no checkpoint_id,
            while asking the ranks to exchange their plans through the storage.
        Expectation: ValueError naming checkpoint_id, rather than plan files written into a
            path built from the string "None".
        """
        # A spec without checkpoint_dir: getattr falls back to None, as it would for a
        # writer that never learned where the checkpoint goes.
        writer = Mock(spec=["initialize_writer", "configure_writer", "optimize_local_plan"])

        with self.assertRaises(ValueError) as ctx:
            api_mod._save_impl({}, storage_writer=writer, use_storage_comm=True)

        self.assertIn("checkpoint_id", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
