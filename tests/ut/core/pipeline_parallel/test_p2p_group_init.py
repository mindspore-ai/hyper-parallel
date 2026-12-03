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
"""Unit tests for batched pipeline P2P process-group initialization."""
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from hyper_parallel.core.pipeline_parallel import scheduler as scheduler_module
from hyper_parallel.core.pipeline_parallel.scheduler import ScheduleInterleaved1F1B
from hyper_parallel.core.pipeline_parallel.stage import PipelineStage
from hyper_parallel.core.pipeline_parallel.fsdp_comm_controller import FSDPCommController


class TestBatchP2PGroupInitialization(unittest.TestCase):
    """Verify batch transports initialize and use their PP process group."""

    @staticmethod
    def _make_schedule(batch_p2p: bool) -> ScheduleInterleaved1F1B:
        """Build the minimal schedule state needed by initialization tests."""
        schedule = object.__new__(ScheduleInterleaved1F1B)
        schedule._batch_p2p = batch_p2p
        schedule._p2p_mode = "batch" if batch_p2p else "plain"
        schedule._batch_p2p_group = mock.sentinel.pp_group
        schedule._batch_p2p_group_initialized = False
        schedule._p2p_multi_stream_groups = {}
        schedule._p2p_multi_stream_groups_initialized = False
        schedule.stages = [SimpleNamespace(
            stage_index=0,
            pp_group=mock.sentinel.pp_group,
            has_backward=False,
            submodule=torch.nn.Identity(),
            all_hsdp_schedulers=[],
            check_weight_backward_complete=mock.Mock(),
        )]
        schedule.real_stage_num = 2
        schedule._stage_to_rank_index = {0: 0}
        schedule.exec_order = {0: []}
        schedule.micro_batch_num = 1
        schedule.fsdp_comm_controller = FSDPCommController(schedule.stages, schedule.micro_batch_num)
        schedule._send_handles = []
        schedule._boundary_issued = set()
        schedule._pending_boundary = {}
        schedule.sync_shared_parameters_grad = mock.Mock()
        return schedule

    def test_batch_transport_prepares_group_once(self) -> None:
        """Two runs of one batch schedule prepare its process group only once."""
        schedule = self._make_schedule(batch_p2p=True)
        with mock.patch.object(scheduler_module, "prepare_batch_p2p_group") as prepare_group:
            schedule.run_microbatches([], [], [])
            schedule.run_microbatches([], [], [])

        prepare_group.assert_called_once_with(mock.sentinel.pp_group)
        self.assertTrue(schedule._batch_p2p_group_initialized)

    def test_plain_transport_does_not_prepare_group(self) -> None:
        """Plain P2P preserves its existing no-preparation startup path."""
        schedule = self._make_schedule(batch_p2p=False)
        with mock.patch.object(scheduler_module, "prepare_batch_p2p_group") as prepare_group:
            schedule.run_microbatches([], [], [])

        prepare_group.assert_not_called()
        self.assertFalse(schedule._batch_p2p_group_initialized)

    def test_multi_stream_transport_prepares_metadata_group(self) -> None:
        """Multi-stream P2P should initialize the full PP group used for metadata."""
        schedule = self._make_schedule(batch_p2p=True)
        schedule._p2p_mode = "multi_stream"
        with mock.patch.object(scheduler_module, "prepare_batch_p2p_group") as prepare_group:
            schedule.run_microbatches([], [], [])

        prepare_group.assert_called_once_with(mock.sentinel.pp_group)
        self.assertTrue(schedule._batch_p2p_group_initialized)

    def test_multi_stream_transport_prepares_edge_groups_once_in_order(self) -> None:
        """Multi-stream P2P prepares each local edge group once in stable order."""
        schedule = self._make_schedule(batch_p2p=True)
        schedule._p2p_mode = "multi_stream"
        schedule._p2p_multi_stream_groups = {
            1: mock.sentinel.edge_group_1,
            7: mock.sentinel.edge_group_7,
        }
        with mock.patch.object(scheduler_module, "prepare_batch_p2p_group") as prepare_group:
            schedule.run_microbatches([], [], [])
            schedule.run_microbatches([], [], [])

        self.assertEqual(prepare_group.call_args_list, [
            mock.call(mock.sentinel.pp_group),
            mock.call(mock.sentinel.edge_group_1),
            mock.call(mock.sentinel.edge_group_7),
        ])
        self.assertTrue(schedule._p2p_multi_stream_groups_initialized)

    def test_non_multi_stream_transport_does_not_prepare_edge_groups(self) -> None:
        """Batch and plain transports do not prepare multi-stream edge groups."""
        for batch_p2p in (True, False):
            with self.subTest(batch_p2p=batch_p2p):
                schedule = self._make_schedule(batch_p2p=batch_p2p)
                schedule._p2p_multi_stream_groups = {1: mock.sentinel.edge_group}
                with mock.patch.object(
                        scheduler_module, "prepare_batch_p2p_group") as prepare_group:
                    schedule.run_microbatches([], [], [])

                self.assertNotIn(
                    mock.call(mock.sentinel.edge_group), prepare_group.call_args_list)
                self.assertFalse(schedule._p2p_multi_stream_groups_initialized)

    def test_single_rank_batch_transport_does_not_prepare_group(self) -> None:
        """A batch schedule without a cross-rank edge needs no preparation."""
        schedule = self._make_schedule(batch_p2p=True)
        schedule.real_stage_num = 1
        with mock.patch.object(scheduler_module, "prepare_batch_p2p_group") as prepare_group:
            schedule.run_microbatches([], [], [])

        prepare_group.assert_not_called()
        self.assertFalse(schedule._batch_p2p_group_initialized)

    def test_batch_transport_passes_pipeline_group_to_p2p_ops(self) -> None:
        """Batched operations use the same PP group prepared before launch."""
        schedule = self._make_schedule(batch_p2p=True)
        specs = [("isend", mock.sentinel.tensor, 1)]
        with mock.patch.object(
                scheduler_module.dist, "P2POp", return_value=mock.sentinel.op) as p2p_op:
            with mock.patch.object(
                    scheduler_module.dist, "batch_isend_irecv",
                    return_value=[mock.sentinel.handle]) as batch_isend_irecv:
                handles = schedule._batched_issue(specs)

        p2p_op.assert_called_once_with(
            scheduler_module.dist.isend, mock.sentinel.tensor, 1, group=mock.sentinel.pp_group)
        batch_isend_irecv.assert_called_once_with([mock.sentinel.op])
        self.assertEqual(handles, [mock.sentinel.handle])

    def test_batch_transport_rejects_different_pipeline_groups(self) -> None:
        """Local virtual stages cannot use distinct communicators in batch mode."""
        schedule = self._make_schedule(batch_p2p=True)
        schedule.stages.append(SimpleNamespace(stage_index=2, pp_group=mock.sentinel.other_group))

        with self.assertRaisesRegex(ValueError, "stages 0 and 2 use different groups"):
            schedule._resolve_batch_p2p_group()

    def test_failed_preparation_does_not_mark_group_initialized(self) -> None:
        """A failed preparation is retried instead of being treated as initialized."""
        schedule = self._make_schedule(batch_p2p=True)
        with mock.patch.object(
                scheduler_module, "prepare_batch_p2p_group",
                side_effect=RuntimeError("preparation failed")):
            with self.assertRaisesRegex(RuntimeError, "preparation failed"):
                schedule.run_microbatches([], [], [])

        self.assertFalse(schedule._batch_p2p_group_initialized)

    def test_virtual_stages_share_automatically_created_process_group(self) -> None:
        """Virtual chunks reuse one subgroup when native c10d does not cache it."""
        schedule = object.__new__(ScheduleInterleaved1F1B)
        schedule.n_local_stages = 2
        schedule.stages = [
            PipelineStage(torch.nn.Identity(), index, 4, device=torch.device("cpu"))
            for index in (0, 2)
        ]
        with mock.patch("torch.distributed.get_rank", return_value=0), \
                mock.patch("torch.distributed.get_world_size", return_value=4), \
                mock.patch("torch.distributed.new_group") as new_group:
            schedule._init_stages()

        new_group.assert_called_once_with([0, 2], use_local_synchronization=True)
        self.assertIs(schedule.stages[0].pp_group, schedule.stages[1].pp_group)
