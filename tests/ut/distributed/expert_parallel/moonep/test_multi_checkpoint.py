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
"""Ordered replay cursors and original invocation/storage admission."""
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.expert_parallel.moonep import checkpoint_replay as replay
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from tests.ut.distributed.expert_parallel.moonep.test_lifecycle import _RecordedLifecycle
from hyper_parallel.distributed.expert_parallel.moonep.context_execution_service import MoonEPExecutionService


@contextmanager
def scope(tape, replaying):
    value = replay._Scope(tape, replaying)
    token = replay._SCOPE.set(value)
    try:
        yield value
    finally:
        replay._SCOPE.reset(token)


from tests.common.mark_utils import arg_mark

class TestOrderedCheckpoint(unittest.TestCase):
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_independent_cursors_preserve_repeated_router_decisions(self):
        """Feature: Ordered checkpoint replay.
        Description: Record repeated router and expert calls in one region.
        Expectation: Independent cursors return each original decision and key in order.
        """
        tape = replay._Tape()
        runtime = SimpleNamespace(release_replay_lease=Mock(), statistics={'recomputations': 0})
        expert = SimpleNamespace(runtime=runtime)
        router = object()
        keys = [ExecutionKey(0, index, 0) for index in (1, 2)]
        with scope(tape, False):
            first = replay.checkpoint_route_ids(router, torch.tensor([[1.0, 0.0]]), 1)
            replay.bind_execution(expert, lambda: keys[0])
            second = replay.checkpoint_route_ids(router, torch.tensor([[0.0, 1.0]]), 1)
            replay.checkpoint_route_ids(router, torch.tensor([[0.1, 0.2]]), 1)
            replay.bind_execution(expert, lambda: keys[1])
        with scope(tape, True) as current:
            self.assertIs(replay.checkpoint_route_ids(router, torch.zeros(1, 2), 1), first)
            self.assertIs(replay.bind_execution(expert, Mock(side_effect=AssertionError)), keys[0])
            self.assertTrue(replay.is_replay_demand(keys[0]))
            self.assertIs(replay.checkpoint_route_ids(router, torch.zeros(1, 2), 1), second)
            replay.checkpoint_route_ids(router, torch.zeros(1, 2), 1)
            self.assertIs(replay.bind_execution(expert, Mock(side_effect=AssertionError)), keys[1])
            self.assertEqual((current.expert_cursor, current.route_cursor), (2, 3))
            with self.assertRaisesRegex(RuntimeError, '不存在'):
                replay.bind_execution(expert, Mock())
            with self.assertRaisesRegex(RuntimeError, 'extra routing'):
                replay.checkpoint_route_ids(router, torch.zeros(1, 2), 1)
        runtime.release_replay_lease.assert_called_once_with(keys[0])
        self.assertEqual(runtime.statistics['recomputations'], 2)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_wrong_objects_do_not_consume_records_or_release_previous_lease(self):
        """Feature: Checkpoint replay admission.
        Description: Replay with a router or binding different from the recorded object.
        Expectation: Rejection leaves both cursors and the preceding lease unchanged.
        """
        expert, router = object(), object()
        tape = replay._Tape(expert_calls=[(expert, object())], route_calls=[(router, torch.ones(1, 1))])
        with scope(tape, True) as current:
            with self.assertRaisesRegex(RuntimeError, '顺序'):
                replay.bind_execution(object(), Mock())
            with self.assertRaisesRegex(RuntimeError, 'router order'):
                replay.checkpoint_route_ids(object(), torch.ones(1, 1), 1)
            self.assertEqual((current.expert_cursor, current.route_cursor), (0, 0))
        self.assertIsNone(replay._SCOPE.get())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_replay_uses_current_home_fence_and_preserves_reverse_completion(self):
        """Feature: Replay and true backward ordering.
        Description: Release an intermediate replay lease, then complete the true backwards.
        Expectation: Replay uses its current home fence and true backward retires keys in reverse order.
        """
        runtime = _RecordedLifecycle(2)
        first, last = runtime.keys
        with patch.object(
            runtime,
            '_record_weight_dependency',
            side_effect=['old_prefetch', 'current_R_home', 'last_home', 'B_exit', 'current_B_home'],
        ):
            runtime.prepare_restored_weights(first)
            with patch(
                'hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle.is_replay_demand',
                side_effect=lambda key: key == first,
            ):
                runtime.prepare_restored_weights(first)
            self.assertEqual(runtime.submissions, [(first, ('current_R_home',))])
            # Borrow Service's actual dedicated release guard; only the physical leaf is mocked.
            runtime.release_expert_weight_lease = lambda key: runtime.weight_leases.pop(key)
            MoonEPExecutionService.release_replay_lease(runtime, first)
            runtime.prepare_restored_weights(last)
            runtime.retire_backward(last)
            runtime.prepare_restored_weights(first)
            runtime.retire_backward(first)
        self.assertEqual(
            runtime.submissions,
            [(first, ('current_R_home',)), (last, ('last_home',)), (first, ('current_B_home', 'B_exit'))],
        )
        self.assertFalse(runtime.replay_released)
        self.assertFalse(runtime.trace)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_exception_restores_prefetch_and_does_not_mask_original_error(self):
        """Feature: Checkpoint replay cleanup.
        Description: Raise an exception while forward prefetch is temporarily suspended.
        Expectation: Finally restores both prefetch objects and propagates the original exception.
        """
        runtime = _RecordedLifecycle(1)
        runtime.begin_checkpoint_replay = Mock()
        identity = object()
        tape = replay._Tape(expert_calls=[(runtime.executors[0], runtime.keys[0])], identity=identity)
        scheduler = SimpleNamespace(forward_prefetch_cells=[object()], _backup_forward_fetch=object())
        block = torch.nn.Module()
        block.hsdp_scheduler = scheduler
        previous = scheduler.forward_prefetch_cells, scheduler._backup_forward_fetch
        with patch.object(
            replay, 'get_recompute_state', return_value=SimpleNamespace(is_recomputing=True, invocation_id=identity)
        ):
            with self.assertRaisesRegex(ValueError, 'original error'):
                with replay._phase(block, tape, True):
                    self.assertEqual(scheduler.forward_prefetch_cells, [])
                    raise ValueError('original error')
        self.assertIs(scheduler.forward_prefetch_cells, previous[0])
        self.assertIs(scheduler._backup_forward_fetch, previous[1])
        self.assertIsNone(replay._SCOPE.get())
