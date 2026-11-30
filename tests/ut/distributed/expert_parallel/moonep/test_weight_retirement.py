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
"""CPU-only state, error admission, and lifetime checks for parked W storage."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from hyper_multicore.routed_experts import PhaseArena

import hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.expert_parameter_resources as moon_backends_native_expert_parameter_resources
import hyper_parallel.distributed.expert_parallel.moonep.context_execution_service as service_module
import hyper_parallel.distributed.expert_parallel.moonep.expert_binding as adapters
from tests.common.mark_utils import arg_mark
from tests.ut.distributed.expert_parallel.moonep.test_pool import _Streams


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestWeightRetirement(unittest.TestCase):
    """Use real CPU storage and mock only stream/communication boundaries."""

    def setUp(self) -> None:
        """Create a two-rank domain without creating a process group or device."""
        self.streams = _Streams()
        self.distributed = Mock()
        self.distributed.get_world_size.return_value = 2
        self.enterContext(patch.object(torch, "npu", self.streams, create=True))
        self.records = self.enterContext(patch.object(torch.Tensor, "record_stream"))
        self.enterContext(patch.object(moon_backends_native_expert_parameter_resources, "dist", self.distributed))
        self.shapes = ((2, 4), (2, 2))
        self.home = (torch.ones((1, 2, 4), dtype=torch.bfloat16), torch.ones((1, 2, 2), dtype=torch.bfloat16))

    def _domain(self, *, capacity: int = 1) -> moon_backends_native_expert_parameter_resources.TransferDomain:
        domain = moon_backends_native_expert_parameter_resources.TransferDomain(
            object(), 0, torch.device("cpu"), stream=self.streams.Stream()
        )
        domain.admit(1, capacity, self.shapes, (True, False))
        return domain

    def _lease(
        self, domain: moon_backends_native_expert_parameter_resources.TransferDomain
    ) -> moon_backends_native_expert_parameter_resources.WeightLease:
        slot, generation, remote = domain._claim_slot((0, 1))
        return moon_backends_native_expert_parameter_resources.WeightLease(
            remote, Mock(), domain._lease_owner, slot, generation
        )

    def test_drop_refs_keeps_old_view_bytes_fences_and_generation(self) -> None:
        """Retiring never invalidates external queued views or drains a stream."""
        domain = self._domain()
        lease = self._lease(domain)
        view = domain._pool.slots[0].matrices["gate"]
        view.fill_(5)
        saved = view.clone()
        domain.release_lease(lease)
        slot = domain._pool.slots[0]
        generation, event = slot.generation, slot.last_read
        before = domain.reserved_bytes
        stream_calls = list(domain.stream.mock_calls)
        compute_calls = list(self.streams.compute.mock_calls)
        domain.drain = Mock(side_effect=AssertionError("retire must not drain"))

        self.assertEqual(domain.retire_storage(), before)
        self.assertEqual(domain.reserved_bytes, 0)
        self.assertTrue(domain.parked)
        self.assertEqual(domain.retire_storage(), 0)
        self.assertEqual(slot.generation, generation)
        self.assertIs(slot.last_read, event)
        self.assertEqual(domain.stream.mock_calls, stream_calls)
        self.assertEqual(self.streams.compute.mock_calls, compute_calls)
        self.distributed.all_reduce.assert_not_called()
        torch.testing.assert_close(view, saved)
        domain.drain.assert_not_called()

    def test_restore_preserves_slot_identity_and_waits_old_last_read(self) -> None:
        """New storage follows the original slot fence on the first new borrow."""
        domain = self._domain()
        lease = self._lease(domain)
        domain.release_lease(lease)
        slot = domain._pool.slots[0]
        event, generation = slot.last_read, slot.generation
        old = slot.matrices["gate"]
        domain.retire_storage()

        domain.restore_storage()
        self.assertIs(domain._pool.slots[0], slot)
        self.assertIs(slot.last_read, event)
        self.assertEqual(slot.generation, generation)
        self.assertFalse(domain.parked)
        self.assertNotEqual(slot.matrices["gate"].data_ptr(), old.data_ptr())
        self.assertTrue(slot.matrices["gate"].transpose(-2, -1).is_contiguous())
        self.distributed.all_reduce.assert_not_called()
        again = self._lease(domain)
        domain.stream.wait_event.assert_called_with(event)
        self.assertEqual(again.generation, generation + 1)

    def test_local_failure_clears_partial_restoration_without_control(self) -> None:
        """A local restoration failure clears new storage before any payload can be submitted."""
        domain = self._domain()
        domain.retire_storage()
        with patch.object(domain._pool, "restore_slots", side_effect=MemoryError("local allocation")):
            with self.assertRaisesRegex(RuntimeError, "replica preparation failed"):
                domain.restore_storage()
        self.assertTrue(domain.poisoned)
        self.assertTrue(domain.parked)
        self.distributed.all_reduce.assert_not_called()
        self.distributed.all_to_all_single.assert_not_called()

    def _runtime(self) -> tuple[service_module.MoonEPExecutionService, tuple]:
        with patch.object(adapters.dist, "get_rank", return_value=0):
            experts = [
                adapters.MegakernelExpertBinding(
                    torch.nn.Module(),
                    Mock(return_value=self.home),
                    ep_group=object(),
                    ep_size=2,
                    num_experts=2,
                    top_k=1,
                )
                for _ in range(2)
            ]
        runtime = service_module.MoonEPExecutionService(experts, execution_backend="megakernel_managed")
        runtime.resources.arena = PhaseArena("cpu")
        runtime.resources.workspace = SimpleNamespace(device=torch.device("cpu"), metadata={})
        runtime.resources.weight_domain = self._domain()
        route = SimpleNamespace(active_experts=(0,))
        for expert in experts:
            expert.shapes, expert.transposed = self.shapes, (True, False)
            key = runtime.create_execution_key(expert)
            runtime.executions[key] = expert, SimpleNamespace(route=route, weight_transfer=None)
        return runtime, tuple(runtime.trace)

    def test_completed_step_reuses_restored_storage_in_next_original_forward(self) -> None:
        """Restoration belongs to one F/B pair, and optimizer version advance is unchanged."""
        runtime, keys = self._runtime()
        runtime.retire_forward_scratch(keys[-1], requires_backward=True)
        runtime.policy.backward_active = True
        runtime.policy.backward_token = tuple(reversed(keys))
        runtime.resources.weight_domain.materialize = Mock(return_value=SimpleNamespace(remote={}, ready=Mock()))
        runtime._restore_megakernel_weights_at_demand(keys[-1])
        runtime._restore_megakernel_weights_at_demand(keys[-1])
        runtime.resources.weight_domain.materialize.assert_not_called()
        self.distributed.all_reduce.assert_not_called()
        self.assertEqual(runtime.statistics["weight_storage_restores"], 1)
        runtime.prepare_expert_weights(keys[-1])
        self.distributed.all_reduce.assert_not_called()
        runtime.weight_leases.clear()
        runtime.trace.clear()
        runtime.executions.clear()
        runtime.policy.backward_active = False
        runtime.policy.backward_token = None
        runtime.finish_step()
        self.assertEqual(runtime.version, 1)
        self.assertFalse(runtime.resources.weight_domain.parked)
        self.distributed.reset_mock()
        expert = runtime.executors[0]
        key = runtime.create_execution_key(expert)
        runtime.executions[key] = expert, SimpleNamespace(
            route=SimpleNamespace(active_experts=(0,)), weight_transfer=None
        )
        runtime.prepare_expert_weights(key)
        self.distributed.all_reduce.assert_not_called()
