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
"""Check replica transfer layouts without device collectives."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.core.optimizer.replica_dedup_config import ReplicaDedupConfig
from hyper_parallel.core.optimizer.replica_dedup_planner import ReplicaDomain, ReplicaPlanner, Shard
from hyper_parallel.core.optimizer.replica_dedup_sync import ReplicaSync


def _layout(lengths, replicas):
    params = [nn.Parameter(torch.zeros(length)) for length in lengths]
    entries = [Shard(str(index), param, param) for index, param in enumerate(params)]
    order = tuple(reversed(range(replicas)))
    domain = ReplicaDomain(None, order, 0, order)
    return entries, domain


class TestReplicaSync(unittest.TestCase):
    """Check ordering, effective lengths and collective dependencies."""

    @torch.no_grad()
    def test_flat_uneven(self):
        """Flat windows preserve every logical element, even with empty owners."""
        planner = ReplicaPlanner(ReplicaDedupConfig(), False, {})
        for lengths in ((0, 0), (0, 1, 1), (5, 12), (13, 2, 8, 1)):
            for replicas in (2, 3, 4, 8):
                for width in (1, 4, 7):
                    with self.subTest(lengths=lengths, replicas=replicas, width=width):
                        entries, domain = _layout(lengths, replicas)
                        budget = replicas * width
                        windows = planner._flat(entries, domain, budget)
                        ops = ReplicaSync({"test": windows}).batches["test"]
                        expected = torch.arange(1, sum(lengths) + 1, dtype=torch.float32)
                        seen = torch.zeros_like(expected)
                        for op in ops:
                            self.assertLessEqual(op.width, width)
                            buffer = torch.zeros(replicas, op.width)
                            for owner, parts in enumerate(op.segments):
                                for part in parts:
                                    start = sum(lengths[:int(part.shard.name)]) + part.start
                                    end = start + part.length
                                    self.assertGreaterEqual(start, owner * len(expected) // replicas)
                                    self.assertLessEqual(end, (owner + 1) * len(expected) // replicas)
                                    seen[start:end] += 1
                                    slot = buffer[domain.gather_order[owner]]
                                    slot.narrow(0, part.offset, part.length).copy_(expected[start:end])
                            for slot, parts in zip(domain.gather_order, op.segments):
                                ReplicaSync._copy_segments(parts, buffer[slot], False)
                        self.assertTrue(torch.equal(seen, torch.ones_like(seen)))
                        self.assertTrue(torch.equal(torch.cat([s.local for s in entries]), expected))

    def test_flat_keeps_planned_windows(self):
        """Feature: Flat transfer order.
        Description: Compile full and uneven tail windows without a model or FSDP runtime.
        Expectation: The scheduler uses the original segment lists in planner order.
        """
        entries, domain = _layout((4, 1, 4, 1), 2)
        windows = ReplicaPlanner(ReplicaDedupConfig(), False, {})._flat(entries, domain, 8)
        ops = ReplicaSync({"test": windows}).batches["test"]
        self.assertEqual([op.width for op in ops], [4, 1])
        for op, window in zip(ops, windows):
            self.assertIs(op.segments, window.segments)

    def test_whole_keeps_broadcast_order(self):
        """No whole interval may change source, offset or chunk membership."""
        entries, domain = _layout((1, 7, 2, 17, 3), 2)
        windows = ReplicaPlanner(ReplicaDedupConfig(), False, {})._whole(entries, domain, 4)
        expected = [(owner, chunk) for window in windows for owner, parts in enumerate(window.segments)
                    for chunk in ReplicaSync._broadcast_chunks(parts, window.width)]
        ops = ReplicaSync({"test": windows}).batches["test"]
        self.assertEqual([(op.source, op.segments[op.source]) for op in ops], expected)

    def test_stream_dependencies(self):
        """Feature: In-step replica synchronization.
        Description: Submit two stages and finish once on a mocked accelerator.
        Expectation: Only the side stream waits between stages. The caller joins at the end.
        """
        entries, domain = _layout((3, 7), 1)
        windows = ReplicaPlanner(ReplicaDedupConfig(), False, {})._whole(entries, domain, 4)
        batches = {("muon", i): [window] for i, window in enumerate(windows)}
        with patch("torch.get_device_module") as backend:
            device = backend.return_value
            current = device.current_stream.return_value
            scheduler = ReplicaSync(batches, torch.device("cpu"))
            for key in batches:
                scheduler.submit(key)
                current.wait_stream.assert_not_called()
            self.assertEqual(scheduler.stream.wait_stream.call_count, 2)
            scheduler.stream.wait_stream.assert_called_with(current)
            scheduler.finish()
            current.wait_stream.assert_called_once_with(scheduler.stream)
            device.Event.assert_not_called()

    @torch.no_grad()
    def test_same_plan_for_overlap_and_restore(self) -> None:
        """Feature: Shared synchronous and staged replica transfers.
        Description: Replay a padded Flat gather and fused Whole broadcasts from BF16 model shards.
        Expectation: Both modes publish identical weights and wait before unpacking asynchronous results.
        """
        planner = ReplicaPlanner(ReplicaDedupConfig(), True, {})
        domain = ReplicaDomain(Mock(), (2, 0), 0, (1, 0))
        flat, _ = _layout((5,), 2)
        whole, _ = _layout((2, 2, 2, 2), 2)
        for shard in flat + whole:
            shard.view = shard.model = nn.Parameter(shard.model.bfloat16())
        batches = {"flat": planner._flat(flat, domain, 6), "whole": planner._whole(whole, domain, 8)}
        for shard in flat + whole:
            if shard.param is not None:
                shard.param.fill_(3.25)

        calls = []

        def complete(output, values, async_op):
            if async_op:
                return Mock(wait=lambda: output.copy_(values))
            output.copy_(values)
            return None

        def gather(output, source, *, group, async_op):
            self.assertIs(group, domain.group)
            self.assertEqual(source.tolist(), [3.25, 3.25, 0])
            calls.append(("flat", async_op))
            return complete(output, torch.cat([source.new_full((3,), 5), source]), async_op)

        def broadcast(data, *, src, group, async_op):
            self.assertIs(group, domain.group)
            calls.append((src, async_op))
            if src == 2:
                self.assertEqual(data.tolist(), [3.25] * 4)
            return complete(data, data.clone() if src == 2 else torch.full_like(data, 7), async_op)

        with patch.object(ReplicaSync, "_verify_order"), patch("torch.get_device_module"), \
                patch("torch.distributed.all_gather_into_tensor", gather), \
                patch("torch.distributed.broadcast", broadcast):
            sync = ReplicaSync(batches, torch.device("cpu"))
            for overlap in (True, False):
                calls.clear()
                for shard in flat + whole:
                    shard.model.zero_()
                for key in batches:
                    sync.submit(key, synchronous=not overlap)
                if overlap:
                    sync.finish()
                self.assertEqual(calls, [("flat", overlap), (2, overlap), (0, overlap)])
                self.assertEqual(flat[0].local.tolist(), [3.25, 3.25, 5, 5, 5])
                self.assertEqual([s.local.tolist() for s in whole], [[3.25] * 2, [7] * 2] * 2)
            self.assertEqual(sync.stream.wait_stream.call_count, 2)
