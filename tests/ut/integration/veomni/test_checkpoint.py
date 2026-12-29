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
"""CPU regression tests for VeOmni replica optimizer checkpoint plans."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint.planner import WriteItemType

from hyper_parallel.core.distributed_checkpoint.metadata import CHUNK_INFO, ChunkStorageMetadata, FlatChunkInfo
from hyper_parallel.core.optimizer.replica_dedup_optimizer import ShardedOptimizer
from hyper_parallel.integration.veomni.checkpoint import build_planner_bindings, optimizer_save_state
from hyper_parallel.integration.veomni.optimizer import build_optimizer_state_binding


class _LoadPlanner(DefaultLoadPlanner):
    """Reproduce VeOmni's read plan hook without importing VeOmni."""

    def create_local_plan(self):
        return self._create_read_plan()

    def _create_read_plan(self):
        return super().create_local_plan()


def _payload(tensor, chunks):
    boxes = tuple(ChunkStorageMetadata(offset, size) for offset, size in chunks)
    setattr(tensor, CHUNK_INFO, FlatChunkInfo(boxes, (2, 3)))
    return {"_hp_replica_state": {"version": 1}, "state.weight.exp_avg": tensor}


class TestCheckpoint(unittest.TestCase):
    """Exercise flat moments split across the row boundary of a logical weight."""

    def setUp(self):
        native = SimpleNamespace(_ExtraParallelSavePlanner=DefaultSavePlanner, _ModelStrictLoadPlanner=_LoadPlanner)
        (_, self.save_type), (_, self.load_type) = build_planner_bindings(native)

    def test_flat_owner_change_after_cpu_staging(self):
        """Independent staging cannot erase offsets or turn views into replicas."""
        plans = []
        writers = []
        for start, chunks in [
            (0, [((0, 0), (1, 2))]),
            (2, [((0, 2), (1, 1)), ((1, 0), (1, 1))]),
            (4, [((1, 1), (1, 2))]),
        ]:
            data = torch.arange(start, start + 2, dtype=torch.float32)
            payload = optimizer_save_state(_payload(data, chunks))
            payload["state.weight.exp_avg"] = data.clone()
            writer = self.save_type()
            writer.set_up_planner({"optimizer": payload}, is_coordinator=start == 0)
            plans.append(writer.create_local_plan())
            writers.append(writer)
        plans, metadata = writers[0].create_global_plan(plans)
        key = "optimizer.state.weight.exp_avg"
        self.assertEqual(metadata.state_dict_metadata[key].size, torch.Size([2, 3]))
        self.assertEqual(len(metadata.state_dict_metadata[key].chunks), 4)
        values = {}
        for writer, plan in zip(writers, plans):
            for item in plan.items:
                if item.index.fqn == key:
                    self.assertEqual(item.type, WriteItemType.SHARD)
                    values[item.index] = writer.resolve_data(item)

        result = torch.empty(6)
        reader = self.load_type()
        payload = _payload(result, [((0, 0), (2, 3))])
        reader.set_up_planner({"optimizer": payload}, metadata)
        for item in reader.create_local_plan().items:
            if item.dest_index.fqn == key:
                reader.resolve_tensor(item).copy_(values[item.storage_index])
        torch.testing.assert_close(result, torch.arange(6, dtype=torch.float32))

    def test_optimizer_wrapper_uses_owner_state(self):
        """Do not pass a ShardedOptimizer through torch.optim's iterable fallback."""
        optimizer = Mock(spec=ShardedOptimizer)
        optimizer.optimizers_dict = {}
        optimizer.state_dict.return_value = _payload(torch.ones(6), [((0, 0), (2, 3))])
        _, state_type = build_optimizer_state_binding(SimpleNamespace)
        state = state_type(optimizer=optimizer, _load=False)
        self.assertIn("state.weight.exp_avg", state.state_dict())
        state._load = True
        self.assertIs(state.state_dict(), optimizer.load_template.return_value)
        state.load_state_dict({"value": 1})
        optimizer.load_state_dict.assert_called_once_with({"value": 1})

    def test_missing_optimizer_shard_is_not_a_partial_load(self):
        """Never keep the fresh template as though it were a recovered moment."""
        writer = self.save_type()
        state = {"_hp_replica_state": {"version": 1}}
        writer.set_up_planner({"optimizer": state}, is_coordinator=True)
        _, metadata = writer.create_global_plan([writer.create_local_plan()])
        reader = self.load_type(allow_partial_load=True)
        target = _payload(torch.zeros(6), [((0, 0), (2, 3))])
        reader.set_up_planner({"optimizer": target}, metadata)
        with self.assertRaisesRegex(ValueError, "Missing sharded optimizer tensor"):
            reader.create_local_plan()

    def test_native_optimizer_preserves_partial_loading(self):
        """The sharded path must not change VeOmni's sparse optimizer semantics."""
        writer = self.save_type()
        writer.set_up_planner({"optimizer": {"step": 2}}, is_coordinator=True)
        _, metadata = writer.create_global_plan([writer.create_local_plan()])
        reader = self.load_type(allow_partial_load=True)
        reader.set_up_planner({"optimizer": {"step": 0, "unused": torch.empty(3)}}, metadata)
        self.assertEqual(len(reader.create_local_plan().items), 1)
