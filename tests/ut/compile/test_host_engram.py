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
"""Joint graph tests for sparse Host Engram replay."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import HostEngramState
from tests.common.engram_family import mock_vp_group


class _Lookup(nn.Module):
    """Exercise two lookup sites that share a single CPU-resident Engram table."""

    def __init__(self) -> None:
        super().__init__()
        self.table = HostEngramTable(
            source_weight=nn.Parameter(torch.empty(16, 3, device="meta")), logical_rows=15,
        )
        self.table.bind_planned_shard(vp_rank=0, vp_size=1, compute_dtype=torch.bfloat16)
        self.table.weight = nn.Parameter(torch.arange(48).view(16, 3).float() / 11)
        self.scale = nn.Parameter(torch.tensor([0.125, 0.25, 0.75], dtype=torch.bfloat16))
        self._hp_external_state = HostEngramState(self, {"table": self.table}, None)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Exercise distinct calls to the same table.

        Args:
            ids: Global row IDs.
        """
        return self.table(ids) * self.scale + self.table(ids.flip(0)) * 2


def _objective(model, ids):
    values = model(ids).float()
    return values.square().sum(), {"sum": values.sum()}


class TestHostEngramGraph(unittest.TestCase):
    """Validate the external gradient boundary using CPU BF16."""

    def test_replay_matches_eager(self) -> None:
        """Feature: Joint graph Host row gradients.
        Description: Trace and replay two calls across successive microbatches with different row counts.
        Expectation: Exactly one sparse contribution per call and bitwise agreement with eager.
        """
        eager, model = _Lookup(), _Lookup()
        compiler = GraphCompiler(model, _objective, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        ids = torch.tensor([1, 1, 1, 14])
        compiler.compile(ids=ids)
        self.assertEqual(model.table.lookup_requests, 0)
        self.assertFalse(model.table.pending_chunks)
        self.assertNotIn("table.weight", compiler.joint_graph.state_fqns)
        self.assertNotIn("table.weight", compiler.joint_graph.param_names)
        for batch in (ids, torch.tensor([0, 2, 3, 14])):
            expected, named = _objective(eager, batch)
            expected.backward()
            actual, metrics = compiler.forward_backward(ids=batch)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(metrics["sum"], named["sum"]))
            self.assertTrue(torch.equal(eager.scale.grad, model.scale.grad))
            self.assertIsNone(model.table.weight.grad)
            sparse = model.table.coalesce_pending()
            reference = eager.table.coalesce_pending()
            self.assertTrue(torch.equal(sparse.indices(), reference.indices()))
            self.assertTrue(torch.equal(sparse.values(), reference.values()))
            with torch.no_grad():
                for module in (eager, model):
                    module.table.weight[14].add_(1)
        self.assertEqual(len(model.table.pending_chunks), 4)
        self.assertEqual(model.table.lookup_requests, 16)
        self.assertEqual(model.table.lookup_unique_ids, 12)
        self.assertEqual(model.table.host_to_device_bytes, 12 * 3 * 2)

    def test_rejects_partitioned_table_before_tracing(self) -> None:
        """Feature: Host graph topology validation.
        Description: Bind an owner whose first row is the VP shard boundary.
        Expectation: Graph compilation stops before treating local IDs as global IDs.
        """
        model = _Lookup()
        table = model.table
        table.partition = replace(table.partition, vp_rank=1, vp_size=2, vp_group=mock_vp_group(2, 1))
        self.assertEqual(table.global_row_start, 8)
        compiler = GraphCompiler(model, _objective, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "VP=1"):
            compiler.compile(ids=torch.tensor([7, 8]))
        self.assertEqual(table.lookup_requests, 0)

    def test_failed_replay_does_not_commit_rows(self) -> None:
        """Feature: Aligned validation on graph replay.
        Description: Request a padding row and simulate a remote failure with locally valid IDs.
        Expectation: Neither failure commits gradients or contaminates a subsequent replay.
        """
        model = _Lookup()
        compiler = GraphCompiler(model, _objective, PassConfig(fsdp_enabled=False), device=torch.device("cpu"))
        ids = torch.tensor([1, 14])
        compiler.compile(ids=ids)
        with self.assertRaisesRegex(IndexError, "logical table"):
            compiler.forward_backward(ids=torch.tensor([1, 15]))
        model.table.partition = replace(model.table.partition, mesh_context=SimpleNamespace(device_mesh=object()))
        with patch("hyper_parallel.distributed.vocab_parallel.validation.stage_reduce_scalar") as reduce:
            reduce.side_effect = lambda error, *_: error.fill_(1)
            with self.assertRaisesRegex(IndexError, "logical table"):
                compiler.forward_backward(ids=ids)
        model.table.partition = replace(model.table.partition, mesh_context=None)
        self.assertFalse(model.table.pending_chunks)
        compiler.forward_backward(ids=ids)
        self.assertEqual(len(model.table.pending_chunks), 2)
