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
"""The unified allocator keeps host/tensor policy and traceability contracts."""
import unittest

import torch
from torch.fx.experimental.proxy_tensor import make_fx

from hyper_parallel.distributed.expert_parallel.moonep.routing.expert_placement import (
    prefer_local_expert_replicas,
    select_expert_allocation,
)


from tests.common.mark_utils import arg_mark

class TestExpertAllocation(unittest.TestCase):
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_replica_choice_can_reuse_an_existing_copy(self) -> None:
        """Merging into a present replica removes a copy without changing migration work."""
        counts = torch.tensor([[2, 0, 0, 0, 0, 0], [0, 4, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]])
        allocation = torch.tensor([[1, 1, 2], [2, 2, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        result = prefer_local_expert_replicas(counts, allocation)
        expected = torch.tensor([[2, 0, 2], [1, 3, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_replica_choice_preserves_random_allocation_contracts(self) -> None:
        """Independent invariants cover uneven experts, empty sources and a single rank."""
        generator = torch.Generator().manual_seed(20261128)
        for ranks in (1, 2, 4, 16):
            experts, home_count = 4 * ranks, 4
            remote = torch.arange(ranks)[None, :] != torch.arange(experts)[:, None] // home_count
            for trial in range(8):
                counts = torch.randint(0, 10, (ranks, experts), generator=generator)
                counts *= torch.randint(1, 32, (experts,), generator=generator)
                if ranks > 1:
                    counts[trial % ranks] = 0
                allocation, _ = select_expert_allocation(counts, experts, implementation='host')
                original_counts, original_allocation = counts.clone(), allocation.clone()
                result = prefer_local_expert_replicas(counts, allocation)
                with self.subTest(ranks=ranks, trial=trial):
                    torch.testing.assert_close(result.sum(dim=0), allocation.sum(dim=0), rtol=0, atol=0)
                    torch.testing.assert_close(result.sum(dim=1), counts.sum(dim=0), rtol=0, atol=0)
                    self.assertTrue(bool((result >= 0).all()))
                    self.assertEqual(int((result * remote).sum()), int((allocation * remote).sum()))
                    old_copies, copies = (allocation > 0) & remote, (result > 0) & remote
                    self.assertTrue(bool((copies.sum(dim=0) <= old_copies.sum(dim=0)).all()))
                    self.assertTrue(bool((copies.reshape(ranks, -1).sum(dim=1)
                                          <= old_copies.reshape(ranks, -1).sum(dim=1)).all()))
                    self.assertGreaterEqual(int(torch.minimum(counts, result.t()).sum()),
                                            int(torch.minimum(counts, allocation.t()).sum()))
                    torch.testing.assert_close(counts, original_counts, rtol=0, atol=0)
                    torch.testing.assert_close(allocation, original_allocation, rtol=0, atol=0)
                    torch.testing.assert_close(result, prefer_local_expert_replicas(counts, allocation), rtol=0, atol=0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_host_and_tensor_match_for_feasible_and_infeasible_tables(self):
        """Feature: Unified expert allocation.
        Description: Compare host and tensor algorithms on feasible and capacity-limited routes.
        Expectation: Feasible tables and status match exactly; infeasible host requests reject.
        """
        generator = torch.Generator().manual_seed(173)
        feasible = invalid = 0
        for ranks in (1, 2, 4):
            for capacity in (0, 1, 4):
                for _ in range(8):
                    counts = torch.randint(0, 13, (ranks, ranks * 2), generator=generator)
                    actual, status = select_expert_allocation(counts, capacity, implementation='tensor')
                    self.assertEqual(actual.shape, (ranks * 2, ranks))
                    self.assertEqual(status.shape, (7,))
                    self.assertEqual(actual.dtype, torch.int64)
                    self.assertEqual(status.dtype, torch.int64)
                    if not status[0]:
                        invalid += 1
                        with self.assertRaisesRegex(RuntimeError, '无法满足'):
                            select_expert_allocation(counts, capacity, implementation='host')
                        continue
                    feasible += 1
                    expected, reference = select_expert_allocation(counts, capacity, implementation='host')
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(status, reference, rtol=0, atol=0)
        self.assertGreater(feasible, 0)
        self.assertGreater(invalid, 0)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_static_tensor_mode_traces_without_scalar_or_host_extraction(self):
        """Feature: Device-side allocation tracing.
        Description: Trace the tensor algorithm and evaluate a different input table.
        Expectation: The graph contains no scalar extraction and agrees with eager execution.
        """
        counts = torch.tensor([[9, 2, 4, 8], [1, 3, 5, 2]])
        function = lambda value: select_expert_allocation(value, 2, implementation='tensor')
        graph = make_fx(function)(counts)
        self.assertFalse(any('_local_scalar_dense' in str(node.target) for node in graph.graph.nodes))
        for actual, expected in zip(graph(counts + 1), function(counts + 1)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
