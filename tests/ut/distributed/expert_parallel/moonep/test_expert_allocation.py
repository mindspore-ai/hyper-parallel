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
    select_expert_allocation,
)


from tests.common.mark_utils import arg_mark

class TestExpertAllocation(unittest.TestCase):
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
