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
"""CPU coverage of sparse MoonEP route conservation and inverse placement."""

import unittest
from dataclasses import astuple

import torch

from hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.expert_execution_plan import (
    compile_routed_rank_route,
)
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestSparsePlan(unittest.TestCase):
    """Validate individual selection ownership, including empty ranks and tails."""

    def test_empty_routes_have_no_tasks(self):
        """Zero rows create neither artificial slots nor zero-length messages."""
        counts = torch.zeros(2, 4, dtype=torch.int64)
        allocation = torch.zeros(4, 2, dtype=torch.int64)
        routes = [compile_routed_rank_route(counts, allocation, rank) for rank in range(2)]
        for route in routes:
            self.assertEqual(route.active_experts, ())
            self.assertEqual(route.outgoing, ())
            self.assertEqual(route.incoming, ())

    def test_random_routes_are_bijective(self):
        """An independent row-by-row oracle checks conservation and exact order."""
        generator = torch.Generator().manual_seed(2718)
        for ranks in (1, 2, 3, 16):
            for trial in range(12):
                experts = 2 * ranks
                counts = torch.randint(0, 5, (ranks, experts), generator=generator)
                allocation = torch.zeros(experts, ranks, dtype=torch.int64)
                expected = [[] for _ in range(ranks)]
                source_rows = [[] for _ in range(ranks)]
                for expert in range(experts):
                    rows = [(src, expert, row) for src in range(ranks) for row in range(int(counts[src, expert]))]
                    destinations = torch.randint(ranks, (len(rows),), generator=generator).sort().values.tolist()
                    for row, dst in zip(rows, destinations):
                        allocation[expert, dst] += 1
                        expected[dst].append(row)
                    for src in range(ranks):
                        source_rows[src].extend(row for row in rows if row[0] == src)
                routes = [compile_routed_rank_route(counts, allocation, rank) for rank in range(ranks)]
                actual = [[None] * route.received_rows for route in routes]
                seen = [set() for _ in range(ranks)]
                for route in routes:
                    for edge in route.outgoing:
                        for offset in range(edge.rows):
                            row = edge.source_row + offset
                            self.assertNotIn(row, seen[edge.source])
                            seen[edge.source].add(row)
                            target_row = edge.target_row + offset
                            self.assertIsNone(actual[edge.target][target_row])
                            actual[edge.target][target_row] = source_rows[edge.source][row]
                with self.subTest(ranks=ranks, trial=trial):
                    self.assertEqual(actual, expected)
                    self.assertEqual([len(rows) for rows in seen], [len(rows) for rows in source_rows])

    def test_local_first_retains_rows_without_changing_allocation(self):
        """Local matching reduces remote rows while keeping both target quotas."""
        counts = torch.tensor([[4], [4], [4]], dtype=torch.int64)
        allocation = torch.tensor([[6, 6, 0]], dtype=torch.int64)
        original = [compile_routed_rank_route(counts, allocation, rank) for rank in range(3)]
        routes = [compile_routed_rank_route(counts, allocation, rank, local_first=True) for rank in range(3)]
        original_remote = sum(edge.rows for route in original for edge in route.outgoing if edge.source != edge.target)
        remote = sum(edge.rows for route in routes for edge in route.outgoing if edge.source != edge.target)
        self.assertEqual(original_remote, 6)
        self.assertEqual(remote, 4)
        self.assertEqual([route.received_rows for route in routes], [6, 6, 0])
        for route in routes:
            route.validate()

    def test_local_first_is_bijective_and_maximizes_local_rows(self):
        """An independent token oracle checks coverage, expert identity and inverse return."""
        generator = torch.Generator().manual_seed(9917)
        for ranks in (1, 2, 3, 16):
            for trial in range(8):
                experts = 2 * ranks
                counts = torch.randint(0, 5, (ranks, experts), generator=generator)
                allocation = torch.zeros(experts, ranks, dtype=torch.int64)
                source_rows = [[] for _ in range(ranks)]
                for expert in range(experts):
                    for source in range(ranks):
                        for ordinal in range(int(counts[source, expert])):
                            source_rows[source].append((source, expert, ordinal))
                            allocation[expert, int(torch.randint(ranks, (), generator=generator))] += 1
                original = [compile_routed_rank_route(counts, allocation, rank) for rank in range(ranks)]
                routes = [compile_routed_rank_route(counts, allocation, rank, local_first=True)
                          for rank in range(ranks)]
                targets = [[None] * route.received_rows for route in routes]
                returned = [[None] * len(rows) for rows in source_rows]
                seen = [set() for _ in range(ranks)]
                for rank, route in enumerate(routes):
                    route.validate()
                    self.assertEqual(route.active_experts, original[rank].active_experts)
                    self.assertEqual(route.boundaries, original[rank].boundaries)
                    self.assertEqual(route.source_rows, original[rank].source_rows)
                    for edge in route.outgoing:
                        for offset in range(edge.rows):
                            source_row, target_row = edge.source_row + offset, edge.target_row + offset
                            self.assertNotIn(source_row, seen[rank])
                            seen[rank].add(source_row)
                            self.assertIsNone(targets[edge.target][target_row])
                            token = source_rows[rank][source_row]
                            self.assertEqual(token[1], edge.expert)
                            targets[edge.target][target_row] = token
                for route in routes:
                    for edge in route.incoming:
                        for offset in range(edge.rows):
                            token = targets[route.rank][edge.target_row + offset]
                            self.assertIsNone(returned[edge.source][edge.source_row + offset])
                            returned[edge.source][edge.source_row + offset] = (
                                (token[0] * 100 + token[2]) * (edge.expert + 1)
                            )
                with self.subTest(ranks=ranks, trial=trial):
                    self.assertEqual(sorted(astuple(edge) for route in routes for edge in route.outgoing),
                                     sorted(astuple(edge) for route in routes for edge in route.incoming))
                    self.assertEqual([len(rows) for rows in seen], [len(rows) for rows in source_rows])
                    for rank, rows in enumerate(targets):
                        expected_experts = [expert for expert in range(experts)
                                            for _ in range(int(allocation[expert, rank]))]
                        self.assertEqual([row[1] for row in rows], expected_experts)
                        expected = [(src * 100 + ordinal) * (expert + 1)
                                    for src, expert, ordinal in source_rows[rank]]
                        self.assertEqual(returned[rank], expected)
                    local = sum(edge.rows for route in routes for edge in route.outgoing
                                if edge.source == edge.target)
                    self.assertEqual(local, int(torch.minimum(counts, allocation.t()).sum()))
                    original_local = sum(edge.rows for route in original for edge in route.outgoing
                                         if edge.source == edge.target)
                    self.assertGreaterEqual(local, original_local)
