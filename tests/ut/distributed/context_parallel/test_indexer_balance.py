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
"""CPU coverage and inverse routing for interval-based Indexer dispatch."""

from dataclasses import replace
from itertools import accumulate, product
import unittest

import torch

from hyper_parallel.distributed.context_parallel import indexer_balance, query_balance
from tests.common.mark_utils import arg_mark


def _best_nine_block_peak(blocks, ratio):
    """Enumerate which of nine equal blocks to split for the eight-worker test.

    Args:
        blocks: Document and first row of each block in the greedy pool.
        ratio: Compression ratio for the causal key count.
    """
    fixed = sum((q + 1) // ratio for q in (*range(2048), *range(30720, 32768)))
    peaks = []
    for split in blocks:
        full = sorted(sum(i // ratio for i in range(off + 1, off + 2049))
                      for d, off in blocks if (d, off) != split)
        chunks = [sum(i // ratio for i in range(off + 1, off + 257))
                  for off in range(split[1], split[1] + 2048, 256)]
        peaks.append(fixed + max(a + b for a, b in zip(full, reversed(chunks))))
    return min(peaks)


class TestIndexerBalance(unittest.TestCase):
    """Keep original query ownership and peer ordering through compact intervals."""

    def tearDown(self) -> None:
        """Do not retain routing or device-index cache entries across cases."""
        indexer_balance.indexer_route.cache_clear()
        indexer_balance.indexer_route_tasks.cache_clear()
        indexer_balance.indexer_task_plan.cache_clear()
        query_balance._initial_tasks.cache_clear()
        indexer_balance._device_rows.cache_clear()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_dispatch_and_return_cover_each_real_query_once(self):
        """
        Feature: Shared packed-attention planning and routing.
        Description: Compare every peer payload to original document coordinates, including empty peers.
        Expectation: Each query is dispatched once and returned to its original owner exactly.
        """
        # The final two hybrid pools have one block and nine blocks for eight workers.
        cases = (
            ((3, 5, 24), 4, 2, 8), ((1,) * 16, 4, 2, 8), ((32,), 1, 2, 8),
            ((25, 4, 27, 8), 4, 4, 16), ((19, 5, 2, 6), 4, 3, 16),
            ((32, 16, 8, 4, 4), 8, 2, 8), ((1, 3, 20), 8, 2, 8),
            ((24,), 8, None, 8), ((13, 8, 7, 2), 3, 4, 12), ((128, 40, 32), 8, 8, 128),
        )
        for lengths, size, block, threshold in cases:
            local = sum(lengths) // size
            boundaries = (0, *accumulate(lengths))
            owners = [torch.arange(rank * local, (rank + 1) * local) for rank in range(size)]
            for ratio in (1, 2):
                for mode in ("zigzag", "greedy", "hybrid"):
                    options = {"block_size": block if mode != "zigzag" else None,
                               "zigzag_min_length": threshold if mode == "hybrid" else None}
                    tasks = indexer_balance.indexer_task_plan(lengths, size, ratio, mode, **options)
                    routes = [indexer_balance.indexer_route(lengths, size, rank, ratio, mode, **options)
                              for rank in range(size)]
                    rows = [indexer_balance._device_rows(route, torch.device("cpu")) for route in routes]
                    expected = [torch.tensor([boundaries[task.document] + offset for task in assigned
                                              for offset in range(task.start, task.end)], dtype=torch.long)
                                for assigned in tasks]
                    for rank, route in enumerate(routes):
                        self.assertEqual(route.query_count, local)
                        sent, received, sources, targets = rows[rank]
                        worker = torch.full((route.query_count,), -1, dtype=torch.long)
                        worker[targets] = owners[rank][sources]
                        pieces = []
                        for peer in range(size):
                            peer_sends = owners[peer][rows[peer][0]].split(routes[peer].input_splits)
                            self.assertEqual(routes[peer].input_splits[rank], route.output_splits[peer])
                            pieces.append(peer_sends[rank])
                        worker[received] = torch.cat(pieces)
                        torch.testing.assert_close(worker, expected[rank], rtol=0, atol=0)
                        restored = torch.full((local,), -1, dtype=torch.long)
                        restored[sources] = expected[rank][targets]
                        returned = [expected[peer][rows[peer][1]].split(routes[peer].output_splits)[rank]
                                    for peer in range(size)]
                        restored[sent] = torch.cat(returned)
                        torch.testing.assert_close(restored, owners[rank], rtol=0, atol=0)

    def test_hybrid_routes_omit_only_unrelated_pairs(self):
        """
        Feature: Rank-local hybrid routing.
        Description: Rank zero owns rows of document zero and selects rows of both long documents.
        Expectation: Its complete assignment and all recipients of its data remain in the route.
        """
        lengths = (24, 8, 24, 8)
        for ratio in (1, 2):
            full = indexer_balance.indexer_task_plan(lengths, 4, ratio, "hybrid", 4, 16)
            tasks, paired = indexer_balance.indexer_route_tasks(lengths, 4, 0, ratio, "hybrid", 4, 16)
            self.assertTrue(paired)
            self.assertEqual(tasks[0], full[0])
            for rank in range(1, 4):
                self.assertEqual(tasks[rank], tuple(task for task in full[rank] if task.document != 2))
            unpaired, paired = indexer_balance.indexer_route_tasks(lengths, 4, 0, ratio, "hybrid", 4, 32)
            self.assertFalse(paired)
            self.assertIs(unpaired, indexer_balance.indexer_task_plan(lengths, 4, ratio, "hybrid", 4, 32))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_pack_leading_remainders_into_full_blocks(self):
        """
        Feature: Fixed-size scheduling blocks.
        Description: Combine document prefixes and short documents without changing within-document order.
        Expectation: All initial blocks have four rows, with a single separate remainder across the pool.
        """
        task = indexer_balance.IndexerTask
        _, blocks, tail = query_balance._initial_tasks((16, 1, 3, 4, 4), 4, 4, 16)
        self.assertEqual(blocks, ((task(3, 0, 4),), (task(4, 0, 4),), (task(2, 0, 3), task(1, 0, 1))))
        self.assertFalse(tail)
        _, blocks, tail = query_balance._initial_tasks((10, 3, 1), 2, 4, None)
        self.assertEqual(blocks, ((task(0, 2, 6),), (task(0, 6, 10),), (task(1, 0, 3), task(0, 0, 1))))
        self.assertEqual(tail, (task(0, 1, 2), task(2, 0, 1)))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_full_round_keeps_compound_block_on_one_worker(self):
        """
        Feature: Whole-block assignment.
        Description: Give three workers a full round of two complete documents and one composite block.
        Expectation: No worker splits any of those blocks in either greedy or hybrid mode.
        """
        for mode, threshold in (("greedy", None), ("hybrid", 12)):
            for ratio in (1, 2):
                tasks = indexer_balance.indexer_task_plan((1, 3, 4, 4), 3, ratio, mode, 4, threshold)
                groups = {tuple((t.document, t.start, t.end) for t in row) for row in tasks}
                self.assertEqual(groups, {((0, 0, 1), (1, 0, 3)), ((2, 0, 4),), ((3, 0, 4),)})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_pool_smaller_than_one_round_is_concatenated(self):
        """
        Feature: Equal redistribution of the last partial round.
        Description: Pool three full blocks for four workers after reserving the long document.
        Expectation: Each worker gets three consecutive rows from the pool and four zigzag rows.
        """
        for ratio in (1, 2):
            tasks = indexer_balance.indexer_task_plan((16, 1, 3, 4, 4), 4, ratio, "hybrid", 4, 16)
            pool = [(doc, q) for doc, length in ((3, 4), (4, 4), (2, 3), (1, 1)) for q in range(length)]
            actual = [frozenset((t.document, q) for t in row if t.document for q in range(t.start, t.end))
                      for row in tasks]
            self.assertCountEqual(actual, [frozenset(pool[i:i + 3]) for i in range(0, 12, 3)])
            self.assertEqual([sum(t.length for t in row) for row in tasks], [7] * 4)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_match_equal_shares_to_existing_loads(self):
        """
        Feature: Combine an extra block and a global tail into one last round.
        Description: Three workers receive a zigzag pair, one whole block and one two-row share each.
        Expectation: The heaviest share goes to the lightest worker, keeping both documents isolated.
        """
        plan = indexer_balance.indexer_task_plan((13, 8, 7, 2), 3, 1, "hybrid", 4, 12)
        rows = [[(t.document, pos) for t in ts for pos in range(t.start, t.end)] for ts in plan]
        self.assertEqual([len(worker) for worker in rows], [10, 10, 10])
        # Fixed pairs cost 30 each, intact blocks cost 22, 10, 7. The shares in
        # concatenation order cost 11, 15, 3. Assigning in rank order would peak at 63.
        self.assertEqual([sum(pos + 1 for _, pos in worker) for worker in rows], [55, 51, 52])
        for worker, share in zip(rows, (((3, 1), (0, 0)), ((1, 4), (1, 5)), ((1, 6), (1, 7)))):
            self.assertTrue(set(share).issubset(worker))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_hybrid_distributes_only_the_extra_block(self):
        """
        Feature: Hybrid Indexer assignment with nine equal blocks on eight workers.
        Description: Check the zigzag pairs, intact blocks and contiguous shares of the one extra block.
        Expectation: Each worker gets 6400 rows and the best possible peak for this constrained example.
        """
        whole_blocks = list(product((1, 2), range(0, 8192, 2048)))
        for ratio in (1, 2):
            plan = indexer_balance.indexer_task_plan((32768, 10240, 8192), 8, ratio, "hybrid", 2048, 16384)
            work, intact, shares = [], [], []
            for rank, tasks in enumerate(plan):
                rows = [(task.document, q) for task in tasks for q in range(task.start, task.end)]
                self.assertEqual(len(rows), 6400)
                paired = [(0, block * 2048 + i) for block in (rank, 15 - rank) for i in range(2048)]
                self.assertEqual(rows[:4096], paired)
                # Only the extra block of the second document starts at row 8192.
                whole = [(doc, q) for doc, q in rows[4096:] if q < 8192]
                doc, start = whole[0]
                self.assertEqual(whole, [(doc, q) for q in range(start, start + 2048)])
                intact.append((doc, start))
                share = [q for doc, q in rows if doc == 1 and q >= 8192]
                self.assertEqual(share, list(range(share[0], share[0] + 256)))
                shares.append(share[0])
                work.append(sum((q + 1) // ratio for _, q in rows))
            self.assertCountEqual(intact, whole_blocks)
            self.assertCountEqual(shares, range(8192, 10240, 256))
            self.assertEqual(max(work), _best_nine_block_peak([*whole_blocks, (1, 8192)], ratio))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_hybrid_balances_complete_rounds(self):
        """
        Feature: Hybrid Indexer assignment with complete rounds.
        Description: Distribute two identical short documents as sixteen blocks on eight workers.
        Expectation: Pairing expensive and cheap whole blocks gives equal work on all eight workers.
        """
        for ratio in (1, 2):
            plan = indexer_balance.indexer_task_plan((32768, 8192, 8192), 8, ratio, "hybrid", 1024, 16384)
            work = [sum((q + 1) // ratio for task in tasks for q in range(task.start, task.end)) for tasks in plan]
            self.assertEqual(min(work), max(work))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_cached_hash_keeps_full_route_equality(self):
        """
        Feature: Shared packed-attention planning and routing.
        Description: Cache identity includes segment geometry even when the payload permutation matches.
        Expectation: Hash collisions cannot alias distinct route geometries in a cache.
        """
        route = indexer_balance.indexer_route((3, 29), 4, 0, 2, "greedy", 2)
        copied = replace(route)
        self.assertEqual(route, copied)
        self.assertEqual(hash(route), hash(copied))
        changed = replace(route, segments=())
        self.assertNotEqual(route, changed)
        # Equal hashes must not allow a different route to reuse cached indices.
        object.__setattr__(changed, "_cached_hash", hash(route))
        self.assertEqual(len({route: 1, copied: 2, changed: 3}), 2)
