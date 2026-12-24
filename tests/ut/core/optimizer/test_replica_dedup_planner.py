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
"""Replica ownership and stage plans without optimizer construction or collectives."""

import unittest
from unittest.mock import Mock

import torch
from torch import nn

from hyper_parallel.core.optimizer.replica_dedup_config import ReplicaDedupConfig
from hyper_parallel.core.optimizer.replica_dedup_planner import ReplicaDomain, ReplicaPlanner, Shard


def _plan(lengths, rank, mode, budget):
    params = [nn.Parameter(torch.zeros(n, dtype=torch.bfloat16)) for n in lengths]
    entries = [Shard(str(i), param, param) for i, param in enumerate(params)]
    ranks = tuple(range(4))
    domain = ReplicaDomain(Mock(), ranks, rank, ranks)
    planner = ReplicaPlanner(ReplicaDedupConfig(), True, {})
    windows = planner._flat(entries, domain, budget) if mode == "flat" else planner._whole(entries, domain, budget)
    return entries, windows


class TestReplicaDedupPlanner(unittest.TestCase):
    """Every rank must agree on collective order even when some own no parameters."""

    def test_flat_balance_and_empty_owners(self) -> None:
        """Flat FP32 masters hold exactly the assigned interval, even across several buckets."""
        for length in (0, 2, 13, 33):
            sizes = []
            for rank in range(4):
                entries, windows = _plan([length], rank, "flat", 8)
                shard = entries[0]
                start, end = rank * length // 4, (rank + 1) * length // 4
                parts = [part for w in windows for part in w.segments[rank]]
                self.assertEqual([i for part in parts for i in range(part.start, part.start + part.length)],
                                 list(range(start, end)))
                self.assertIs(shard.param is None, start == end)
                size = 0 if shard.param is None else shard.param.numel()
                sizes.append(size)
                if size:
                    self.assertEqual(shard.start, start)
                    self.assertEqual(shard.param.untyped_storage().nbytes(), size * 4)
            self.assertEqual(sum(sizes), length)
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_whole_balances_complete_matrices(self) -> None:
        """Ties are resolved identically across replicas, independent of local ownership."""
        for rank in range(4):
            entries, windows = _plan([1, 5, 6, 8, 7, 1], rank, "whole", 6)
            owners = {part.shard.name: owner for w in windows for owner, parts in enumerate(w.segments)
                      for part in parts}
            self.assertEqual(owners, {"3": 0, "4": 1, "2": 2, "1": 3, "0": 3, "5": 2})
            for shard in entries:
                self.assertIs(shard.param is not None, owners[shard.name] == rank)
                if shard.param is not None:
                    self.assertEqual(shard.param.shape, shard.model.shape)

    def test_stages_cover_each_owned_parameter_once(self) -> None:
        """Oversized Flat intervals use their first stage and Whole windows stay intact."""
        for mode in ("whole", "flat"):
            reference = None
            for rank in range(4):
                entries, windows = _plan([33, 2, 7, 1, 12, 5, 2, 19, 6, 3], rank, mode, 8)
                stages = ReplicaPlanner.plan_stages(windows, [entries], mode, enabled=True)
                self.assertGreater(len(stages), 1)
                self.assertLessEqual(len(stages), 4)
                order = [[windows.index(w) for w in stage] for stage in stages]
                self.assertEqual(sorted(i for ids in order for i in ids), list(range(len(windows))))
                if reference is None:
                    reference = order
                self.assertEqual(order, reference)
                seen = set()
                for stage, owned in zip(stages, ReplicaPlanner.stage_parameters(stages)):
                    params = {p.shard.param for w in stage for p in w.segments[rank]}
                    self.assertEqual(owned, params - seen)
                    seen.update(owned)
                self.assertEqual(seen, {s.param for s in entries if s.param is not None})
                self.assertEqual(ReplicaPlanner.plan_stages(windows, [entries], mode, enabled=False), [windows])
