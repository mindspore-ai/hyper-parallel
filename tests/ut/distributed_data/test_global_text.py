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
"""Global text placement, replay and materialization."""

import random
import unittest

from hyper_parallel.data.distributed import GlobalTextBatchPlanner, TransformerTextCostModel, WorkloadCost


class TestGlobalTextBatchPlanner(unittest.TestCase):
    """Exercise the public planner and its local row iterator."""

    def test_balance_and_padding(self):
        """Feature: Joint allocation.
        Description: Place two expensive documents and four short ones.
        Expectation: Both ranks receive the same work and only fixed rows charge padding.
        """
        lengths = [6, 6, 2, 2, 2, 2]
        for fixed in (True, False):
            planner = GlobalTextBatchPlanner(data_parallel_size=2, seq_len=12, pad_to_length=fixed)
            plan, = planner.plan(range(6), lengths, step=0)
            self.assertEqual([cost.llm for cost in plan.rank_costs], [48, 48] if fixed else [44, 44])
            self.assertEqual([bins[0].pack_tokens for bins in plan.local_batches], [10, 10])

    def test_transformer_cost_tracks_materialized_width(self):
        """Feature: Token and attention cost integration.
        Description: Score variable and fixed rows with a width-only model.
        Expectation: Each document and any appended padding are charged exactly once.
        """
        lengths = [8, 5, 2, 2, 1, 1]
        docs = [{"input_ids": [1] * n, "labels": [2] * n} for n in lengths]
        indices = range(len(docs))
        for fixed in (True, False):
            planner = GlobalTextBatchPlanner(data_parallel_size=2, seq_len=12, pad_to_length=fixed,
                                             cost_model=TransformerTextCostModel(hidden_size=8))
            plan, = planner.plan(indices, lengths, step=0)
            for rank, cost in enumerate(plan.rank_costs):
                batch, = planner.iter_rank_batches(docs, indices, lengths, rank=rank)
                segments = batch["cu_seq_lens"].diff().tolist()
                self.assertEqual(cost.llm, 48 * batch["input_ids"].numel() + sum(n ** 2 for n in segments))

    def test_rank_local_replay(self):
        """Feature: Shared indexed access.
        Description: Repeat an index across a three-row layout expanded to four rows.
        Expectation: Each rank reads only its assigned occurrences with matching labels and boundaries.
        """
        indices = [0, 1, 2, 0]
        lengths = [3, 6, 6, 3]
        reads = []

        class Documents:
            def __getitem__(self, index):
                reads.append(index)
                size = [3, 6, 6][index]
                return {"input_ids": [index + 1] * size, "labels": [-100] + [index + 2] * (size - 1)}

        planner = GlobalTextBatchPlanner(data_parallel_size=2, seq_len=8)
        plans = planner.plan(indices, lengths, step=7)
        self.assertEqual([p.step for p in plans], [7, 8])
        for rank in range(2):
            batches = list(planner.iter_rank_batches(Documents(), indices, lengths, rank=rank, step=7))
            self.assertEqual(len(batches), 2)
            for plan, batch in zip(plans, batches):
                row = plan.local_batches[rank][0]
                index = row.sample_keys[0].dataset_index
                n = row.pack_tokens
                self.assertEqual(batch["input_ids"].tolist(), [[index + 1] * n + [0] * (8 - n)])
                self.assertEqual(batch["labels"].tolist(), [[-100] + [index + 2] * (n - 1) + [-100] * (8 - n)])
                self.assertEqual(batch["cu_seq_lens"].tolist(), [0, n, 8])
        self.assertCountEqual(reads, indices)

    def test_variable_rows(self):
        """Feature: Variable row widths.
        Description: Supply a token-linear cost and two independent documents.
        Expectation: No padding is materialized and both document boundaries survive.
        """
        planner = GlobalTextBatchPlanner(data_parallel_size=1, seq_len=8, pad_to_length=False,
                                         cost_model=lambda item: WorkloadCost(llm=item.pack_tokens))
        sample = {"input_ids": [1, 2], "labels": [2, 3]}
        batch, = planner.iter_rank_batches([sample], [0, 0], [2, 2], rank=0)
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 1, 2]])
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 2, 4])
        self.assertEqual(planner.plan([0, 0], [2, 2], step=0)[0].rank_costs[0].llm, 4)

    def test_random_windows(self):
        """Feature: Deterministic scheduling.
        Description: Replay windows containing duplicate dataset indices and uneven lengths.
        Expectation: Each occurrence appears once, with no empty rank or overflow.
        """
        rng = random.Random(17)
        for dp in (1, 2, 4):
            planner = GlobalTextBatchPlanner(data_parallel_size=dp, seq_len=32)
            for _ in range(20):
                sizes = [rng.randint(1, 32) for _ in range(12)]
                ids = [rng.randrange(len(sizes)) for _ in range(24)]
                lengths = [sizes[i] for i in ids]
                plans = planner.plan(ids, lengths, step=0)
                self.assertEqual(plans, planner.plan(ids, lengths, step=0))
                seen = []
                for plan in plans:
                    self.assertEqual(plan.data_parallel_size, dp)
                    for row, in plan.local_batches:
                        positions = [key.global_sample_position for key in row.sample_keys]
                        self.assertTrue(positions)
                        self.assertEqual(row.pack_tokens, sum(lengths[i] for i in positions))
                        self.assertLessEqual(row.pack_tokens, 32)
                        seen.extend(positions)
                self.assertCountEqual(seen, range(24))

    def test_invalid_batch(self):
        """Feature: Invalid input rejection.
        Description: Try insufficient rows, oversized input, stale metadata and malformed labels.
        Expectation: Reject invalid data without silent truncation or duplication.
        """
        planner = GlobalTextBatchPlanner(data_parallel_size=2, seq_len=8)
        for lengths in ([], [1], [8, 8, 8], [9, 1], [1, 0]):
            with self.assertRaises(ValueError):
                planner.plan(range(len(lengths)), lengths, step=0)
        for sample in ({"input_ids": [1], "labels": [1]}, {"input_ids": [1, 2], "labels": [1]},
                       {"input_ids": [1, 2], "labels": [1, 2], "cu_seq_lens": [0, 1, 2]}):
            with self.assertRaises(ValueError):
                next(planner.iter_rank_batches([sample], [0, 0], [2, 2], rank=0))
