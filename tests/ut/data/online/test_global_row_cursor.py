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
"""Check global Mapping row order across changes in physical reader layout."""

import unittest
from itertools import islice

import torch

from hyper_parallel.data.batching.build_dataloader import TokenBatchLoader
from hyper_parallel.data.batching.elastic_online import online_state
from hyper_parallel.data.parallel import build_dataset_batch_sampler


def _loader(dp: int, rank: int, mbs: int = 1, *, repeat: bool = True, **kwargs: object) -> TokenBatchLoader:
    samples = [{"input_ids": torch.full((1 + index % 5,), index)} for index in range(71)]
    sampler = build_dataset_batch_sampler(total_samples=len(samples), micro_batch_size=mbs,
                                          global_batch_size=8, dp_world_size=dp, dp_rank=rank,
                                          sampler_type="single")
    return TokenBatchLoader(samples, sampler, collate_fn=list, batch_size=mbs, dp_world_size=dp,
                            max_seq_len=9, min_buffered_samples=5, repeat=repeat, global_row_cursor=True, **kwargs)


def _read(loaders: list[TokenBatchLoader], count: int) -> list:
    rounds = zip(*map(iter, loaders))
    return [(row["input_ids"].tolist(), row["cu_seq_lens"].tolist())
            for batches in islice(rounds, count) for batch in batches for row in batch]


class TestGlobalRowCursor(unittest.TestCase):
    """Verify rank-independent progress and rejection of incompatible restores."""

    def test_one_snapshot_across_layouts(self) -> None:
        """Resume from one nonzero rank through expansion, contraction and source wraparound."""
        expected = _read([_loader(1, 0)], 80)
        start = 0
        saved = None
        for dp, mbs in ((2, 1), (4, 2), (1, 2), (8, 1), (2, 2)):
            loaders = [_loader(dp, rank, mbs) for rank in range(dp)]
            if saved:
                for reader in loaders:
                    self.assertFalse(reader.needs_rank_states(saved))
                    reader.load_state_dict({"rank_states": [saved]})
            self.assertEqual(_read(loaders, 16 // (dp * mbs)), expected[start:start + 16])
            start += 16
            saved = loaders[-1].state_dict()
            self.assertEqual(online_state(saved)["consumed_rows"], start)
            self.assertNotIn("elastic_online", online_state(saved))

    def test_step_boundary_and_local_rollback(self) -> None:
        """Changing DP requires a committed optimizer step even at constant stride."""
        reader = _loader(2, 1, 2)
        next(iter(reader))
        saved = reader.state_dict()
        expected = _read([reader], 2)
        reader.load_state_dict(saved)
        self.assertEqual(_read([reader], 2), expected)
        with self.assertRaisesRegex(ValueError, "complete optimizer step"):
            _loader(4, 0).load_state_dict(saved)

    def test_finite_tail(self) -> None:
        """Only complete rounds count toward the consumer cursor."""
        expected = _read([_loader(1, 0, repeat=False)], 100)
        readers = [_loader(4, rank, repeat=False) for rank in range(4)]
        actual = _read(readers, 100)
        self.assertEqual(actual, expected[:len(expected) // 4 * 4])
        self.assertEqual(online_state(readers[0].state_dict())["consumed_rows"], len(actual))

    def test_incompatible_options(self) -> None:
        """Reject partial rounds and mismatched source repetition."""
        with self.assertRaisesRegex(ValueError, "drop_last"):
            _loader(2, 0, drop_last=False)
        reader = _loader(2, 0)
        next(iter(reader))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            _loader(2, 0, repeat=False).load_state_dict(reader.state_dict())
