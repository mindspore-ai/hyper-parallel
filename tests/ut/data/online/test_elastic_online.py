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
"""Verify elastic Online batching against the original uninterrupted packed rows."""

from __future__ import annotations

import unittest
from collections.abc import Iterator
from itertools import islice
from multiprocessing import active_children

import torch

from hyper_parallel.data.batching.build_dataloader import FixedBatchDataLoader, TokenBatchLoader
from hyper_parallel.data.batching.elastic_online import online_state, reshard_online_state
from hyper_parallel.data.parallel import build_dataset_batch_sampler


def _readers(dp: int, mbs: int, gbs: int, *, repeat: bool = True,
             source_mbs: int | None = None, **options: object) -> list[TokenBatchLoader]:
    samples = [{"input_ids": torch.full((1 + index % 5,), index)} for index in range(71)]
    return [
        TokenBatchLoader(
            samples, build_dataset_batch_sampler(
                total_samples=len(samples), micro_batch_size=mbs if source_mbs is None else source_mbs,
                global_batch_size=gbs,
                dp_world_size=dp, dp_rank=rank, sampler_type="cyclic", seed=13,
            ),
            collate_fn=list, batch_size=mbs, dp_world_size=dp, max_seq_len=9,
            min_buffered_samples=3, sampler_type="cyclic", repeat=repeat, **options,
        )
        for rank in range(dp)
    ]


def _rows(readers: list[TokenBatchLoader]) -> Iterator[tuple[list[int], list[int]]]:
    """Flatten actual deliveries in micro-step, DP rank and packed-row order."""
    for round_batches in zip(*map(iter, readers)):
        for batch in round_batches:
            for row in batch:
                yield row["input_ids"].tolist(), row["cu_seq_lens"].tolist()


def _restore(readers: list[TokenBatchLoader], states: list[dict]) -> None:
    for rank, reader in enumerate(readers):
        local = states[rank] if rank < len(states) else states[0]
        reader.load_state_dict({"rank_states": states} if reader.needs_rank_states(local) else local)


class TestElasticOnline(unittest.TestCase):
    """Cover both batch-size directions, saved layouts and partial original packing groups."""

    def test_batch_resize_matches_uninterrupted_packing(self) -> None:
        """Keep row contents and document boundaries through source restarts and remapping."""
        for before, after in (
                ((2, 2, 8), (2, 1, 8)), ((2, 1, 8), (2, 2, 8)),
                ((2, 2, 8), (2, 2, 12)), ((2, 2, 8), (3, 1, 6)),
                ((3, 1, 6), (2, 3, 12)), ((2, 3, 12), (3, 2, 18)),
        ):
            with self.subTest(before=before, after=after):
                original = _readers(*before)
                expected = _rows(original)
                list(islice(expected, before[-1]))
                saved = [reader.state_dict() for reader in original]
                resumed = _readers(*after)
                _restore(resumed, saved)
                count = after[-1] * 11
                self.assertEqual(list(islice(_rows(resumed), count)), list(islice(expected, count)))

    def test_source_batch_size_independent_of_packing_width(self) -> None:
        """Keep the source sampler's grouping when a standalone loader packs wider batches."""
        parents = _readers(2, 3, 12, source_mbs=1, save_by_idx=False)
        expected = _rows(parents)
        list(islice(expected, 12))
        restored = _readers(1, 2, 8, save_by_idx=False)
        _restore(restored, [reader.state_dict() for reader in parents])
        self.assertEqual(list(islice(_rows(restored), 64)), list(islice(expected, 64)))

    def test_resume_again_across_partial_logical_group(self) -> None:
        """A new optimizer boundary can fall inside an original packing group."""
        initial = _readers(2, 3, 12)
        expected = _rows(initial)
        list(islice(expected, 12))
        split = _readers(2, 1, 4)
        _restore(split, [reader.state_dict() for reader in initial])
        actual = _rows(split)
        self.assertEqual(list(islice(actual, 4)), list(islice(expected, 4)))
        saved = [reader.state_dict() for reader in split]

        again = _readers(1, 3, 9)
        _restore(again, saved)
        self.assertEqual(list(islice(_rows(again), 90)), list(islice(expected, 90)))

        # HA may snapshot a rank independently between two optimizer steps.
        lane = split[0]
        next(iter(lane))
        local_state = lane.state_dict()
        reference = list(islice(_rows([lane]), 18))
        lane.load_state_dict(local_state)
        self.assertEqual(list(islice(_rows([lane]), 18)), reference)

    def test_reject_incomplete_optimizer_step(self) -> None:
        """Equal positions across lanes alone do not prove a complete optimizer step."""
        parents = _readers(2, 1, 8)
        list(islice(_rows(parents), 2))
        with self.assertRaisesRegex(ValueError, "optimizer-step boundary"):
            _restore(_readers(2, 2, 8), [reader.state_dict() for reader in parents])

    def test_changed_step_origin_with_workers(self) -> None:
        """Repartition twice when cumulative progress is not divisible by the saved GBS."""
        parents = _readers(1, 2, 4, num_workers=1)
        expected = _rows(parents)
        list(islice(expected, 4))
        middle = _readers(2, 1, 6, num_workers=1)
        _restore(middle, [parents[0].state_dict()])
        self.assertEqual(list(islice(_rows(middle), 6)), list(islice(expected, 6)))
        final = _readers(1, 2, 4, num_workers=1)
        _restore(final, [reader.state_dict() for reader in middle])
        self.assertEqual(list(islice(_rows(final), 16)), list(islice(expected, 16)))

    def test_worker_budget_across_logical_readers(self) -> None:
        """Scale down three producer streams, including when the worker budget is below three."""
        for workers in (2, 4):
            with self.subTest(workers=workers):
                parents = _readers(3, 1, 6, num_workers=1)
                expected = _rows(parents)
                list(islice(expected, 6))
                saved = [reader.state_dict() for reader in parents]
                next_rows = list(islice(expected, 40))
                for reader in parents:
                    reader.close()
                target = _readers(1, 2, 4, num_workers=workers)
                self.addCleanup(target[0].close)
                existing = {p.pid for p in active_children()}
                target[0].state_dict()  # Trainer builds a load template before it restores.
                _restore(target, saved)
                running = _rows(target)
                self.assertEqual(list(islice(running, 32)), next_rows[:32])
                rollback = target[0].state_dict()
                self.assertEqual(list(islice(running, 8)), next_rows[32:])
                target[0].load_state_dict(rollback)  # The old training frame still holds running.
                self.assertEqual(list(islice(_rows(target), 8)), next_rows[32:])
                active = {p.pid for p in active_children()} - existing
                self.assertLessEqual(len(active), workers, f"active worker PIDs={active}, configured={workers}")
                target[0].close()
                self.assertFalse({p.pid for p in active_children()} - existing)

    def test_fixed_loader_rebatch_with_prefetched_workers(self) -> None:
        """Replay the delivered cursor when the worker snapshot trails it by old-size batches."""
        dataset = list(range(80))

        def loader(width: int) -> FixedBatchDataLoader:
            sampler = build_dataset_batch_sampler(total_samples=len(dataset), micro_batch_size=width,
                                                  global_batch_size=8, dp_world_size=1, dp_rank=0)
            result = FixedBatchDataLoader(dataset, sampler, collate_fn=list, num_workers=1)
            result.snapshot_every_n_steps = 3
            return result

        for before, after in ((1, 2), (2, 1)):
            initial = loader(before)
            list(islice(iter(initial), 8 // before))
            saved = initial.state_dict()
            for legacy in (False, True):
                with self.subTest(before=before, after=after, legacy=legacy):
                    checkpoint = dict(saved)
                    if legacy:
                        checkpoint.pop("_micro_batch_size", None)
                    resumed = loader(after)
                    resumed.load_state_dict(checkpoint)
                    actual = [row for batch in islice(iter(resumed), 8 // after) for row in batch]
                    self.assertEqual(actual, dataset[8:16])

    def test_prefetched_partial_source_tail(self) -> None:
        """A delivered short final batch counts only the raw samples that exist."""
        dataset = list(range(11))
        sampler = build_dataset_batch_sampler(total_samples=len(dataset), micro_batch_size=2, global_batch_size=4,
                                              dp_rank=0, dp_world_size=1, drop_last=False)
        source = FixedBatchDataLoader(dataset, sampler, collate_fn=list, num_workers=1)
        self.addCleanup(source.close)
        source.snapshot_every_n_steps = 5
        delivered = list(islice(iter(source), 6))
        self.assertEqual(delivered[-1], dataset[-1:])
        state = source.state_dict()
        self.assertEqual(state["_index_sampler_state"]["consumed_samples"], len(dataset))

    def test_invalid_target_layout(self) -> None:
        """Reject invalid target dimensions before reading any checkpoint streams."""
        for rank, dp, mbs, gbs in ((0, 0, 1, 4), (2, 2, 1, 4), (0, 1, 0, 4),
                                   (0, 1, 1, 0), (0, 2, 2, 6), (0, 1, 1.5, 3)):
            with self.subTest(rank=rank, dp=dp, mbs=mbs, gbs=gbs), self.assertRaisesRegex(ValueError, "Online"):
                reshard_online_state([], dp_rank=rank, dp_size=dp, batch_size=mbs, global_batch_size=gbs)

    def test_finite_tail_and_rank_local_rollback(self) -> None:
        """Split the last packing groups and restore at every delivered row through EOF."""
        for drop_last in (True, False):
            with self.subTest(drop_last=drop_last):
                original = _readers(1, 3, 6, repeat=False, drop_last=drop_last)[0]
                iterator = iter(original)
                next(iterator)
                next(iterator)
                resumed = _readers(1, 1, 4, repeat=False, drop_last=drop_last)[0]
                _restore([resumed], [original.state_dict()])
                expected = [row["input_ids"].tolist() for batch in iterator for row in batch]
                for row in expected:
                    saved = resumed.state_dict()
                    self.assertEqual(next(iter(resumed))[0]["input_ids"].tolist(), row)
                    resumed.load_state_dict(saved)
                    self.assertEqual(next(iter(resumed))[0]["input_ids"].tolist(), row)
                with self.assertRaises(StopIteration):
                    next(iter(resumed))

    def test_legacy_elastic_micro_batch_cursors(self) -> None:
        """Read both legacy elastic formats whose stream positions counted micro-batches."""
        parents = _readers(2, 2, 8)
        expected = _rows(parents)
        list(islice(expected, 8))
        saved = [reader.state_dict() for reader in parents]
        reference = list(islice(expected, 36))
        for tagged_slot in (True, False):
            with self.subTest(tagged_slot=tagged_slot):
                entries = [{"rank": rank, "state": state, "position": online_state(state)["batches_yielded"]}
                           for rank, state in enumerate(saved)]
                elastic = {"size": len(parents), "streams": entries}
                if tagged_slot:
                    elastic["next_slot"] = sum(entry["position"] for entry in entries)
                legacy = {"dp_rank": 0, "dp_world_size": 1, "batch_size": 2,
                          "global_batch_size": 8, "elastic_online": elastic}
                if tagged_slot:
                    same = _readers(1, 2, 8)
                    same[0].load_state_dict(legacy)
                    self.assertEqual(list(islice(_rows(same), len(reference))), reference)
                restored = _readers(3, 1, 6)
                _restore(restored, [legacy])
                self.assertEqual(list(islice(_rows(restored), len(reference))), reference)
