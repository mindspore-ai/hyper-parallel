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
"""Global sample order and resume for repeating fixed batches."""

import random
import unittest
from itertools import product
from unittest.mock import Mock, patch

from hyper_parallel.data.batching import FixedBatchDataLoader, OmniPackingLoader, RepeatingDataLoader, TokenBatchLoader
from hyper_parallel.data.parallel import build_dataset_batch_sampler


def _sampler(size=1400, dp=1, rank=0, mbs=1, gbs=64, **options):
    """Build a logical rank without initializing a process group."""
    return build_dataset_batch_sampler(
        total_samples=size, global_batch_size=gbs, micro_batch_size=mbs, dp_world_size=dp, dp_rank=rank,
        drop_last_unit="global_batch", **options,
    )


def _step(streams, mbs=1):
    """Reassemble one optimizer step in micro-step, rank, local index order."""
    return [index for _ in range(64 // (len(streams) * mbs)) for stream in streams for index in next(stream)]


class TestFixedBatchSampler(unittest.TestCase):
    """Check whole-step tail dropping before rank slicing."""

    @patch("hyper_parallel.data.batching.build_dataloader.logger.warning")
    def test_global_sample_order(self, _warning) -> None:
        """Feature: Deterministic sample order across parallel layouts.
        Description: Compare consecutive passes with an independent logical index reference.
        Expectation: Every step matches for all valid DP and micro-batch sizes.
        """
        for size, dp, mbs in product((1344, 1400, 1401, 64, 65), (1, 2, 4, 8, 16, 32, 64), (1, 2, 4)):
            if 64 % (dp * mbs):
                continue
            with self.subTest(size=size, dp=dp, mbs=mbs):
                samplers = [_sampler(size, dp, rank, mbs) for rank in range(dp)]
                active = size // 64 * 64
                self.assertEqual(len(samplers[0]), active // (dp * mbs))
                streams = [iter(RepeatingDataLoader(sampler)) for sampler in samplers]
                steps = 500 if size == 1400 and dp in (4, 64) and mbs == 1 else 2 * (active // 64) + 1
                for step in range(steps):
                    start = step * 64 % active
                    self.assertEqual(_step(streams, mbs), list(range(start, start + 64)))

    def test_logical_tail_and_length(self) -> None:
        """Drop the logical suffix after mapping order is defined, keeping the physical tail eligible."""
        sampler = _sampler(11, mbs=2, gbs=8, index_mapping=range(10, -1, -1))
        iterator = iter(sampler)
        self.assertEqual(next(iterator), [10, 9])
        self.assertEqual(len(sampler), 3)
        self.assertEqual(list(iterator), [[8, 7], [6, 5], [4, 3]])
        self.assertEqual(len(sampler), 0)
        self.assertEqual(sampler.state_dict()["consumed_samples"], 8)

    def test_boundary_validation(self) -> None:
        """Reject a short source or impossible cursor while preserving non-dropping and legacy tails."""
        with self.assertRaisesRegex(ValueError, "total_samples=63, global_batch_size=64"):
            _sampler(63)
        with self.assertRaisesRegex(ValueError, "complete global batch"):
            _sampler(consumed_samples=4)
        with self.assertRaisesRegex(ValueError, "drop_last_unit"):
            build_dataset_batch_sampler(
                total_samples=8, global_batch_size=8, micro_batch_size=2, dp_world_size=1, dp_rank=0,
                drop_last_unit="auto",
            )
        sampler = _sampler()
        sampler.enable_source_batch_resume()
        with self.assertRaisesRegex(ValueError, "last complete global batch"):
            sampler.load_state_dict(dict(sampler.state_dict(), consumed_samples=1345))
        self.assertEqual(list(_sampler(3, mbs=2, drop_last=False)), [[0, 1], [2]])
        legacy = build_dataset_batch_sampler(
            total_samples=11, global_batch_size=8, micro_batch_size=2, dp_world_size=1, dp_rank=0,
        )
        self.assertEqual(list(legacy)[-1], [8, 9])

    def test_dynamic_loader_rejects_global_source(self) -> None:
        """A direct Python call cannot silently change the sampler's tail policy."""
        for loader in (TokenBatchLoader, OmniPackingLoader):
            sampler = _sampler()
            with self.subTest(loader=loader), self.assertRaisesRegex(ValueError, "drop_last_unit"):
                loader(range(1400), sampler, list, batch_size=1, dp_world_size=1, max_seq_len=8)
            self.assertTrue(sampler.drop_last)

    def test_cyclic_global_shuffle(self) -> None:
        """Feature: Shuffle before dropping the logical tail.
        Description: Check two epochs and a mid-pass DP change against independent permutations.
        Expectation: Every optimizer step retains the same occurrences across strided DP layouts.
        """
        for epoch in (0, 1):
            order = list(range(1400))
            random.Random(42 + epoch).shuffle(order)
            source = _sampler(dp=4, sampler_type="cyclic", seed=42)
            source.set_epoch(epoch)
            iterator = iter(source)
            for _ in range(16):
                next(iterator)
            for dp, mbs in ((1, 2), (4, 1), (16, 2), (64, 1)):
                with self.subTest(epoch=epoch, dp=dp, mbs=mbs):
                    samplers = [_sampler(dp=dp, rank=r, mbs=mbs, sampler_type="cyclic", seed=42) for r in range(dp)]
                    for sampler in samplers:
                        sampler.load_state_dict(source.state_dict())
                        self.assertEqual(len(sampler), 20 * 64 // (dp * mbs))
                    streams = [iter(sampler) for sampler in samplers]
                    for start in range(64, 1344, 64):
                        self.assertCountEqual(_step(streams, mbs), order[start:start + 64])
                    self.assertTrue(all(next(stream, None) is None for stream in streams))

    def test_cyclic_sharded_buckets(self) -> None:
        """Truncate before bucket assignment and reject repartitioning that would move consumed indices."""
        options = {"sampler_type": "cyclic", "data_sharding": True}
        for rank in range(4):
            sampler = _sampler(71, dp=4, rank=rank, gbs=16, **options)
            iterator = iter(sampler)
            first = [next(iterator)[0] for _ in range(4)]
            state = sampler.state_dict()
            resumed = _sampler(71, dp=4, rank=rank, gbs=16, **options)
            resumed.load_state_dict(state)
            suffix = list(resumed)
            self.assertEqual(suffix, list(iterator))
            self.assertCountEqual(first + [batch[0] for batch in suffix], range(rank * 16, (rank + 1) * 16))
            with self.assertRaisesRegex(ValueError, "saved DP size"):
                _sampler(71, dp=2, gbs=16, **options).load_state_dict(state)
            with self.assertRaisesRegex(ValueError, "keep data_sharding=True.*global_batch_size") as error:
                _sampler(71, dp=4, gbs=20, **options).load_state_dict(state)
            self.assertNotIn("data_sharding=False", str(error.exception))

    def test_changed_global_batch_size(self) -> None:
        """Preserve a shifted optimizer boundary until the next source pass, including a second resume."""
        original = _sampler(70, gbs=10, consumed_samples=30)
        target = _sampler(70, gbs=12, mbs=4)
        target.load_state_dict(original.state_dict())
        self.assertEqual(len(target), 9)
        iterator = iter(target)
        self.assertEqual([i for _ in range(3) for i in next(iterator)], list(range(30, 42)))
        resumed = _sampler(70, gbs=12, mbs=4)
        resumed.load_state_dict(target.state_dict())
        self.assertEqual([i for batch in resumed for i in batch], list(range(42, 66)))
        resumed.set_epoch(1)
        self.assertEqual([i for batch in resumed for i in batch], list(range(60)))

    def test_legacy_cursor_after_crossing_eof(self) -> None:
        """Keep the legacy suffix on the original layout and reject unsafe repartitioning."""
        legacy = {"epoch": 1, "consumed_samples": 8, "global_batch_size": 64, "dp_world_size": 4}
        sampler = build_dataset_batch_sampler(
            total_samples=1400, global_batch_size=64, micro_batch_size=1, dp_world_size=4, dp_rank=0,
        )
        sampler.enable_source_batch_resume()
        sampler.load_state_dict(legacy)
        self.assertEqual(next(iter(sampler)), [8])
        self.assertNotIn("drop_last_unit", sampler.state_dict())
        with self.assertRaisesRegex(ValueError, "complete global optimizer batch"):
            _sampler(dp=64).load_state_dict(legacy)

    def test_custom_repeat_checkpoint_is_opaque(self) -> None:
        """Pass custom checkpoint payloads through without interpreting them as native cursors."""
        for payload in ((3, 7), {"_index_sampler_state": {"consumed_samples": 8, "drop_last_unit": "global_batch"}}):
            with self.subTest(payload=payload):
                source = Mock(spec=["state_dict", "load_state_dict"])
                source.state_dict.return_value = payload
                saved = RepeatingDataLoader(source).state_dict()
                saved["batches_in_pass"] = 3
                target = RepeatingDataLoader(source)
                target.load_state_dict(saved)
                source.load_state_dict.assert_called_once_with(payload)
                self.assertEqual(target.state_dict(), saved)

    def test_global_checkpoint_requires_drop_last(self) -> None:
        """Disabling tail dropping must not reintroduce a discarded suffix after resume."""
        for kind in ("single", "cyclic"):
            source = _sampler(10, mbs=2, gbs=8, sampler_type=kind)
            loader = FixedBatchDataLoader(range(10), source, list)
            iterator = iter(loader)
            for _ in range(4):
                next(iterator)
            saved = loader.state_dict()
            for unit in ("micro_batch", "global_batch"):
                with self.subTest(kind=kind, unit=unit):
                    target = build_dataset_batch_sampler(
                        total_samples=10, micro_batch_size=2, global_batch_size=8, dp_rank=0, dp_world_size=1,
                        drop_last=False, drop_last_unit=unit, sampler_type=kind,
                    )
                    before = target.state_dict()
                    with self.assertRaisesRegex(ValueError, "drop_last=True"):
                        target.load_state_dict(source.state_dict())
                    with self.assertRaisesRegex(ValueError, "drop_last=True"):
                        FixedBatchDataLoader(range(10), target, list).load_state_dict(saved)
                    self.assertEqual(target.state_dict(), before)
                    target.load_state_dict(dict(before, consumed_samples=8))
                    self.assertEqual(len(list(target)), 1)

    def test_restore_rejects_policy_change(self) -> None:
        """An aligned cursor cannot make two different future sample streams equivalent."""
        micro = build_dataset_batch_sampler(
            total_samples=1400, global_batch_size=64, micro_batch_size=1, dp_world_size=4, dp_rank=0,
        )
        whole = _sampler(dp=4)
        for source, target in ((micro, whole), (whole, micro)):
            before = target.state_dict()
            with self.assertRaisesRegex(ValueError, f"requires drop_last_unit='{source.drop_last_unit}'"):
                target.load_state_dict(source.state_dict())
            self.assertEqual(target.state_dict(), before)
            loader = FixedBatchDataLoader(range(1400), target, list)
            with self.assertRaisesRegex(ValueError, "drop_last_unit"):
                loader.load_state_dict(FixedBatchDataLoader(range(1400), source, list).state_dict())

    @patch("hyper_parallel.data.batching.build_dataloader.logger.warning")
    def test_fixed_resume_across_passes(self, _warning) -> None:
        """Feature: Resume at a delivered global cursor.
        Description: Restore fixed loaders around EOF on the same or another DP layout.
        Expectation: The next 50 steps match uninterrupted logical samples, including later restarts.
        """
        for step, old_dp, new_dp in ((20, 4, 4), (21, 4, 64), (22, 4, 64), (21, 64, 4), (42, 16, 4), (43, 4, 16)):
            with self.subTest(step=step, old_dp=old_dp, new_dp=new_dp):
                source = RepeatingDataLoader(FixedBatchDataLoader(range(1400), _sampler(dp=old_dp), list))
                for _ in range(step * 64 // old_dp):
                    next(iter(source))
                state = source.state_dict()
                self.assertEqual(state["source_epoch"], (step - 1) // 21)
                streams = []
                for rank in range(new_dp):
                    sampler = _sampler(dp=new_dp, rank=rank)
                    loader = RepeatingDataLoader(FixedBatchDataLoader(range(1400), sampler, list))
                    loader.load_state_dict(state)
                    if rank == 0:
                        expected_batches = ((step - 1) % 21 + 1) * 64 // new_dp
                        self.assertEqual(loader.state_dict()["batches_in_pass"], expected_batches)
                    streams.append(iter(loader))
                for current in range(step, step + 50):
                    start = current % 21 * 64
                    self.assertEqual(_step(streams), list(range(start, start + 64)))
