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
"""Cross-DP Online restoration retains packed samples and optimizer updates."""

import copy
import unittest

import torch

from hyper_parallel.data.batching.build_dataloader import TokenBatchLoader
from hyper_parallel.data.parallel.batch_sampler import build_dataset_batch_sampler


def _collate(samples):
    return {"input_ids": torch.nn.utils.rnn.pad_sequence(
        [sample["input_ids"] for sample in samples], batch_first=True)}


def _loaders(size, *, total=193, repeat=True, workers=0):
    dataset = [{"input_ids": torch.full((1 + index % 5,), index + 1, dtype=torch.long)}
               for index in range(total)]
    return [TokenBatchLoader(
        dataset, build_dataset_batch_sampler(total_samples=total, micro_batch_size=1,
                                            global_batch_size=24, dp_rank=rank, dp_world_size=size),
        collate_fn=_collate, batch_size=1, dp_world_size=size, max_seq_len=13,
        min_buffered_samples=7, repeat=repeat, num_workers=workers,
    ) for rank in range(size)]


def _step(iterators):
    return [next(iterators[slot % len(iterators)])["input_ids"].clone() for slot in range(24)]


class TestElasticOnline(unittest.TestCase):
    """Use actual loaders with unequal lengths, pending buffers and repeated epochs."""

    def test_new_loader_owner_reads_all_rank_states(self):
        """Feature: Data ownership after changing model parallelism.
        Description: A previous TP-only rank has no saved dataloader state.
        Expectation: Restore the logical streams from checkpoint reader ranks.
        """
        loader = _loaders(2)[1]
        self.assertTrue(loader.needs_rank_states(None))
        self.assertTrue(loader.needs_rank_states({}))
        self.assertFalse(loader.needs_rank_states(loader.state_dict()))

    def test_resume_preserves_global_batches_across_arbitrary_dp_changes(self):
        """Feature: Full-state training continuation.
        Description: Expansion, contraction and non-divisor transitions preserve exact packed input.
        Expectation: Preserve state and inputs, or reject an incomplete checkpoint explicitly.
        """
        for before, after in ((4, 2), (2, 4), (3, 8), (8, 3), (1, 6), (6, 1)):
            with self.subTest(before=before, after=after):
                original = _loaders(before)
                original_iters = list(map(iter, original))
                _step(original_iters)
                saved = [loader.state_dict() for loader in original]
                restored = _loaders(after)
                for loader in restored:
                    loader.load_state_dict({"rank_states": saved})
                restored_iters = list(map(iter, restored))
                for _ in range(3):
                    expected, actual = _step(original_iters), _step(restored_iters)
                    for left, right in zip(expected, actual):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                # A second checkpoint must consolidate duplicate logical readers.
                second = [loader.state_dict() for loader in restored]
                again = _loaders(6)
                for loader in again:
                    loader.load_state_dict({"rank_states": second})
                for left, right in zip(_step(original_iters), _step(list(map(iter, again)))):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_worker_prefetch_restores_only_delivered_batches(self):
        """Feature: Full-state training continuation.
        Description: Worker prefetch may run ahead; elastic readers retain the delivered boundary.
        Expectation: Preserve state and inputs, or reject an incomplete checkpoint explicitly.
        """
        original = _loaders(2, workers=1)
        original_iters = list(map(iter, original))
        _step(original_iters)
        saved = [loader.state_dict() for loader in original]
        restored = _loaders(3, workers=1)
        for loader in restored:
            loader.load_state_dict({"rank_states": saved})
        for left, right in zip(_step(original_iters), _step(list(map(iter, restored)))):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_missing_stream_and_changed_batch_are_rejected(self):
        """Feature: Full-state training continuation.
        Description: Incomplete data state must never silently restart or drop a logical shard.
        Expectation: Preserve state and inputs, or reject an incomplete checkpoint explicitly.
        """
        original = _loaders(4)
        _step(list(map(iter, original)))
        saved = [loader.state_dict() for loader in original]
        target = _loaders(2)[0]
        with self.assertRaisesRegex(ValueError, "missing logical"):
            target.load_state_dict({"rank_states": saved[:-1]})
        changed = copy.deepcopy(saved)
        changed[0]["dataloader"]["batch_size"] = 2
        with self.assertRaisesRegex(ValueError, "unchanged micro and global"):
            target.load_state_dict({"rank_states": changed})
        changed = copy.deepcopy(saved)
        changed[0]["dataloader"]["dp_world_size"] = 8
        with self.assertRaisesRegex(ValueError, "inconsistent logical"):
            target.load_state_dict({"rank_states": changed})
        changed = copy.deepcopy(saved)
        changed[0]["dataloader"]["batches_yielded"] += 1
        with self.assertRaisesRegex(ValueError, "optimizer-step boundary"):
            target.load_state_dict({"rank_states": changed})

    def test_restored_optimizer_updates_match_same_dp_continuation(self):
        """Feature: Full-state training continuation.
        Description: Saved model, Adam moments and identical packed inputs produce identical updates.
        Expectation: Preserve state and inputs, or reject an incomplete checkpoint explicitly.
        """
        original = _loaders(4)
        iterators = list(map(iter, original))
        model = torch.nn.Linear(1, 1, dtype=torch.float64)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False)

        def _update(module, optim, batches):
            """Run the same global token objective through the saved AdamW state."""
            optim.zero_grad()
            inputs = torch.cat([batch.flatten() for batch in batches]).double().reshape(-1, 1) / 193
            loss = (module(inputs) - inputs.square()).square().mean()
            loss.backward()
            optim.step()
            return loss.detach()

        _update(model, optimizer, _step(iterators))
        saved = [loader.state_dict() for loader in original]
        target = _loaders(3)
        for loader in target:
            loader.load_state_dict({"rank_states": saved})
        other = copy.deepcopy(model)
        other_optimizer = torch.optim.AdamW(other.parameters(), lr=0.001, foreach=False)
        other_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        target_iters = list(map(iter, target))
        for _ in range(3):
            expected = _update(model, optimizer, _step(iterators))
            actual = _update(other, other_optimizer, _step(target_iters))
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            for left, right in zip(model.parameters(), other.parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
