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
"""Check packed row boundaries, selection, runtime compatibility and resume."""

import unittest
from types import SimpleNamespace

import torch

from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.build_dataloader import OmniPackingLoader, TokenBatchLoader
from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.models.qwen3_5.adapter.data.runtime import Qwen35PackedRuntime
from hyper_parallel.trainer.text_trainer import TextTrainer


def _samples() -> list[dict]:
    """Leave a full row buffered after selecting [3+2, 8] from the first four items."""
    result = []
    for index, length in enumerate((3, 2, 8, 8, 4, 4, 8, 8)):
        tokens = torch.arange(length) + 10 * index
        result.append({"input_ids": tokens, "labels": tokens + 1})
    return result


def _loader(**options) -> TokenBatchLoader:
    """Construct a finite mapping reader with observable padding and a retained candidate."""
    return TokenBatchLoader(
        _samples(), batch_size=2, dp_world_size=1, max_seq_len=8, min_buffered_samples=1,
        collate_fn=TextPackingCollator(), **options,
    )


class _OmniSamples(list):
    """Keep the Omni encode hooks transparent for comparison with encoded text."""

    @staticmethod
    def encode_selected_sample(sample: dict) -> dict:
        """Return encoded fields in source order."""
        return sample

    @staticmethod
    def encode_batch(batch: dict) -> dict:
        """Retain row dimensions and boundaries."""
        return batch


class TestPackedRows(unittest.TestCase):
    """Exercise the common row contract with actual loader and collator implementations."""

    def test_local_offsets_and_nested_boundaries(self):
        """An internal document boundary must not move the next image offset."""
        samples = _samples()
        first, second = samples[0], samples[1]
        first["cu_seq_lens"] = [0, 1, 3]
        second["image_token_starts"] = [1]
        row = SamplePacker().pack_selected_samples([first, second])
        self.assertEqual(row["image_token_starts"].tolist(), [4])
        self.assertEqual(row["cu_seq_lens"].tolist(), [0, 1, 3, 5])
        self.assertEqual(row["cu_seq_lens"].dtype, torch.int32)

    def test_labels_checked_before_concatenation(self):
        """Opposite length errors cancel out in an aggregate shape check."""
        samples = _samples()
        first, second = samples[0], samples[1]
        first["labels"], second["labels"] = second["labels"], first["labels"]
        with self.assertRaisesRegex(ValueError, "labels"):
            SamplePacker().pack_selected_samples([first, second])
        del first["labels"]
        with self.assertRaisesRegex(ValueError, "labels"):
            SamplePacker().pack_selected_samples([first, second])
        del second["labels"]
        self.assertNotIn("labels", SamplePacker().pack_selected_samples([first, second]))

    def test_invalid_internal_boundaries(self):
        """Endpoints alone do not guarantee valid document offsets."""
        for offsets in ([0, 2, 1, 3], [0, 1, 1, 3], [0, 0.5, 3], [0, 4], [1, 3]):
            with self.subTest(offsets=offsets), self.assertRaisesRegex(ValueError, "cu_seq_lens"):
                SamplePacker().pack_selected_samples([dict(_samples()[0], cu_seq_lens=offsets)])

    def test_dynamic_loaders_preserve_rows(self):
        """Both dynamic pipelines should deliver two rows with identical token coordinates."""
        omni = OmniPackingLoader(
            _OmniSamples(_samples()), batch_size=2, dp_world_size=1, max_seq_len=8,
            min_buffered_samples=1, collate_fn=TextPackingCollator(),
        )
        for loader in (_loader(), omni):
            with self.subTest(loader=type(loader).__name__):
                batch = next(iter(loader))
                self.assertEqual(batch["input_ids"].shape, (2, 8))
                self.assertEqual(batch["input_ids"][0].tolist(), [0, 1, 2, 10, 11, 0, 0, 0])
                self.assertEqual(batch["labels"][0].tolist(), [1, 2, 3, 11, 12, -100, -100, -100])
                self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 3, 5, 8, 16])

    def test_resume_next_batch(self):
        """Full and index checkpoints must restore pending candidates before reading ahead."""
        for by_index in (True, False):
            with self.subTest(by_index=by_index):
                original = _loader(save_by_idx=by_index)
                stream = iter(original)
                next(stream)
                state = original.state_dict()
                self.assertTrue(state["buffer"])
                restored = _loader(save_by_idx=by_index)
                restored.load_state_dict(state)
                actual, expected = next(iter(restored)), next(stream)
                for field in ("input_ids", "labels", "cu_seq_lens"):
                    torch.testing.assert_close(actual[field], expected[field], rtol=0, atol=0)

    def test_rejected_resume_keeps_progress(self):
        """A bad buffer must not install any repeat or drain progress."""
        loader = _loader(repeat=True)
        stream = iter(loader)
        next(stream)
        bad = loader.state_dict()
        bad.update(source_epoch=42, batches_in_pass=22)
        bad["dataloader"].update(batches_yielded=77, draining=True, buffer_token_count=99)
        with self.assertRaisesRegex(ValueError, "buffer_token_count"):
            loader.load_state_dict(bad)
        live = loader.state_dict()
        self.assertEqual(live["source_epoch"], 0)
        self.assertEqual(live["dataloader"]["batches_yielded"], 1)
        self.assertNotIn("draining", live["dataloader"])
        self.assertEqual(next(stream)["input_ids"][0, 0].item(), 30)

    def test_reject_stale_full_sample_cost(self):
        """Even a matching aggregate cannot make a stale candidate length valid."""
        loader = _loader(save_by_idx=False)
        next(iter(loader))
        bad = loader.state_dict()
        sample, _ = bad["buffer"][0]
        bad.update(buffer=[(sample, 7)], buffer_token_count=7)
        with self.assertRaisesRegex(ValueError, "cost"):
            loader.load_state_dict(bad)

    def test_reject_replay_outside_budget(self):
        """An index checkpoint from a wider row must not put an unselectable item in the pool."""
        original = _loader(save_by_idx=True)
        next(iter(original))
        state = original.state_dict()
        restored = TokenBatchLoader(
            _samples(), batch_size=2, dp_world_size=1, max_seq_len=6, min_buffered_samples=1,
            collate_fn=TextPackingCollator(), save_by_idx=True,
        )
        with self.assertRaisesRegex(ValueError, "token_budget"):
            restored.load_state_dict(state)
        self.assertFalse(restored.state_dict()["buffer"])

    def test_collator_ownership(self):
        """A dynamic loader must not change standalone collation for a shared instance."""
        collator = TextPackingCollator()
        loader = TokenBatchLoader(
            _samples(), batch_size=2, dp_world_size=1, max_seq_len=8, min_buffered_samples=1,
            collate_fn=collator,
        )
        self.assertTrue(loader.batch_collate_fn.independent_rows)
        self.assertFalse(collator.independent_rows)
        self.assertEqual(collator(_samples()[:2])["input_ids"].shape, (1, 5))

    def test_model_row_requirement(self):
        """Check known row counts at assembly and defer custom collation to the runtime."""
        loader = _loader()
        adapter = Qwen35PackedRuntime()
        runtime = TextParallelBatch(
            None, "cpu", None, {}, False, source_type="online",
            dataloader_context=SimpleNamespace(), runtime_input_adapter=adapter,
        )
        config = SimpleNamespace(dataset=None, dataloader=SimpleNamespace(
            get_batch=SimpleNamespace(build=lambda **kwargs: runtime),
        ))
        trainer = TextTrainer.__new__(TextTrainer)
        trainer.base = SimpleNamespace(config=config, mesh=None, dataloader_context=None,
                                       device="cpu", tokenizer=None, train_dataloader=loader)
        with self.assertRaisesRegex(ValueError, "Qwen35PackedRuntime.*2"):
            trainer._build_get_batch()
        self.assertEqual(loader.state_dict()["batches_yielded"], 0)
        adapter.requires_flattened_packed_batch = True
        trainer._build_get_batch()
        adapter.requires_flattened_packed_batch = False
        loader.drop_last = False
        trainer._build_get_batch()
        loader.drop_last = True
        loader.batch_collate_fn = list
        trainer._build_get_batch()
