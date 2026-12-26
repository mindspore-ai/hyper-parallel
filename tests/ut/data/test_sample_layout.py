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
"""Regression coverage for sample coordinates from source to training inputs."""

import unittest
from types import SimpleNamespace

import torch

from hyper_parallel.data.batching.build_collate_fn import (
    OmniCollator, TextPackingCollator, build_indexed_collate_fn, build_sft_collate_fn,
)
from hyper_parallel.data.batching.build_dataloader import TokenBatchLoader
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.distributed.indexed_text import (
    collate_indexed_text_sequences, pack_indexed_text_samples, split_packed_text_sample,
)
from hyper_parallel.data.distributed.schema import SampleKey
from hyper_parallel.data.distributed.transport import _decode_payload_segment, _encode_payload_segment
from hyper_parallel.data.online.iterable import IterableTransformDataset
from hyper_parallel.data.online.mapping import MappingTransformDataset
from hyper_parallel.data.parallel import DataLoaderParallelContext, build_dataset_batch_sampler
from hyper_parallel.data.sample_layout import (
    BatchLayout, RowLayout, SampleRef, TokenData, attach_ref, bind_sample_keys, candidate_metadata, restore_candidate,
)


def _sample(key, tokens, documents=None):
    """Build one encoded record with an ignored but valid first token."""
    ids = torch.tensor(tokens)
    labels = ids + 1
    labels[0] = -100
    fields = {"input_ids": ids, "labels": labels}
    if documents is not None:
        fields["cu_seq_lens"] = torch.tensor(documents, dtype=torch.int32)
    return attach_ref(fields, SampleRef(key))


def _runtime(**options):
    """Build the training input boundary on one CPU source owner."""
    return TextParallelBatch(
        mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
        data_config={}, pp_shared_data=False, tokenizer=options.pop("tokenizer", None),
        source_type=options.pop("source_type", "online"), **options,
    )


def _loader(by_index):
    """Use a non-empty remainder with either checkpoint mode."""
    samples = [{"input_ids": torch.arange(n) + i * 20, "labels": torch.arange(n) + 1}
               for i, n in enumerate([3, 2, 8, 8, 4, 4, 8, 8, 8, 8, 8, 8])]
    sampler = build_dataset_batch_sampler(total_samples=len(samples), micro_batch_size=2,
                                          dp_world_size=1, dp_rank=0, global_batch_size=2, sampler_type="single")
    return TokenBatchLoader(samples, sampler, TextPackingCollator(pad_to_length=8), batch_size=2,
                            dp_world_size=1, max_seq_len=8, min_buffered_samples=6, save_by_idx=by_index)


class TestSampleLayout(unittest.TestCase):
    """Distinguish source samples, attention segments, padding and physical rows."""

    def test_same_boundaries_can_describe_different_samples(self):
        """A cumulative document vector alone cannot determine sample membership."""
        groups = [
            [_sample("a", [11, 12, 13], [0, 1, 3]), _sample("b", [21, 22])],
            [_sample("c", [11]), _sample("d", [12, 13, 21, 22], [0, 2, 4])],
        ]
        context = DataLoaderParallelContext(cp_rank=1, cp_world_size=2)
        runtime = _runtime(dataloader_context=context, reset_position_ids=True)
        for group, key, offset in zip(groups, ("b", "d"), (1, 3)):
            packed = SamplePacker().pack_selected_samples(group)
            batch = TextPackingCollator(pad_to_length=8)([packed])
            self.assertEqual(batch["input_ids"].tolist(), [[11, 12, 13, 21, 22, 0, 0, 0]])
            self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 1, 3, 5, 8])
            self.assertEqual(set(batch), {"input_ids", "labels", "cu_seq_lens"})
            self.assertEqual(batch.layout.rows[0].valid_length, 5)
            self.assertIsNotNone(batch.layout.locate(0, 0))
            model, loss = runtime(iter([batch]))
            self.assertEqual(model["input_ids"].tolist(), [[22, 0, 0, 0]])
            self.assertEqual(loss["labels"].tolist(), [[23, -100, -100, -100]])
            self.assertFalse({"layout", "ref"} & (set(model) | set(loss)))
            location = runtime.last_layout.locate(0, 0)
            self.assertEqual((location.ref.key, location.record_offset, location.document), (key, offset, 2))
            self.assertIsNone(runtime.last_layout.locate(0, 1))
            with self.assertRaises(IndexError):
                runtime.last_layout.locate(0, 4)
            with self.assertRaises(StopIteration):
                runtime(iter([]))
            self.assertIsNone(runtime.last_layout)

    def test_flatten_then_shard(self):
        """A flattened shard can start in a different logical row."""
        batch = TextPackingCollator(independent_rows=True, pad_to_length=4)(
            [_sample("a", [1, 2]), _sample("b", [3, 4, 5])])
        adapter = PackedAttentionRuntime()
        adapter.requires_flattened_packed_batch = True
        runtime = _runtime(runtime_input_adapter=adapter, attention_mode="compressed",
                           dataloader_context=DataLoaderParallelContext(cp_rank=1, cp_world_size=2))
        model, _ = runtime(iter([batch]))
        self.assertEqual(model["input_ids"].tolist(), [[3, 4, 5, 0]])
        location = runtime.last_layout.locate(0, 1)
        self.assertEqual((location.row, location.ref.key, location.record_offset), (1, "b", 1))
        self.assertIsNone(runtime.last_layout.locate(0, 3))

    def test_media_and_documents_share_offsets(self):
        """Image positions follow sample offsets independently of document count."""
        left = _sample(7, [1, 2, 3], [0, 1, 3])
        right = _sample(9, [4, 5])
        right.update(image_token_starts=torch.tensor([1]), image_patch_lengths=torch.tensor([1]))
        packed = SamplePacker().pack_selected_samples([left, right])
        batch = OmniCollator(pad_to_length=8)([packed])
        self.assertEqual(batch["image_token_starts"].tolist(), [4])
        runtime = OmniParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu")
        runtime(iter([batch]))
        self.assertEqual(runtime.last_layout.locate(0, 4).ref.key, 9)
        self.assertFalse(runtime.last_layout.labels_are_shifted)

    def test_prepared_and_grouped_rows(self):
        """Default collation must not duplicate the first record's identity."""
        batch = build_indexed_collate_fn()([_sample(7, [1, 9, 2]), _sample(8, [3, 4, 5])])
        runtime = _runtime(source_type="offline", tokenizer=SimpleNamespace(eod=9))
        runtime(iter([batch]))
        self.assertEqual(runtime.last_layout.locate(0, 2).document, 1)
        self.assertEqual(runtime.last_layout.locate(1, 0).ref.key, 8)
        grouped = TokenData({"input_ids": batch["input_ids"], "labels": batch["labels"],
                             "cu_seq_lens": [[0, 2, 3], [0, 3, -1]]}, ref=SampleRef(10))
        prepared = build_sft_collate_fn()([grouped, _sample(11, [5, 6], [0, 2])])
        self.assertEqual(prepared.layout.locate(1, 1).ref, SampleRef(10, 1))
        self.assertEqual(prepared.layout.locate(2, 1).ref.key, 11)
        self.assertIsNone(prepared.layout.locate(2, 2))

    def test_split_reorder_and_repack(self):
        """Split views retain original offsets even after planner reordering."""
        sample = _sample(7, [11, 12, 13, 14, 0], [0, 2, 5])
        sample["labels"][-1] = -100
        first, second = split_packed_text_sample(sample, pad_token_id=0)
        self.assertEqual(second["input_ids"].data_ptr(), sample["input_ids"][2:].data_ptr())
        row = pack_indexed_text_samples([second, first], 6)
        batch = collate_indexed_text_sequences([row])
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 2, 4, 6])
        self.assertEqual(batch.layout.locate(0, 1).record_offset, 3)
        self.assertEqual(batch.layout.locate(0, 2).record_offset, 0)
        self.assertIsNone(batch.layout.locate(0, 4))
        routed = bind_sample_keys(row, [(1, 9), (0, 2)])
        self.assertEqual(routed.layout.locate(0, 0).ref.key, (1, 9))
        self.assertEqual(routed.layout.locate(0, 0).record_offset, 2)

    def test_payload_codec_preserves_split_offsets(self):
        """The tensor transport codec must carry source metadata with the payload."""
        source = _sample(19, [11, 12, 13, 14], [0, 2, 4])
        key = SampleKey(0, 19, 3, 1)
        _, second = split_packed_text_sample(source)
        wire = _encode_payload_segment([(key, second)])
        ((received_key, received),) = _decode_payload_segment(wire)
        row = bind_sample_keys(pack_indexed_text_samples([received], 4), [received_key])
        self.assertEqual(row.layout.locate(0, 0).ref.key, key)
        self.assertEqual(row.layout.locate(0, 1).record_offset, 3)
        self.assertEqual(row["input_ids"].tolist(), [13, 14, 0, 0])

    def test_expansion_and_unknown_stream_identity(self):
        """Preserve expansion order and avoid making up stream indices."""
        def expand(_):
            return [{"input_ids": torch.tensor([1])}, {"input_ids": torch.tensor([2])}]

        items = MappingTransformDataset([{}], expand).get_item(0)
        self.assertEqual([item.ref for item in items], [SampleRef(0), SampleRef(0, 1)])
        stream = IterableTransformDataset([{"id": "record"}, {}], expand)
        known, unknown = list(stream)
        self.assertEqual(known[1].ref, SampleRef("record", 1))
        self.assertEqual(unknown[0].ref, SampleRef())

    def test_replay_retains_references_and_reads_legacy_samples(self):
        """Check both checkpoint modes and the legacy full-payload buffer."""
        for by_index in (True, False):
            loader = _loader(by_index)
            source = iter(loader)
            next(source)
            state = loader.state_dict()
            self.assertTrue(state["buffer"])
            expected = next(source)
            restored = _loader(by_index)
            restored.load_state_dict(state)
            replay = next(iter(restored))
            self.assertEqual(expected.layout, replay.layout)
            for name, value in expected.items():
                self.assertTrue(torch.equal(value, replay[name]))
            if not by_index:
                state.pop("buffer_sample_refs")
                legacy = _loader(False)
                legacy.load_state_dict(state)
                replay = next(iter(legacy))
                self.assertTrue(torch.equal(expected["input_ids"], replay["input_ids"]))
                self.assertIsNone(replay.layout.locate(0, 0).ref.key)

    def test_buffered_packed_record_round_trip(self):
        """Full checkpoints must keep prepacked subdivisions outside tensor fields."""
        packed = SamplePacker().pack_selected_samples([_sample(3, [1, 2]), _sample(5, [3])])
        restored = restore_candidate(dict(packed), candidate_metadata(packed))
        self.assertEqual(restored.layout, packed.layout)
        self.assertEqual(restored.layout.locate(0, 2).ref.key, 5)
        self.assertIs(restored["input_ids"], packed["input_ids"])

    def test_invalid_partition_rejected_before_packing(self):
        """Catch mismatched per-sample lengths even when aggregate length matches."""
        samples = [_sample(1, [1, 2]), _sample(2, [3, 4])]
        samples[0]["labels"] = torch.tensor([1])
        samples[1]["labels"] = torch.tensor([2, 3, 4])
        with self.assertRaisesRegex(ValueError, "aligned"):
            SamplePacker().pack_selected_samples(samples)
        for offsets in ([0, 1, 1, 2], [0, 1.5, 2], [0, 3]):
            with self.assertRaises(ValueError):
                RowLayout.single(SampleRef(), 2, offsets)
        with self.assertRaises(ValueError):
            BatchLayout((RowLayout.single(SampleRef(), 3),), 2)
