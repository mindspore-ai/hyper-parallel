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
"""Model-owned alignment keeps the packing budget equal to the padded row."""

import unittest
from types import SimpleNamespace

import torch
from torch.utils._pytree import tree_flatten

from hyper_parallel.data.batching.build_collate_fn import (
    IGNORE_INDEX,
    TextPackingCollator,
    build_online_text_collate_fn,
)
from hyper_parallel.data.batching.build_dataloader import TokenBatchLoader
from hyper_parallel.data.batching.dynamic_batch import TokenBudgetCandidateBuffer
from hyper_parallel.data.online.mapping import MappingTransformDataset
from hyper_parallel.data.parallel import build_dataset_batch_sampler
from hyper_parallel.data.text.text_transform import PlaintextTransform
from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime
from hyper_parallel.models.deepseek_v41.data.text_transform import (
    DeepseekV41TextTransform,
    build_deepseek_v41_text_transform,
)
from hyper_parallel.trainer.config.target import Target
from hyper_parallel.trainer.text_trainer import TextTrainer


class _StubTokenizer:
    """Encode characters as ids and expose one end-of-sequence token."""

    eos_token_id = 9

    @staticmethod
    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        """Map each character to its ordinal token id."""
        del add_special_tokens
        return [ord(char) % 100 for char in text]


class _StubPaddedTokenizer(_StubTokenizer):
    """Prefer a dedicated pad token over the end-of-sequence fallback."""

    pad_token_id = 7


def _sample(length: int) -> dict:
    """Build one encoded online sample with the requested token count."""
    return {
        "input_ids": torch.arange(length),
        "labels": torch.arange(1, length + 1),
    }


class TestDeepseekV41TextTransform(unittest.TestCase):
    """The model-owned transform aligns documents before packing selection."""

    def test_infer_active_alignment_only_when_omitted(self) -> None:
        """Zero denotes an uncompressed layer. Explicit natural lengths must survive."""
        for ratios, multiple in (([0, 0], 1), ([0, 2, 2], 2), ([0, 2, 3], 6)):
            kwargs = {
                "tokenizer": _StubTokenizer(),
                "max_seq_len": 12,
                "model_config": SimpleNamespace(v41_compress_ratios=ratios),
            }
            inferred = build_deepseek_v41_text_transform("plaintext", **kwargs)
            natural = build_deepseek_v41_text_transform("plaintext", sample_alignment_size=1, **kwargs)
            self.assertEqual(inferred.sample_alignment_size, multiple)
            self.assertEqual(natural({"text": "abc"})[0]["input_ids"].numel(), 3)

    def test_trainer_keeps_physical_masks_across_document_changes(self) -> None:
        """Real ignored labels, document padding and a fixed row tail have different meanings."""
        trainer = TextTrainer.__new__(TextTrainer)
        dataset = SimpleNamespace(data_config={"max_seq_len": 12}, data_transform=Target(
            build_deepseek_v41_text_transform, target_path="text", data_type="plaintext",
        ))
        dataloader = SimpleNamespace(
            collate_fn=Target(build_online_text_collate_fn, target_path="collate"), load_balance=None,
        )
        config = SimpleNamespace(dataset=dataset, dataloader=dataloader,
                                 training=SimpleNamespace(global_batch_size=1, micro_batch_size=1))
        mesh = SimpleNamespace(tp_size=2, cp_size=1, dp_size=1, tp_rank=0, tp_world_size=2, cp_rank=0, cp_world_size=1)
        trainer.base = SimpleNamespace(config=config, mesh=mesh, tokenizer=_StubTokenizer(), chat_template=None,
                                       model_config=SimpleNamespace(v41_compress_ratios=[0, 2]))
        trainer._build_data_transform()
        trainer._build_collate_fn()
        adapter = DeepseekV41Runtime(
            compress_ratios=[2], include_position_ids=False, include_image_sequence_start=False,
        )
        specs = []
        for documents, invalid in ((("abc", "defg"), [3, 8, 9, 10, 11]), (("abcd", "efghijkl"), [])):
            samples = [trainer.base.data_transform({"text": text})[0] for text in documents]
            samples[0]["labels"][0] = IGNORE_INDEX
            batch = trainer.base.collate_fn(samples)
            model_inputs = adapter.build(batch=batch, parallel_context=mesh)
            inputs = adapter.prepare_graph_inputs({"input_ids": batch["input_ids"], **model_inputs})
            specs.append(tree_flatten(inputs)[1])
            for key in ("kl_token_valid_mask", "router_token_mask"):
                self.assertEqual(inputs[key][0].tolist(), [i not in invalid for i in range(12)])
        self.assertEqual(specs[0], specs[1])

    def test_misaligned_boundary_reports_yaml_correction(self) -> None:
        """An aligned row end cannot repair an odd internal boundary."""
        adapter = DeepseekV41Runtime(
            compress_ratios=[2], include_position_ids=False, include_image_sequence_start=False,
        )
        batch = {"input_ids": torch.arange(8).unsqueeze(0), "cu_seq_lens": torch.tensor([0, 3, 8])}
        mesh = SimpleNamespace(tp_rank=0, tp_world_size=1, cp_rank=0, cp_world_size=1)
        metadata = adapter.build(batch=batch, parallel_context=mesh)
        hint = r"multiple of 2.*\[3\].*dataset\.data_transform\.sample_alignment_size: 2"
        with self.assertRaisesRegex(ValueError, hint):
            adapter.prepare_graph_inputs({"input_ids": batch["input_ids"], **metadata})

    def test_plaintext_transform_pads_document_tails(self) -> None:
        """Odd samples grow to the alignment; labels mask the padding."""
        transform = DeepseekV41TextTransform(
            _StubTokenizer(), max_seq_len=8, sample_alignment_size=2,
        )
        # "abcde" + eos -> one 5-token sample, padded to 6 with the eos id.
        samples = transform({"text": "abcde"})
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["input_ids"].shape[-1], 6)
        self.assertEqual(int(samples[0]["labels"][-2]), 9)
        self.assertEqual(int(samples[0]["labels"][-1]), IGNORE_INDEX)
        self.assertEqual(int(samples[0]["input_ids"][-1]), 9)
        self.assertEqual(samples[0]["token_valid_mask"].tolist(), [True] * 5 + [False])

    def test_aligned_and_natural_samples_keep_physical_positions(self) -> None:
        """The packer concatenates all samples even if only one supplied a mask."""
        transform = DeepseekV41TextTransform(_StubTokenizer(), max_seq_len=12, sample_alignment_size=2)
        first = transform({"text": "abcde"})[0]
        second = transform({"text": "abcd"})[0]
        collate = TextPackingCollator(pad_to_length=12, emit_token_valid_mask=True)
        packed = collate([first, second])
        self.assertEqual(packed["cu_seq_lens"].tolist(), [0, 6, 10, 12])
        self.assertEqual(packed["token_valid_mask"].tolist(), [[True] * 5 + [False] + [True] * 4 + [False] * 2])
        self.assertNotIn("token_valid_mask", second)

    def test_pad_token_id_preferred_over_eos(self) -> None:
        """A dedicated pad token is used for the aligned tail."""
        transform = DeepseekV41TextTransform(
            _StubPaddedTokenizer(), max_seq_len=8, sample_alignment_size=2,
        )
        samples = transform({"text": "abcde"})
        self.assertEqual(int(samples[0]["input_ids"][-1]), 7)
        self.assertEqual(int(samples[0]["labels"][-1]), IGNORE_INDEX)

    def test_alignment_default_keeps_natural_lengths(self) -> None:
        """Default 1 leaves every emitted sample unchanged."""
        transform = DeepseekV41TextTransform(_StubTokenizer(), max_seq_len=4)
        samples = transform({"text": "abcdef"})
        # Windows: [a,b,c,d,e] -> 4 tokens, [e,f,eos] -> 2 tokens.
        self.assertEqual([sample["input_ids"].numel() for sample in samples], [4, 2])

    def test_budget_smaller_than_one_block_is_rejected(self) -> None:
        """Reject unusable budgets before the loader starts discarding documents."""
        for limit, block in ((1, 2), (3, 4)):
            with self.assertRaisesRegex(ValueError, rf"max_seq_len={limit}.*block of {block}.*max_seq_len: {block}"):
                DeepseekV41TextTransform(_StubTokenizer(), max_seq_len=limit, sample_alignment_size=block)

    def test_document_windows_keep_every_supervised_position(self) -> None:
        """A TP1 row may have an odd budget. Compare against the unsplit next-token stream."""
        tokenizer = _StubPaddedTokenizer()
        documents = ["".join(chr(32 + (i * 17 + i // 13) % 92) for i in range(n)) for n in (215, 110)]
        mesh = SimpleNamespace(tp_rank=0, tp_world_size=1, cp_rank=0, cp_world_size=1)
        runtime = DeepseekV41Runtime(
            compress_ratios=[2], include_position_ids=False, include_image_sequence_start=False,
        )
        for limit, fixed in ((111, False), (112, False), (111, True), (112, True)):
            for alignment in ({}, {"sample_alignment_size": 2}):
                with self.subTest(limit=limit, fixed=fixed, alignment=alignment):
                    transform = build_deepseek_v41_text_transform(
                        "plaintext", tokenizer=tokenizer, max_seq_len=limit, drop_ragged_tail=False,
                        model_config=SimpleNamespace(v41_compress_ratios=[0, 2]), **alignment,
                    )
                    self.assertEqual(transform.max_seq_len, limit)
                    collate = TextPackingCollator(max_seq_len=limit, pad_to_length=limit if fixed else None,
                                                  emit_token_valid_mask=True)
                    total = 0
                    for text in documents:
                        source = tokenizer.encode(text) + [tokenizer.eos_token_id]
                        inputs, targets = [], []
                        for sample in transform({"text": text}):
                            batch = collate([sample])
                            length = batch["input_ids"].numel()
                            self.assertLessEqual(length, limit)
                            expected = min(len(source) - 1 - len(inputs), limit // 2 * 2)
                            self.assertEqual(length, limit if fixed else expected + expected % 2)
                            mask = batch["token_valid_mask"][0]
                            self.assertEqual(mask.tolist(), [True] * expected + [False] * (length - expected))
                            self.assertTrue((batch["labels"][0, ~mask] == IGNORE_INDEX).all())
                            inputs.extend(batch["input_ids"][0, mask].tolist())
                            targets.extend(batch["labels"][0, mask].tolist())
                            metadata = runtime.build(batch=batch, parallel_context=mesh)
                            args = {"input_ids": batch["input_ids"], **metadata}
                            if fixed and limit % 2:
                                hint = r"multiple of 2.*111.*dataset\.data_config\.max_seq_len: 112"
                                with self.assertRaisesRegex(ValueError, hint):
                                    runtime.prepare_graph_inputs(args)
                            else:
                                prepared = runtime.prepare_graph_inputs(args)
                                self.assertTrue(all(i % 2 == 0 for i in batch["cu_seq_lens"].tolist()))
                                for key in ("kl_token_valid_mask", "router_token_mask"):
                                    self.assertTrue(torch.equal(prepared[key][0], mask))
                        self.assertEqual(inputs, source[:-1])
                        self.assertEqual(targets, source[1:])
                        total += len(targets)
                    self.assertEqual(total, 325)

    def test_shortened_window_warns_when_dropping_tail(self) -> None:
        """An implicit alignment can move just the EOS target into a dropped tail."""
        config = SimpleNamespace(v41_compress_ratios=[0, 2])
        sample = {"text": "a" * 111}
        tokenizer = _StubPaddedTokenizer()
        with self.assertLogs(DeepseekV41TextTransform.__module__, level="WARNING") as logs:
            drop = DeepseekV41TextTransform(tokenizer, 111, drop_ragged_tail=True, model_config=config)
        self.assertIn("from 111 to 110", logs.output[0])
        self.assertEqual([item["labels"].numel() for item in drop(sample)], [110])
        keep = DeepseekV41TextTransform(tokenizer, 111, model_config=config)
        self.assertEqual(keep(sample)[1]["labels"].tolist(), [tokenizer.eos_token_id, IGNORE_INDEX])
        natural = DeepseekV41TextTransform(tokenizer, 111, drop_ragged_tail=True, sample_alignment_size=1)
        self.assertEqual(natural(sample)[0]["labels"][-1].item(), tokenizer.eos_token_id)

    def test_invalid_alignment_rejected(self) -> None:
        """Zero, negative, and boolean alignments fail at construction."""
        for bad_value in (0, -2, True):
            with self.subTest(sample_alignment_size=bad_value):
                with self.assertRaisesRegex(ValueError, "sample_alignment_size"):
                    DeepseekV41TextTransform(
                        _StubTokenizer(), max_seq_len=4,
                        sample_alignment_size=bad_value,
                    )


class TestIndexedWindowReplay(unittest.TestCase):
    """Resume expanded documents without changing the raw supervision intervals."""

    @staticmethod
    def _reader(transform: PlaintextTransform, length: int, *, save_by_idx: bool = True) -> TokenBatchLoader:
        text = "".join(chr(32 + i % 90) for i in range(length))
        dataset = MappingTransformDataset([{"text": text}, {"text": text[::-1]}, {"text": text}], transform)
        return TokenBatchLoader(
            dataset, batch_size=1, dp_world_size=1, max_seq_len=transform.max_seq_len,
            min_buffered_samples=1, repeat=True, save_by_idx=save_by_idx,
            collate_fn=build_online_text_collate_fn(
                max_seq_len=transform.max_seq_len, pad_to_length=False, emit_token_valid_mask=True,
            ),
        )

    def test_legacy_indices_require_unambiguous_window_policy(self) -> None:
        """The old default used ordinary plaintext windows, with no replay metadata."""
        tokenizer = _StubPaddedTokenizer()
        for budget, length in ((111, 221), (512, 269)):
            with self.subTest(budget=budget):
                original = self._reader(PlaintextTransform(tokenizer, budget), length)
                iterator = iter(original)
                next(iterator)
                state = original.state_dict()
                self.assertNotIn("index_replay_policy", state["dataloader"])
                expected = [next(iterator) for _ in range(3)]
                for kwargs in ({}, {"sample_alignment_size": 2}):
                    transform = build_deepseek_v41_text_transform(
                        "plaintext", tokenizer=tokenizer, max_seq_len=budget,
                        model_config=SimpleNamespace(v41_compress_ratios=[0, 2]), **kwargs,
                    )
                    expected_error = ("buffer_token_count" if kwargs and budget == 512
                                      else "dataset.data_transform.sample_alignment_size: 1")
                    incompatible = self._reader(transform, length)
                    before = incompatible.state_dict()
                    with self.assertRaisesRegex(ValueError, expected_error):
                        incompatible.load_state_dict(state)
                    self.assertEqual(incompatible.state_dict(), before)
                restored = self._reader(DeepseekV41TextTransform(tokenizer, budget, sample_alignment_size=1), length)
                restored.load_state_dict(state)
                resumed = iter(restored)
                for batch in expected:
                    torch.testing.assert_close(next(resumed), batch)
                self.assertEqual(expected[0]["labels"][0, -1].item(), tokenizer.eos_token_id)
                if budget == 111:
                    self.assertEqual(state["dataloader"]["buffer"], [(0, 1)])
                    self.assertEqual(expected[0]["labels"].numel(), 110)

    def test_legacy_alignment_dropped_a_full_window(self) -> None:
        """Old explicit alignment 2 renumbered the tail as window zero after dropping 111 tokens."""
        class LegacyAligned(PlaintextTransform):
            """Reproduce the old overflow filter for 111-token windows and an even tail."""

            def __call__(self, sample: dict) -> list[dict]:
                """Keep only the windows whose aligned length fits the original row budget."""
                return [item for item in super().__call__(sample) if item["input_ids"].numel() <= 110]

        tokenizer = _StubPaddedTokenizer()
        reader = self._reader(LegacyAligned(tokenizer, 111), 221)
        next(iter(reader))
        state = reader.state_dict()
        self.assertEqual(state["dataloader"]["buffer"], [(1, 0)])
        self.assertEqual(state["dataloader"]["buffer_token_count"], 110)
        target = self._reader(DeepseekV41TextTransform(tokenizer, 111, sample_alignment_size=2), 221)
        with self.assertRaisesRegex(ValueError, "original version"):
            target.load_state_dict(state)

    def test_legacy_explicit_alignment_preserves_compatible_stride(self) -> None:
        """A full 4096-token window and a 120-token tail needed no padding under the old alignment 2."""
        tokenizer = _StubPaddedTokenizer()
        reader = self._reader(PlaintextTransform(tokenizer, 4096), 4216)
        iterator = iter(reader)
        next(iterator)
        state = reader.state_dict()
        self.assertEqual(state["dataloader"]["buffer_token_count"], 120)
        target = self._reader(DeepseekV41TextTransform(tokenizer, 4096, sample_alignment_size=2), 4216)
        target.load_state_dict(state)
        torch.testing.assert_close(next(iter(target)), next(iterator))

    def test_elastic_resume_checks_pending_windows_on_other_lanes(self) -> None:
        """After a DP resize, a later lane must fail before the first compatible lane yields a batch."""
        documents = [{"text": char * size} for char, size in zip("ABCDEF", (512, 781, 512, 512, 512, 512))]
        tokenizer = _StubPaddedTokenizer()

        def reader(transform: PlaintextTransform, dp: int, rank: int) -> TokenBatchLoader:
            """Use sequential source indices to leave a tail only on the second lane."""
            return TokenBatchLoader(
                MappingTransformDataset(documents, transform),
                build_dataset_batch_sampler(
                    total_samples=len(documents), micro_batch_size=1, global_batch_size=dp,
                    dp_world_size=dp, dp_rank=rank, sampler_type="single",
                ),
                collate_fn=list, batch_size=1, dp_world_size=dp, max_seq_len=512,
                min_buffered_samples=1, repeat=True,
            )

        states = []
        for rank in range(2):
            source = reader(PlaintextTransform(tokenizer, 512), 2, rank)
            next(iter(source))
            states.append(source.state_dict())
        self.assertEqual([state["dataloader"]["buffer"] for state in states], [[], [(1, 1)]])
        for alignment in (None, 2):
            target = reader(DeepseekV41TextTransform(
                tokenizer, 512, sample_alignment_size=alignment, model_config=SimpleNamespace(v41_compress_ratios=[2]),
            ), 1, 0)
            with self.assertRaisesRegex(ValueError, "Legacy"):
                target.load_state_dict({"rank_states": states})

    def test_replay_checks_policy_and_unpadded_interval(self) -> None:
        """Compare successive batches and detect a shifted or resized source span, even at equal cost."""
        tokenizer = _StubPaddedTokenizer()
        inferred = build_deepseek_v41_text_transform(
            "plaintext", tokenizer=tokenizer, max_seq_len=111, model_config=SimpleNamespace(v41_compress_ratios=[2]),
        )
        explicit = DeepseekV41TextTransform(tokenizer, 111, sample_alignment_size=2)
        reader = self._reader(inferred, 221)
        iterator = iter(reader)
        next(iterator)
        state = reader.state_dict()
        self.assertEqual(state["dataloader"]["buffer_source_spans"], [(110, 220), (220, 221)])
        expected = [next(iterator) for _ in range(3)]
        for by_index in (True, False):
            restored = self._reader(explicit, 221, save_by_idx=by_index)
            restored.load_state_dict(state)
            resumed = iter(restored)
            for batch in expected:
                torch.testing.assert_close(next(resumed), batch)
        for other in (DeepseekV41TextTransform(tokenizer, 111),
                      DeepseekV41TextTransform(tokenizer, 112, sample_alignment_size=2)):
            with self.assertRaisesRegex(ValueError, "window policy changed"):
                self._reader(other, 221).load_state_dict(state)
        with self.assertRaisesRegex(ValueError, "source intervals changed"):
            self._reader(explicit, 222).load_state_dict(state)

    def test_legacy_empty_buffer_starts_at_next_source(self) -> None:
        """An empty legacy buffer has no expanded window indices to reinterpret."""
        tokenizer = _StubPaddedTokenizer()
        reader = self._reader(PlaintextTransform(tokenizer, 110), 110)
        iterator = iter(reader)
        next(iterator)
        state = reader.state_dict()
        self.assertEqual(state["dataloader"]["buffer"], [])
        restored = self._reader(DeepseekV41TextTransform(tokenizer, 110, sample_alignment_size=2), 110)
        restored.load_state_dict(state)
        torch.testing.assert_close(next(iter(restored)), next(iterator))


class TestTextPackingCollator(unittest.TestCase):
    """Aligned samples pack unchanged; the budget counts their real length."""

    def test_packed_boundaries_follow_aligned_samples(self) -> None:
        """Pre-aligned documents pack into even cu_seq_lens boundaries."""
        collator = TextPackingCollator()
        batch = collator([_sample(4), _sample(4), _sample(6)])
        self.assertEqual(batch["input_ids"].shape, (1, 14))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 4, 8, 14])

    def test_budgeted_row_never_exceeds_an_equal_pad_length(self) -> None:
        """Aligned transform output plus budget selection keeps the row bounded."""
        collator = TextPackingCollator(pad_to_length=12)
        buffer = TokenBudgetCandidateBuffer(token_budget=12, min_buffered_samples=1)
        # Emulate the aligned transform: each odd length is already padded.
        for length in (6, 8, 4, 2, 6):
            buffer.put_item(_sample(length))
        while not buffer.empty():
            selected = buffer.get_micro_batch()
            batch = collator(selected)
            self.assertLessEqual(int(batch["input_ids"].shape[-1]), 12)
            self.assertFalse(
                any(boundary % 2 for boundary in batch["cu_seq_lens"].tolist())
            )

    def test_budget_rejects_overflowing_group(self) -> None:
        """A group whose real lengths overflow the budget is split."""
        buffer = TokenBudgetCandidateBuffer(token_budget=12, min_buffered_samples=1)
        buffer.put_item(_sample(6))
        buffer.put_item(_sample(8))
        self.assertEqual(len(buffer.get_micro_batch()), 1)  # 6 + 8 > 12


if __name__ == "__main__":
    unittest.main()
