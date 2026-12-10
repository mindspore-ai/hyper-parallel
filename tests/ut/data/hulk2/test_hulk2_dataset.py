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
"""Packed-text adapter contract: masks, causal alignment, padding, and input rejection."""

from __future__ import annotations

import unittest
from typing import Any

import torch

from hyper_parallel.data.hulk2 import IGNORE_INDEX, Hulk2PackedDataset


class FakeReader:
    """Serve fixed packed samples without touching any on-disk dataset."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        """Keep the samples this reader hands out by index."""
        self.samples = samples

    def __len__(self) -> int:
        """Return the number of packed samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one packed sample."""
        return self.samples[index]


def packed_sample(
        tokens: list[int],
        boundaries: list[int],
        mask: list[float] | None = None,
        *,
        padded_boundaries: list[int] | None = None,
        labels: list[int] | None = None,
        extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one packed reader sample whose labels are already right-shifted."""
    token_ids = torch.tensor(tokens, dtype=torch.int64)
    if labels is None:
        labels = torch.cat((token_ids[1:], torch.tensor([IGNORE_INDEX]))).tolist()
    # Ignored targets carry no supervision, so the default mask is zero exactly there; the
    # adapter rejects mask=1 on an IGNORE_INDEX label because the loss would skip the target
    # while the token count still fed the denominator.
    loss_mask = [0.0 if label == IGNORE_INDEX else 1.0 for label in labels] if mask is None else mask
    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
    cu_seqlens_padded = cu_seqlens.clone() if padded_boundaries is None else \
        torch.tensor(padded_boundaries, dtype=torch.int32)
    boundaries = cu_seqlens.tolist()
    positions = [pos for start, end in zip(boundaries[:-1], boundaries[1:]) for pos in range(end - start)]
    sample = {
        "tokens": token_ids,
        "labels": torch.tensor(labels, dtype=torch.int64),
        "loss_mask": torch.tensor(loss_mask, dtype=torch.float32),
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_padded": cu_seqlens_padded,
        "position_ids": torch.tensor(positions, dtype=torch.int64),
        "length": torch.tensor(len(tokens), dtype=torch.int64),
    }
    if extra:
        sample.update(extra)
    return sample


def dataset(samples: list[dict[str, Any]], **options: Any) -> Hulk2PackedDataset:
    """Wrap samples in the adapter with a small vocabulary by default."""
    options.setdefault("vocab_size", 16)
    return Hulk2PackedDataset(FakeReader(samples), **options)


class TestPackedContract(unittest.TestCase):
    """Verify the fields, dtypes and shapes the batch runtime receives."""

    def test_fields_are_one_by_sequence_and_cover_the_physical_length(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])])[0]
        self.assertEqual(sorted(batch),
                         ["cu_seq_lens", "input_ids", "labels", "loss_mask", "real_query_length"])
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 6))
        self.assertEqual(tuple(batch["labels"].shape), (1, 6))
        self.assertEqual(tuple(batch["loss_mask"].shape), (1, 6))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 3, 6])
        real = batch["real_query_length"]
        self.assertEqual(tuple(real.shape), ())
        self.assertEqual(real.dtype, torch.int64)
        self.assertEqual(int(real), 6)

    def test_source_mask_is_preserved_verbatim(self) -> None:
        # The last position is the ignored sentinel target, so its source mask is zero; the
        # adapter must forward the remaining pattern unchanged instead of rebuilding it.
        mask = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 6], mask)])[0]
        self.assertEqual(batch["loss_mask"].tolist(), [[1, 0, 1, 1, 0, 0]])

    def test_fractional_mask_is_rejected_before_the_integer_cast(self) -> None:
        with self.assertRaisesRegex(ValueError, "refusing to cast a fractional mask"):
            _ = dataset([packed_sample([1, 2, 3, 4], [0, 4], [1.0, 0.5, 1.0, 1.0])])[0]

    def test_integral_float_mask_is_accepted(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4], [1.0, 0.0, 1.0, 0.0])])[0]
        self.assertEqual(batch["loss_mask"].tolist(), [[1, 0, 1, 0]])

    def test_labels_that_are_not_shifted_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "must already be right-shifted"):
            _ = dataset([sample])[0]

    def test_mask_one_where_label_is_ignored_is_rejected(self) -> None:
        # A live mask on an ignored target would skip the loss yet still count the token in
        # the optimizer-step denominator, so the two views of supervision would disagree.
        for live_mask in ([1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0]):
            with self.subTest(live_mask=live_mask):
                sample = packed_sample(
                    [1, 2, 3, 4], [0, 4],
                    mask=live_mask,
                    labels=[2, 3, IGNORE_INDEX, IGNORE_INDEX],
                )
                with self.assertRaisesRegex(ValueError, "must be zero where labels are IGNORE_INDEX"):
                    _ = dataset([sample])[0]

    def test_mask_zero_where_label_is_ignored_is_accepted(self) -> None:
        sample = packed_sample(
            [1, 2, 3, 4], [0, 4],
            mask=[1.0, 1.0, 0.0, 0.0],
            labels=[2, 3, IGNORE_INDEX, IGNORE_INDEX],
        )
        batch = dataset([sample])[0]
        self.assertEqual(batch["loss_mask"].tolist(), [[1, 1, 0, 0]])

    def test_masked_targets_are_ignored_by_the_shift_check(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[2, 3, IGNORE_INDEX, IGNORE_INDEX])
        batch = dataset([sample])[0]
        self.assertEqual(batch["labels"].tolist(), [[2, 3, IGNORE_INDEX, IGNORE_INDEX]])

    def test_all_ignored_labels_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[IGNORE_INDEX] * 4)
        with self.assertRaisesRegex(ValueError, "no usable target"):
            _ = dataset([sample])[0]

    def test_empty_sample_is_rejected(self) -> None:
        sample = packed_sample([1], [0, 1], labels=[IGNORE_INDEX])
        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            _ = dataset([sample])[0]

    def test_missing_boundary_field_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        del sample["cu_seqlens"]
        with self.assertRaisesRegex(ValueError, "must provide the 'cu_seqlens' field"):
            _ = dataset([sample])[0]

    def test_missing_mask_field_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        del sample["loss_mask"]
        with self.assertRaisesRegex(ValueError, "must provide the 'loss_mask' field"):
            _ = dataset([sample])[0]

    def test_length_field_mismatch_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], extra={"length": torch.tensor(5)})
        with self.assertRaisesRegex(ValueError, "does not match packed tokens"):
            _ = dataset([sample])[0]

    def test_max_seqlen_mismatch_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 2, 4], extra={"max_seqlen": torch.tensor(3)})
        with self.assertRaisesRegex(ValueError, "does not match padded boundaries"):
            _ = dataset([sample])[0]

    def test_padded_boundaries_differing_from_plain_boundaries_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], padded_boundaries=[0, 2, 4])
        with self.assertRaisesRegex(ValueError, "differs from cu_seqlens_padded"):
            _ = dataset([sample])[0]

    def test_non_zero_first_boundary_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must start at zero"):
            _ = dataset([packed_sample([1, 2, 3, 4], [1, 4])])[0]

    def test_boundaries_that_do_not_end_at_the_length_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must equal the packed length"):
            _ = dataset([packed_sample([1, 2, 3, 4], [0, 3])])[0]

    def test_non_increasing_boundaries_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4, 4])
        with self.assertRaisesRegex(ValueError, "must be strictly increasing"):
            _ = dataset([sample])[0]

    def test_float_token_ids_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = torch.tensor([1.0, 2.0, 3.0, 4.0])
        with self.assertRaisesRegex(ValueError, "tokens must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_float_boundaries_are_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["cu_seqlens"] = torch.tensor([0.0, 4.0])
        with self.assertRaisesRegex(ValueError, "cu_seqlens must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_non_mapping_sample_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must return a mapping"):
            _ = Hulk2PackedDataset(FakeReader([torch.zeros(4)]), vocab_size=16)[0]

    def test_reader_without_mapping_interface_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must implement __len__ and __getitem__"):
            Hulk2PackedDataset(object(), vocab_size=16)


class TestOptionalMetadata(unittest.TestCase):
    """Verify optional metadata fields are read as strict integer scalars."""

    def test_integral_length_is_accepted(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], extra={"length": torch.tensor(4)})
        self.assertEqual(tuple(dataset([sample])[0]["input_ids"].shape), (1, 4))

    def test_float_length_is_rejected_instead_of_truncated(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], extra={"length": torch.tensor([4.9])})
        with self.assertRaisesRegex(ValueError, "length must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_bool_length_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], extra={"length": torch.tensor([True])})
        with self.assertRaisesRegex(ValueError, "length must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_multi_element_length_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], extra={"length": torch.tensor([4, 4])})
        with self.assertRaisesRegex(ValueError, "length must be a scalar, got 2 values"):
            _ = dataset([sample])[0]

    def test_float_max_seqlen_is_rejected_instead_of_truncated(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 2, 4], extra={"max_seqlen": torch.tensor([2.5])})
        with self.assertRaisesRegex(ValueError, "max_seqlen must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_bool_max_seqlen_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 2, 4], extra={"max_seqlen": torch.tensor([True])})
        with self.assertRaisesRegex(ValueError, "max_seqlen must use an integer dtype"):
            _ = dataset([sample])[0]

    def test_multi_element_max_seqlen_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 2, 4], extra={"max_seqlen": torch.tensor([2, 2])})
        with self.assertRaisesRegex(ValueError, "max_seqlen must be a scalar, got 2 values"):
            _ = dataset([sample])[0]

    def test_uint64_max_seqlen_overflow_is_rejected(self) -> None:
        beyond = torch.iinfo(torch.int64).max + 1
        overflow = torch.tensor([beyond], dtype=torch.uint64)
        sample = packed_sample([1, 2, 3, 4], [0, 2, 4], extra={"max_seqlen": overflow})
        with self.assertRaisesRegex(ValueError, "above int64 max"):
            _ = dataset([sample])[0]


class TestIntegerDtypes(unittest.TestCase):
    """Verify unsigned id fields are widened safely instead of probing unsupported ordering."""

    def test_unsigned_tokens_are_accepted(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = sample["tokens"].to(torch.uint16)
        batch = dataset([sample], validate=False)[0]
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3, 4]])

    def test_unsigned_boundaries_are_accepted(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["cu_seqlens"] = sample["cu_seqlens"].to(torch.uint32)
        sample["cu_seqlens_padded"] = sample["cu_seqlens_padded"].to(torch.uint32)
        batch = dataset([sample], validate=False)[0]
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 4])

    def test_unsigned_out_of_vocabulary_value_is_rejected_after_widening(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = torch.tensor([1, 2, 99, 4], dtype=torch.uint32)
        with self.assertRaisesRegex(ValueError, "outside"):
            _ = dataset([sample], validate=False)[0]

    def test_uint64_above_int64_max_is_rejected_instead_of_wrapping(self) -> None:
        beyond = torch.iinfo(torch.int64).max + 1
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = torch.tensor([1, 2, beyond, 4], dtype=torch.uint64)
        with self.assertRaisesRegex(ValueError, "above int64 max"):
            _ = dataset([sample], validate=False)[0]

    def test_uint64_at_int64_max_is_rejected_by_the_range_check(self) -> None:
        at_max = torch.iinfo(torch.int64).max
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = torch.tensor([1, 2, at_max, 4], dtype=torch.uint64)
        with self.assertRaisesRegex(ValueError, "outside"):
            _ = dataset([sample], validate=False)[0]

    def test_meta_tensor_is_rejected_by_the_cpu_contract(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["tokens"] = torch.empty(4, dtype=torch.int64, device="meta")
        with self.assertRaisesRegex(ValueError, "meta tensor"):
            _ = dataset([sample])[0]


class TestPositionIds(unittest.TestCase):
    """Verify raw position ids must restart in every document."""

    def test_per_document_positions_are_accepted(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])])[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 6))

    def test_single_document_positions_match_the_global_arange(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4])])[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 4))

    def test_global_arange_over_several_documents_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])
        sample["position_ids"] = torch.arange(6, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "must restart at 0 in every document"):
            _ = dataset([sample])[0]

    def test_position_length_mismatch_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        sample["position_ids"] = torch.tensor([0, 1, 2], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "position_ids length"):
            _ = dataset([sample])[0]

    def test_missing_position_ids_is_allowed(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4])
        del sample["position_ids"]
        batch = dataset([sample])[0]
        self.assertEqual(tuple(batch["input_ids"].shape), (1, 4))


class TestVocabularyBoundaries(unittest.TestCase):
    """Verify out-of-vocabulary ids fail loudly instead of being rewritten."""

    def test_token_at_vocabulary_size_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "1 token ids outside"):
            _ = dataset([packed_sample([1, 2, 16, 4], [0, 4])])[0]

    def test_negative_token_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "negative token ids"):
            _ = dataset([packed_sample([1, -2, 3, 4], [0, 4])])[0]

    def test_label_outside_vocabulary_is_rejected(self) -> None:
        # ``validate=False`` isolates the range check: the shift check runs first and a label
        # id is derived from the following token, so an in-range token stream cannot produce
        # an out-of-range label that is also shift-consistent.
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[2, 3, 17, IGNORE_INDEX])
        with self.assertRaisesRegex(ValueError, "1 label ids outside"):
            _ = dataset([sample], validate=False)[0]

    def test_negative_label_is_rejected(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[2, 3, -5, IGNORE_INDEX])
        with self.assertRaisesRegex(ValueError, "negative label ids"):
            _ = dataset([sample], validate=False)[0]

    def test_non_strict_oov_mode_is_rejected_at_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "never rewrites out-of-vocabulary ids"):
            dataset([], reject_oov=False)

    def test_negative_pad_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "pad_id must be inside"):
            dataset([], pad_id=-1)

    def test_zero_vocabulary_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "vocab_size must be a positive integer"):
            dataset([], vocab_size=0)


class TestRealQueryLength(unittest.TestCase):
    """Verify the raw physical length is reported independently of the loss mask."""

    def test_real_length_equals_the_raw_row_count(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])])[0]
        self.assertEqual(int(batch["real_query_length"]), 6)

    def test_real_length_is_not_the_loss_mask_sum(self) -> None:
        # Two real rows are loss-masked but still attend, so they stay in the query length;
        # using loss_mask.sum() here would under-report the attention rows.
        mask = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6], mask)])[0]
        self.assertEqual(int(batch["loss_mask"].sum()), 3)
        self.assertEqual(int(batch["real_query_length"]), 6)

    def test_loss_masked_rows_inside_the_prefix_stay_real(self) -> None:
        # The trailing label is the ignored sentinel, so its mask is zero as well; rows 0 and 1
        # are real but unsupervised. All four rows still belong to the query prefix.
        mask = [0.0, 0.0, 1.0, 0.0]
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4], mask)])[0]
        self.assertEqual(int(batch["loss_mask"].sum()), 1)
        self.assertEqual(int(batch["real_query_length"]), 4)

    def test_real_length_excludes_the_appended_padding(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])], pad_to_length=8)[0]
        self.assertEqual(int(batch["input_ids"].shape[1]), 8)
        self.assertEqual(int(batch["real_query_length"]), 6)
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 3, 6, 8])

    def test_real_length_is_present_without_the_loss_mask(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4])], keep_loss_mask=False)[0]
        self.assertNotIn("loss_mask", batch)
        self.assertEqual(int(batch["real_query_length"]), 4)

    def test_real_length_is_a_scalar_int64_even_for_a_four_row_pack(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 2, 4])])[0]
        real = batch["real_query_length"]
        self.assertTrue(isinstance(real, torch.Tensor))
        self.assertEqual(real.ndim, 0)
        self.assertEqual(real.dtype, torch.int64)
        self.assertEqual(int(real), 4)


class TestPadding(unittest.TestCase):
    """Verify padding closes the boundary vector and never becomes supervision."""

    def test_padding_becomes_an_independent_trailing_segment(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5, 6], [0, 3, 6])], pad_to_length=8)[0]
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 3, 6, 8])
        self.assertEqual(batch["labels"][0, 6:].tolist(), [IGNORE_INDEX, IGNORE_INDEX])
        self.assertEqual(batch["loss_mask"][0, 6:].tolist(), [0, 0])
        self.assertEqual(batch["input_ids"][0, 6:].tolist(), [0, 0])

    def test_short_sample_keeps_true_length_without_pad_option(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4])])[0]
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 4])

    def test_align_to_rounds_the_physical_length(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4, 5], [0, 5])], align_to=4)[0]
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 5, 8])
        self.assertEqual(int(batch["input_ids"].shape[1]), 8)

    def test_sample_longer_than_pad_to_length_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds pad_to_length"):
            _ = dataset([packed_sample([1, 2, 3, 4], [0, 4])], pad_to_length=3)[0]

    def test_loss_mask_can_be_omitted_from_the_output(self) -> None:
        batch = dataset([packed_sample([1, 2, 3, 4], [0, 4])], keep_loss_mask=False)[0]
        self.assertNotIn("loss_mask", batch)

    def test_validation_can_be_disabled_but_ranges_still_apply(self) -> None:
        sample = packed_sample([1, 2, 3, 4], [0, 4], labels=[1, 2, 3, 4])
        batch = dataset([sample], validate=False)[0]
        self.assertEqual(batch["labels"].tolist(), [[1, 2, 3, 4]])
        with self.assertRaisesRegex(ValueError, "outside"):
            _ = dataset([packed_sample([1, 2, 99, 4], [0, 4])], validate=False)[0]


if __name__ == "__main__":
    unittest.main()
