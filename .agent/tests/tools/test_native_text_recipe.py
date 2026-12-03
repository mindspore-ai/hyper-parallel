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
"""Portable recipe delegation, row boundaries and memoization ownership."""
import unittest
from unittest.mock import patch
import torch
from hf_text_bringup import native_llama
from hf_text_bringup.cached_plaintext import CachedPlaintextTransform
from hf_text_bringup.row_collator import build_row_collator
from tests.common.mark_utils import arg_mark


class _PlaintextFixture:
    max_seq_len = 4
    tokenizer = None
    text_keys = "text"

    def __init__(self):
        self.calls = 0

    def __call__(self, sample):
        self.calls += 1
        return [{"input_ids": torch.arange(4), "labels": torch.arange(4)}]

    def is_valid_sample(self, sample: dict) -> bool:
        """Is valid sample.

        Args:
            sample: Native plaintext sample supplied by the data pipeline."""
        return bool(sample["text"])


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestNativeTextRecipe(unittest.TestCase):
    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_cached_samples_are_independent_and_bounded(self):
        """Feature: native text recipe.
        Description: Cached samples are independent and bounded.
        Expectation: Cached samples retain independent tensors and bounded reuse."""
        reference = _PlaintextFixture()
        transform = CachedPlaintextTransform(reference, capacity=1)
        first = transform({"text": "same"})
        first[0]["labels"].zero_()
        second = transform({"text": "same"})
        torch.testing.assert_close(second[0]["labels"], torch.arange(4), rtol=0, atol=0)
        self.assertEqual(reference.calls, 1)
        transform({"text": "different"})
        transform({"text": "same"})
        self.assertEqual(reference.calls, 3)
        self.assertFalse(transform.is_valid_sample({"text": ""}))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_row_boundaries_and_incomplete_batch(self):
        """Feature: native text recipe.
        Description: Row boundaries and incomplete batch.
        Expectation: The declared model/data contract and failure checks hold."""
        collate = build_row_collator(micro_batch_size=2, sequence_length=4)
        sample = {"input_ids": torch.arange(4), "labels": torch.arange(4)}
        result = collate([sample, sample])
        self.assertEqual(tuple(result["input_ids"].shape), (2, 4))
        torch.testing.assert_close(result["cu_seq_lens"], torch.tensor([0, 4, 8], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "complete microbatch"):
            collate([sample])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_builder_keeps_storage_options_out_of_generic_options(self):
        """Feature: native text recipe.
        Description: Builder keeps storage options out of generic options.
        Expectation: The declared model/data contract and failure checks hold."""
        model = object()
        with patch.object(native_llama, "build_hf_causal_lm", return_value=model) as build:
            with patch.object(native_llama, "configure_native_training", return_value=model) as configure:
                actual = native_llama.build_model("local-model", save_attention_layers=2, load_pretrained=True)
        self.assertIs(actual, model)
        build.assert_called_once_with("local-model", load_pretrained=True)
        configure.assert_called_once_with(
            model, attention_cache_regions=2, rematerialize_up=True, rotary_layout=True, retain_up_layers=0
        )
