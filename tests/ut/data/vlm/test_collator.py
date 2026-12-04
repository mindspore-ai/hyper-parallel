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
"""Unit tests for model-neutral Omni collation and forwarding."""

import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import default_collate

from hyper_parallel.data.batching.build_collate_fn import OmniCollator, TextPackingCollator, build_sft_collate_fn
from hyper_parallel.data.batching.build_dataloader import _trainer_model_batch_spec
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.distributed.model_batch import ModelBatchLayout, TensorFieldSpec
from hyper_parallel.data.offline.dataset import SFTFromMRDataset


class TestOmniCollator(unittest.TestCase):
    """Omni collation keeps generic model fields without an allowlist."""

    def test_padding_validity_preserves_real_zero_tokens_and_ignored_prompts(self) -> None:
        """Feature: Actual token validity through text and multimodal packing.
        Description: Mix a real token ID zero, an ignored prompt, and an explicit invalid token.
        Expectation: Only explicit and newly created padding is invalid; masks stay out of model kwargs.
        """
        for collator in (TextPackingCollator(pad_to_length=4), OmniCollator(pad_to_length=4)):
            for explicit_mask in (False, True):
                with self.subTest(collator=type(collator).__name__, explicit_mask=explicit_mask):
                    sample = {"input_ids": torch.tensor([0, 7, 8]), "labels": torch.tensor([-100, 8, 9])}
                    if explicit_mask:
                        sample["token_valid_mask"] = torch.tensor([True, False, True])
                    batch = collator([sample])
                    torch.testing.assert_close(
                        batch["token_valid_mask"], torch.tensor([[True, not explicit_mask, True, False]]),
                    )
                    model_inputs, loss_inputs = OmniParallelBatch._split_model_and_loss_inputs(batch)
                    self.assertNotIn("token_valid_mask", model_inputs)
                    self.assertNotIn("token_valid_mask", loss_inputs)

    def test_builtin_validity_schema_and_legacy_sft_compatibility(self) -> None:
        """Feature: Strict model-parallel batch schemas with optional validity.
        Description: Adapt built-in collators without mutating explicit schemas or guessing custom fields.
        Expectation: Real collation fits its schema; SFT prompts remain valid and legacy batches need no mask.
        """
        sample = {"input_ids": torch.tensor([0, 7, 8]), "labels": torch.tensor([-100, 8, 9]),
                  "cu_seq_lens": torch.tensor([0, 3], dtype=torch.int32)}
        cases = (
            (TextPackingCollator(), {}, TensorFieldSpec((None,), torch.int32)),
            (OmniCollator(), {}, TensorFieldSpec((None,), torch.int32)),
            (build_sft_collate_fn(), {"low_level_dataset": SFTFromMRDataset}, [[0, 3]]),
        )
        for collator, data_config, boundaries in cases:
            with self.subTest(collator=type(collator).__name__):
                declared = {name: TensorFieldSpec((1, None), torch.int64) for name in ("input_ids", "labels")}
                declared["cu_seq_lens"] = boundaries
                schema = _trainer_model_batch_spec(SimpleNamespace(model_batch_spec=declared), collator, data_config)
                self.assertNotIn("token_valid_mask", declared)
                self.assertEqual(schema["token_valid_mask"], TensorFieldSpec((1, None), torch.bool))
                batch = collator([sample])
                ModelBatchLayout(schema).flatten(batch)
                torch.testing.assert_close(batch["token_valid_mask"], torch.ones((1, 3), dtype=torch.bool))
        legacy = {name: sample[name] for name in ("input_ids", "labels")}
        schema = _trainer_model_batch_spec(SimpleNamespace(), default_collate, {})
        self.assertNotIn("token_valid_mask", schema)
        ModelBatchLayout(schema).flatten(default_collate([legacy]))

    def test_collator_stacks_tokens_and_concatenates_modality_values(self):
        """Collate fixed token fields and variable image rows.

        Feature: Generic Omni collation.
        Description: Collate two samples with different image-row counts.
        Expectation: Tokens stack by sample and image rows concatenate in order.
        """
        collator = OmniCollator()

        batch = collator([
            {
                "input_ids": torch.tensor([1, 2]),
                "labels": torch.tensor([-100, 2]),
                "pixel_values": torch.tensor([[1.0, 2.0]]),
            },
            {
                "input_ids": torch.tensor([4, 5]),
                "labels": torch.tensor([-100, 5]),
                "pixel_values": torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
            },
        ])

        torch.testing.assert_close(batch["input_ids"], torch.tensor([[1, 2], [4, 5]]))
        torch.testing.assert_close(
            batch["pixel_values"],
            torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        )

    def test_batch_runtime_forwards_unknown_model_fields(self):
        """Forward model-specific fields without a framework allowlist.

        Feature: Omni model-input forwarding.
        Description: Split one batch containing an unknown modality route.
        Expectation: The route reaches model inputs while loss metadata stays separate.
        """
        model_inputs, loss_inputs = OmniParallelBatch._split_model_and_loss_inputs({
            "input_ids": torch.tensor([[1, 2]]),
            "labels": torch.tensor([[-100, 2]]),
            "loss_mask": torch.tensor([[False, True]]),
            "custom_modality_route": torch.tensor([[3, 4]]),
        })

        self.assertIn("custom_modality_route", model_inputs)
        self.assertNotIn("loss_mask", model_inputs)
        self.assertEqual(set(loss_inputs), {"labels", "loss_mask"})


if __name__ == "__main__":
    unittest.main()
