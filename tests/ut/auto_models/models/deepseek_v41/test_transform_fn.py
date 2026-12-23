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
"""Tests for DeepSeek-V4.1 multimodal sequence alignment."""

import unittest
from types import SimpleNamespace

import torch

from hyper_parallel.data.batching.build_collate_fn import build_omni_collate_fn
from hyper_parallel.models.deepseek_v41.data.processor import (
    DeepseekV41PretrainTransform,
    DeepseekV41Processor,
    build_deepseek_v41_omni_transform,
)
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import (
    build_parameter_sharding_rules,
)


class TestDeepseekV41OmniTransform(unittest.TestCase):
    """Validate topology-neutral packed sequence alignment."""

    @staticmethod
    def _processor() -> DeepseekV41Processor:
        """Build the smallest processor contract needed by the transform."""
        return DeepseekV41Processor(
            tokenizer=SimpleNamespace(eos_token_id=2),
            vision_n_layers=0,
            vision_patch_size=14,
            vision_max_wh_ratio=None,
            vision_min_pixels=1,
            vision_downsample_ratio=1,
            vision_max_n_token=1,
            image_token_id=3,
        )

    def test_builder_retains_cross_topology_alignment(self) -> None:
        """Keep the configured packing alignment in the resolved transform."""
        transform = build_deepseek_v41_omni_transform(
            processor=self._processor(),
            training_mode="pretrain",
            max_seq_len=16,
            sample_alignment_size=4,
        )

        self.assertEqual(transform.sample_alignment_size, 4)
        self.assertEqual(transform.max_seq_len, 16)

    def test_alignment_preserves_real_eos_and_ignored_prompt(self) -> None:
        """Preserve previous validity through both sample and row padding."""
        processor = self._processor()
        transform = build_deepseek_v41_omni_transform(
            processor=processor, training_mode="pretrain", max_seq_len=16, sample_alignment_size=8,
        )
        for existing in (None, [True, True, True, False, True]):
            sample = {"input_ids": torch.tensor([3, 4, 5, 6, 2]), "labels": torch.tensor([-100, -100, 5, 6, -100]),
                      "token_types": torch.full((5,), -1)}
            if existing is not None:
                sample["token_valid_mask"] = torch.tensor(existing)
            aligned = transform._align_sample(sample)
            batch = build_omni_collate_fn(max_seq_len=12, emit_token_valid_mask=True)([aligned])
            expected = (existing or [True] * 5) + [False] * 7
            self.assertEqual(batch["token_valid_mask"].tolist(), [expected])
            self.assertEqual(batch["input_ids"][0, 4:8].tolist(), [2] * 4)

    def test_constructor_rejects_non_positive_alignment(self) -> None:
        """Reject values that violate the positive packing alignment contract."""
        for sample_alignment_size in (0, -2):
            with self.subTest(sample_alignment_size=sample_alignment_size):
                with self.assertRaisesRegex(ValueError, "sample_alignment_size must be a positive integer"):
                    DeepseekV41PretrainTransform(
                        self._processor(),
                        max_seq_len=16,
                        sample_alignment_size=sample_alignment_size,
                    )

    def test_sharding_policy_keeps_aligner_replicated(self) -> None:
        """Keep both visual aligner linears out of CP attention inference."""
        rules = build_parameter_sharding_rules()
        matching_roles = [
            role
            for patterns, role in rules
            if isinstance(patterns, list)
            and {"aligner.w1", "aligner.w2"}.issubset(patterns)
        ]

        self.assertEqual(len(matching_roles), 1)
        self.assertEqual(matching_roles[0].name, "REPLICATED")


if __name__ == "__main__":
    unittest.main()
