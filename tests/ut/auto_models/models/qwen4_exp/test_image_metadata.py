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
"""Unit tests for global decoder image spans used by Encoder Parallel."""

import unittest

import torch

from hyper_parallel.models.qwen4_exp.components.image_metadata import derive_image_token_starts
from tests.common.mark_utils import arg_mark

IMAGE_TOKEN_ID = 154854
MERGE = 2


def _batch(input_ids, grid):
    """Build the minimal packed batch the helper inspects."""
    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "pixel_values": torch.zeros(1, 4),
        "image_grid_thw": torch.tensor(grid, dtype=torch.long),
    }


class TestDeriveImageTokenStarts(unittest.TestCase):
    """Cover opt-in gating and packed-run validation."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_not_opted_in_returns_none(self):
        """Without image_token_id the trunk batch must stay untouched.

        Feature: Opt-in gating.
        Description: Call the helper with an empty data config.
        Expectation: No field is derived.
        """
        batch = _batch([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2], [[1, 2, 2]])
        self.assertIsNone(derive_image_token_starts(batch, {}))
        self.assertIsNone(derive_image_token_starts(batch, None))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_existing_field_is_respected(self):
        """A batch that already carries starts keeps its own values.

        Feature: Data-side passthrough.
        Description: Provide image_token_starts and image_token_id.
        Expectation: The helper does not overwrite the existing tensor.
        """
        batch = _batch([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2], [[1, 2, 2]])
        batch["image_token_starts"] = torch.tensor([7])
        self.assertIsNone(derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID}))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_text_only_batch_returns_none(self):
        """A text-only batch has no image metadata to describe.

        Feature: Text-only batches.
        Description: Omit pixel_values and image_grid_thw.
        Expectation: No field is derived.
        """
        batch = {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}
        self.assertIsNone(derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID}))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_single_image_start(self):
        """One image run records its first decoder position.

        Feature: Single image span.
        Description: Pack one 4-token image after a prefix token.
        Expectation: The start equals the prefix length.
        """
        batch = _batch([5, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7], [[1, 4, 4]])
        starts = derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID})
        self.assertIsNotNone(starts)
        self.assertEqual(starts.tolist(), [2])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_multiple_images_keep_payload_order(self):
        """Two images produce starts in payload order.

        Feature: Multiple image spans.
        Description: Pack a 4-token and an 8-token image.
        Expectation: Starts and lengths match each grid row.
        """
        ids = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2]
        ids += [IMAGE_TOKEN_ID] * 8 + [3]
        batch = _batch(ids, [[1, 4, 4], [1, 4, 8]])
        starts = derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID})
        self.assertIsNotNone(starts)
        self.assertEqual(starts.tolist(), [1, 6])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_merge_size_override(self):
        """A merge size of four shrinks the expected run length.

        Feature: Merge override.
        Description: A 4x4 patch grid merges to one token with merge=4.
        Expectation: The helper accepts the shorter run.
        """
        batch = _batch([1] + [IMAGE_TOKEN_ID] * 1 + [2], [[1, 4, 4]])
        starts = derive_image_token_starts(
            batch, {"image_token_id": IMAGE_TOKEN_ID, "spatial_merge_size": 4},
        )
        self.assertIsNotNone(starts)
        self.assertEqual(starts.tolist(), [1])

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_run_count_mismatch_raises(self):
        """More grid rows than token runs must fail loudly.

        Feature: Count validation.
        Description: Declare two images but pack one run.
        Expectation: A ValueError names the observed counts.
        """
        batch = _batch([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2], [[1, 2, 2], [1, 2, 2]])
        with self.assertRaisesRegex(ValueError, "image token runs do not match"):
            derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID})

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_run_length_mismatch_raises(self):
        """A run shorter than its grid must fail loudly.

        Feature: Length validation.
        Description: Pack three tokens for a 4x4 grid.
        Expectation: A ValueError names the item and lengths.
        """
        batch = _batch([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2], [[1, 4, 4]])
        with self.assertRaisesRegex(ValueError, "run length does not match"):
            derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID})

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="onecard",
              essential_mark="essential")
    def test_multi_row_batch_rejected(self):
        """Encoder Parallel reconstructs one packed row only.

        Feature: Batch-shape guard.
        Description: Pass a two-row batch with images.
        Expectation: NotImplementedError points at micro_batch_size.
        """
        batch = {
            "input_ids": torch.tensor([[IMAGE_TOKEN_ID] * 4, [IMAGE_TOKEN_ID] * 4], dtype=torch.long),
            "pixel_values": torch.zeros(1, 4),
            "image_grid_thw": torch.tensor([[1, 4, 4], [1, 4, 4]], dtype=torch.long),
        }
        with self.assertRaisesRegex(NotImplementedError, "micro_batch_size"):
            derive_image_token_starts(batch, {"image_token_id": IMAGE_TOKEN_ID})


if __name__ == "__main__":
    unittest.main()
