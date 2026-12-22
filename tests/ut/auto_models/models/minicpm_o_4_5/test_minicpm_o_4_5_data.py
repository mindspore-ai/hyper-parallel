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
"""CPU contracts for the MiniCPM-o 4.5 chat transform and collator."""

import numpy as np
import pytest
import torch

from hyper_parallel.models.minicpm_o_4_5.data.collate_fn import build_minicpm_o_collate_fn
from hyper_parallel.models.minicpm_o_4_5.data.transform_fn import build_minicpm_o_transform
from tests.common.mark_utils import arg_mark


class _FakeTokenizer:
    """Small tokenizer stand-in exposing the special-token contract."""

    unk_token_id = 0

    def __init__(self) -> None:
        self._ids = {"<|im_start|>": 5, "assistant": 6, "<|im_end|>": 7, "<unk>": 0}

    def convert_tokens_to_ids(self, token):
        return self._ids.get(token, 0)

    def encode(self, text, add_special_tokens=True):
        del add_special_tokens
        if text == "<|im_start|>assistant\n":
            return [5, 6, 8]
        return [10, 3]


class _FakeImageProcessor:
    max_slice_nums = 1
    use_image_id = True


class _FakeProcessor:
    """Processor stand-in returning a fixed assistant-supervised sequence."""

    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.image_processor = _FakeImageProcessor()

    def __call__(self, text, return_tensors="pt", **kwargs):
        del text, kwargs
        ids = torch.tensor([[10, 5, 6, 8, 11, 12, 7, 13]], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
            "pixel_values": [[]],
            "tgt_sizes": [torch.empty((0, 2), dtype=torch.long)],
            "image_bound": [torch.empty((0, 2), dtype=torch.long)],
            "audio_bounds": [torch.empty((0, 2), dtype=torch.long)],
            "audio_feature_lens": [torch.empty((0,), dtype=torch.long)],
        }


class _MultimodalFakeProcessor(_FakeProcessor):
    """Processor stand-in that returns non-empty image/audio fields."""

    def __init__(self) -> None:
        super().__init__()
        self.last_kwargs = {}

    def __call__(self, text, return_tensors="pt", **kwargs):
        self.last_kwargs = {"text": text, "kwargs": kwargs}
        ids = torch.tensor([[10, 5, 6, 8, 11, 12, 7, 13]], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids, dtype=torch.bool),
            "pixel_values": [[torch.zeros(3, 14, 28)]],
            "tgt_sizes": [torch.tensor([[2, 2]])],
            "image_bound": [torch.tensor([[1, 3]])],
            "audio_bounds": [torch.tensor([[4, 6]])],
            "audio_feature_lens": [torch.tensor([50])],
            "audio_features": torch.zeros(1, 8, 50),
        }


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_chat_transform_masks_prompt_and_pads_to_budget() -> None:
    """Only assistant tokens are supervised; token fields pad to max_seq_len."""
    transform = build_minicpm_o_transform(processor=_FakeProcessor(), max_seq_len=16)
    sample = transform.encode_sample({
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
    })
    ids = torch.tensor([10, 5, 6, 8, 11, 12, 7, 13] + [0] * 8)
    assert torch.equal(sample["input_ids"], ids)
    assert sample["input_ids"].shape == (16,)
    assert sample["labels"].shape == (16,)
    assert torch.equal(sample["labels"][:4], torch.full((4,), -100))
    assert torch.equal(sample["labels"][4:8], ids[4:8])
    assert torch.equal(sample["labels"][8:], torch.full((8,), -100))
    assert sample["position_ids"][:8].tolist() == list(range(8))
    assert sample["position_ids"][8:].tolist() == [0] * 8
    assert sample["pixel_values"] == []
    assert sample["tgt_sizes"].shape == (0, 2)
    assert sample["image_bound"].shape == (0, 2)
    assert sample["audio_bounds"].shape == (0, 2)
    assert sample["audio_feature_lens"].shape == (0,)
    assert "audio_features" not in sample


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_collator_keeps_per_sample_media_and_pads_audio_features() -> None:
    """Nested media stay per-sample; ragged audio features pad and concatenate."""
    collator = build_minicpm_o_collate_fn(pad_to_length=True, max_seq_len=8)
    base = {
        "input_ids": torch.tensor([1, 2, 3, 4]),
        "labels": torch.tensor([-100, -100, 3, 4]),
        "attention_mask": torch.ones(4, dtype=torch.long),
        "position_ids": torch.arange(4),
    }
    sample_a = {
        **base,
        "pixel_values": [torch.zeros(3, 14, 28)],
        "tgt_sizes": torch.tensor([[2, 2]]),
        "image_bound": torch.tensor([[1, 3]]),
        "audio_bounds": torch.tensor([[1, 3]]),
        "audio_feature_lens": torch.tensor([50]),
        "audio_features": torch.zeros(1, 8, 50),
    }
    sample_b = {
        **base,
        "pixel_values": [],
        "tgt_sizes": torch.empty((0, 2), dtype=torch.long),
        "image_bound": torch.empty((0, 2), dtype=torch.long),
        "audio_bounds": torch.empty((0, 2), dtype=torch.long),
        "audio_feature_lens": torch.empty((0,), dtype=torch.long),
    }
    batch = collator([sample_a, sample_b])
    assert batch["input_ids"].shape == (2, 8)
    assert batch["labels"].shape == (2, 8)
    assert int((batch["labels"] == -100).sum()) == 12
    assert len(batch["pixel_values"]) == 2
    assert len(batch["pixel_values"][0]) == 1
    assert batch["pixel_values"][1] == []
    assert len(batch["tgt_sizes"]) == 2
    assert batch["tgt_sizes"][0].tolist() == [[2, 2]]
    assert batch["tgt_sizes"][1].shape == (0, 2)
    assert len(batch["image_bound"]) == 2
    assert len(batch["audio_feature_lens"]) == 2
    assert batch["audio_features"].shape == (1, 8, 50)
    # The sample without audio keeps an empty per-sample length entry.
    assert batch["audio_feature_lens"][1].numel() == 0


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_collator_pads_audio_segments_to_the_longest_mel_length() -> None:
    """Different audio lengths share one padded feature tensor."""
    collator = build_minicpm_o_collate_fn(pad_to_length=True, max_seq_len=4)
    sample = {
        "input_ids": torch.tensor([1, 2, 3, 4]),
        "labels": torch.tensor([-100, -100, 3, 4]),
        "attention_mask": torch.ones(4, dtype=torch.long),
        "position_ids": torch.arange(4),
        "pixel_values": [],
        "tgt_sizes": torch.empty((0, 2), dtype=torch.long),
        "image_bound": torch.empty((0, 2), dtype=torch.long),
        "audio_bounds": torch.empty((0, 2), dtype=torch.long),
        "audio_feature_lens": torch.tensor([30]),
        "audio_features": torch.ones(1, 8, 30),
    }
    other = dict(sample, audio_feature_lens=torch.tensor([20]),
                 audio_features=torch.full((1, 8, 20), 2.0))
    batch = collator([sample, other])
    assert batch["audio_features"].shape == (2, 8, 30)
    assert torch.all(batch["audio_features"][1, :, :20] == 2.0)
    assert torch.all(batch["audio_features"][1, :, 20:] == 0.0)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_chat_transform_renders_image_and_audio_into_flat_fields() -> None:
    """Content placeholders bind media and pass the processor the right payload."""
    pytest.importorskip("PIL")
    from PIL import Image  # pylint: disable=import-outside-toplevel
    processor = _MultimodalFakeProcessor()
    transform = build_minicpm_o_transform(processor=processor, max_seq_len=16)
    sample = transform.encode_sample({
        "messages": [
            {"role": "user", "content": "look <image> and hear <audio>"},
            {"role": "assistant", "content": "done"},
        ],
        "images": [Image.new("RGB", (32, 32), (10, 20, 30))],
        "audios": [np.zeros(1600, dtype=np.float32)],
    })
    assert sample["input_ids"].shape == (16,)
    assert len(sample["pixel_values"]) == 1
    assert tuple(sample["pixel_values"][0].shape) == (3, 14, 28)
    assert sample["tgt_sizes"].tolist() == [[2, 2]]
    assert sample["image_bound"].tolist() == [[1, 3]]
    assert sample["audio_bounds"].tolist() == [[4, 6]]
    assert sample["audio_feature_lens"].tolist() == [50]
    assert tuple(sample["audio_features"].shape) == (1, 8, 50)
    assert "system" in processor.last_kwargs["text"]
    assert "<image>" in processor.last_kwargs["text"]
    assert "<audio>" in processor.last_kwargs["text"]
    assert len(processor.last_kwargs["kwargs"]["images"]) == 1
    assert len(processor.last_kwargs["kwargs"]["audios"]) == 1
