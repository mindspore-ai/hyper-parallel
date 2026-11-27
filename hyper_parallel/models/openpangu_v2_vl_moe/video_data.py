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
"""Local video decoding and deterministic data for the small random-model recipe.

The word tokenizer and normalization here belong to this functional example;
they do not implement the released model's pretrained processor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from hyper_parallel.data.omni.omni_transform import OmniDataTransform, build_labels_from_supervised_start


class SmallVideoProcessor:
    """Encode local RGB videos using the model's temporal and spatial patch order."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Build a local word tokenizer and retain the inline vision dimensions."""
        self.config = config
        vocab_size = config["text_config"]["vocab_size"]
        words = ["<pad>", "<unk>", "<bos>", "<eos>", "Describe", "the", "video",
                 "A", "colored", "square", "moves", "across", "frames"]
        vocabulary = {word: index for index, word in enumerate(words)}
        for index in range(len(words), vocab_size):
            vocabulary[f"<unused_{index}>"] = index
        backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                                unk_token="<unk>", bos_token="<bos>", eos_token="<eos>")
        self.chat_template = None
        self.name_or_path = "openpangu-small-video-v1"

    def encode_video(self, path: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode a local video and return flattened patches plus one THW grid."""
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        # OpenCV installs native bindings dynamically; its Python stubs omit these members.
        capture = cv2.VideoCapture(path)  # pylint: disable=no-member
        frames = []
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # pylint: disable=no-member
        finally:
            capture.release()
        if not frames:
            raise ValueError(f"Video contains no decodable frames: {path}")
        vision = self.config["vision_config"]
        patch = vision["patch_size"]
        temporal = vision["temporal_patch_size"]
        merge = vision["spatial_merge_size"]
        while len(frames) % temporal:
            frames.append(frames[-1])
        pixels = torch.from_numpy(np.stack(frames)).float().permute(0, 3, 1, 2) / 127.5 - 1.0
        count, channels, height, width = pixels.shape
        if height % (patch * merge) or width % (patch * merge):
            raise ValueError("Video height and width must be divisible by patch_size * spatial_merge_size")
        grid_t, grid_h, grid_w = count // temporal, height // patch, width // patch
        patches = pixels.reshape(grid_t, temporal, channels, grid_h // merge, merge, patch,
                                 grid_w // merge, merge, patch)
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(-1, channels * temporal * patch * patch)
        return patches, torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)


def build_small_video_processor(config: dict[str, Any], **kwargs: Any) -> SmallVideoProcessor:
    """Construct the local processor selected by dataset.model_assets."""
    del kwargs
    return SmallVideoProcessor(config)


class SmallVideoTransform(OmniDataTransform):
    """Encode one video conversation with unshifted, assistant-only labels."""

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Keep video feature rows aligned with their text placeholders."""
        messages = self.prepare_messages(sample)
        videos = [block["video"] for message in messages if isinstance(message["content"], list)
                  for block in message["content"] if block.get("type") == "video"]
        if len(videos) != 1:
            raise ValueError("The small-video recipe requires exactly one video per conversation")
        pixels, grid = self.processor.encode_video(videos[0])
        config = self.processor.config
        merge = config["vision_config"]["spatial_merge_size"]
        video_tokens = int(grid.prod()) // (merge * merge)
        tokenizer = self.processor.tokenizer
        prompt = tokenizer.encode("Describe the video", add_special_tokens=False)
        answer_text = messages[-1]["content"]
        if isinstance(answer_text, list):
            answer_text = " ".join(block["text"] for block in answer_text if block.get("type") == "text")
        answer = tokenizer.encode(answer_text, add_special_tokens=False)
        prefix = [tokenizer.bos_token_id, *prompt, config["vision_start_token_id"],
                  *([config["video_token_id"]] * video_tokens), config["vision_end_token_id"]]
        tokens = [*prefix, *answer, tokenizer.eos_token_id]
        if len(tokens) > self.max_seq_len:
            raise ValueError(f"Encoded video/text length {len(tokens)} exceeds max_seq_len={self.max_seq_len}")
        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = build_labels_from_supervised_start(input_ids, len(prefix))
        padding = self.max_seq_len - len(tokens)
        return {
            "input_ids": torch.nn.functional.pad(input_ids, (0, padding), value=tokenizer.pad_token_id),
            "labels": torch.nn.functional.pad(labels, (0, padding), value=-100),
            "attention_mask": torch.tensor([1] * len(tokens) + [0] * padding, dtype=torch.long),
            "pixel_values_videos": pixels,
            "video_grid_thw": grid,
        }


def prepare_small_video_data(output_dir: str, num_samples: int = 12) -> str:
    """Write deterministic MP4 clips and conversation records without downloading assets."""
    directory = Path(output_dir).resolve()
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(num_samples):
        path = directory / f"video_{index:03d}.mp4"
        # The capture/writer API is provided by OpenCV's dynamic native extension.
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (8, 8))  # pylint: disable=no-member
        if not writer.isOpened():
            raise RuntimeError("OpenCV cannot create MP4 files with the mp4v codec")
        try:
            for step in range(4):
                frame = np.zeros((8, 8, 3), dtype=np.uint8)
                frame[..., index % 3] = 32
                frame[2:6, step:step + 3] = (40 + index * 8, 100 + step * 20, 200)
                writer.write(frame)
        finally:
            writer.release()
        records.append({"messages": [
            {"role": "user", "content": [{"type": "video", "video": str(path)},
                                          {"type": "text", "text": "Describe the video"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "A colored square moves across frames"}]},
        ]})
    manifest = directory / "conversations.json"
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return str(manifest)


def main() -> None:
    """Generate the explicitly selected local smoke dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=12)
    arguments = parser.parse_args()
    prepare_small_video_data(arguments.output_dir, arguments.num_samples)


if __name__ == "__main__":
    main()
