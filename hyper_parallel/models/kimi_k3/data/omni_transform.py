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
"""Prepare K3 image spans in the same token coordinates as packed supervision."""

from typing import Any

import torch

from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.omni import AutoProcessorTransform
from hyper_parallel.data.omni.omni_transform import build_labels_from_supervised_start
from hyper_parallel.data.online.format import convert_sharegpt_to_messages
from hyper_parallel.models.kimi_k3.data.packed_runtime import align_targets, pooled_image_lengths


class KimiK3OmniTransform(AutoProcessorTransform):
    """Run the source processor and expand its image placeholders before packing."""

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Encode a K3 conversation using source image geometry and aligned labels."""
        if self.sample_format == "sharegpt":
            messages = convert_sharegpt_to_messages(sample)
        else:
            messages = self.prepare_messages(sample)
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("K3 training requires a final assistant message")
        for message in messages:
            content = message.get("content")
            for block in content if isinstance(content, list) else ():
                if block["type"] == "image" and "image" not in block:
                    block["image"] = block.get("url", block.get("path"))

        encoded = self.processor(messages=messages, return_tensors="pt", add_generation_prompt=False)
        ids = encoded["input_ids"].squeeze(0)
        placeholder_id = self.processor.tokenizer.convert_tokens_to_ids("<|media_pad|>")
        if self.training_mode == "sft":
            prompt = self.processor(messages=messages[:-1], return_tensors="pt", add_generation_prompt=True)
            start = self._assistant_prompt_length(messages, ids, prompt["input_ids"].squeeze(0))
        else:
            start = 1
        placeholders = ids.eq(placeholder_id)
        labels = build_labels_from_supervised_start(ids, start, media_mask=placeholders)
        result = {}
        grid = encoded.get("grid_thws")
        if grid is not None:
            merge = self.processor.media_processor.media_proc_cfg["merge_kernel_size"]
            image_tokens = pooled_image_lengths(grid, merge)
            if image_tokens.numel() != int(placeholders.sum()):
                raise ValueError("K3 image geometry does not match the processor's media placeholders")
            repeats = torch.ones_like(ids)
            repeats[placeholders] = image_tokens
            result.update(pixel_values=encoded["pixel_values"], image_grid_thw=grid,
                          image_token_starts=(repeats.cumsum(0) - repeats)[placeholders])
            ids = torch.repeat_interleave(ids, repeats)
            labels = torch.repeat_interleave(labels, repeats)
        if len(ids) > self.max_seq_len:
            raise ValueError("K3 sample exceeds max_seq_len after image expansion")
        shift_labels = align_targets(labels)
        if not shift_labels.ne(IGNORE_INDEX).any():
            raise ValueError("K3 sample has no supervised text tokens")
        # QB counts prompt and image tokens too. Collation pads this per-token field with False.
        result.update(input_ids=ids, labels=labels, shift_labels=shift_labels,
                      token_valid_mask=torch.ones_like(ids, dtype=torch.bool))
        return result
