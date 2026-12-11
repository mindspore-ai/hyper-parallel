# Copyright 2026 X-Square-Robot
# Copyright 2026 Huawei Technologies Co., Ltd (modifications)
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
# Derived from X-Square-Robot/wall-wm: wall_wm/model/vga/data_utils.py
# Modified by Huawei Technologies Co., Ltd. for HyperParallel integration.
# See ../NOTICE.txt and ../THIRD_PARTY_NOTICES.txt for provenance and third-party terms.
"""Tensor preprocessing and prompt construction for WALL-WM."""

import torch


def tensor_video_to_vae_input(frames_list, device, dtype=torch.bfloat16):
    """Convert a list of multi-view training tensors directly into the format the VAE expects.

    Args:
        frames_list: List[Tensor], each of shape [B, T, H, W, C],
                     range [0,1] float or [0,255] uint8/float
        device: target device
        dtype: target dtype

    Returns:
        List[Tensor], each of shape [B, C, T, H, W], range [-1,1], on device
    """
    results = []
    for view_tensor in frames_list:
        x = view_tensor.to(device=device, dtype=torch.float32)
        if x.max() <= 1.0:
            x = x * 2.0 - 1.0  # [0,1] → [-1,1]
        else:
            x = x * (2.0 / 255.0) - 1.0  # [0,255] → [-1,1]
        x = x.permute(0, 4, 1, 2, 3).to(dtype=dtype)  # [B,C,T,H,W]
        results.append(x)
    return results


def tensor_frame_to_image_input(frame_tensor, device, dtype=torch.bfloat16):
    """Convert a single- or multi-frame tensor into the format the image encoder expects.

    Args:
        frame_tensor: Tensor of shape [H, W, C] or [B, H, W, C], range [0,1] or [0,255]

    Returns:
        Tensor of shape [1, C, H, W] or [B, C, H, W], range [-1,1]
    """
    x = frame_tensor.to(device=device, dtype=torch.float32)
    if x.max() <= 1.0:
        x = x * 2.0 - 1.0
    else:
        x = x * (2.0 / 255.0) - 1.0
    if x.dim() == 3:
        # [H, W, C] -> [1, C, H, W]
        x = x.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
    else:
        # [B, H, W, C] -> [B, C, H, W]
        x = x.permute(0, 3, 1, 2).to(dtype=dtype)
    return x


def build_prompt_from_data(
    data,
    prompt_template=None,
    prompt_priority_order=None,
):
    """Build a prompt from the data.

    Supports three modes (in priority order):
    1) prompt_priority_order: take the first non-empty field by priority, e.g. ["distribute", "instruction"]
    2) prompt_template: template string with placeholders {instruction}, {subtask_generation}, {distribute}
    3) default: concatenate instruction + subtask_generation + distribute in order

    When batch_size > 1, the string fields in data are collated into lists of strings,
    in which case a list of prompts is returned (one per sample).
    """

    def _get_field(data, key, default=""):
        """Get a field value, returning list/scalar as-is."""
        v = data.get(key, default)
        if v is None:
            return default
        return v

    instruction = _get_field(data, "instruction", "")
    subtask_generation = _get_field(data, "subtask_generation", "")
    distribute = _get_field(data, "distribute", "")

    # Detect batch mode (fields are lists of strings)
    batch_fields = [instruction, subtask_generation, distribute]
    is_batch = any(isinstance(f, list) for f in batch_fields)

    if is_batch:
        # Normalize to lists, broadcasting scalar fields
        def _to_list(v, length):
            if isinstance(v, list):
                return [x or "" for x in v]
            return [v or ""] * length

        batch_size = max(len(f) for f in batch_fields if isinstance(f, list))
        instructions = _to_list(instruction, batch_size)
        subtask_generations = _to_list(subtask_generation, batch_size)
        distributes = _to_list(distribute, batch_size)

        prompts = []
        for i in range(batch_size):
            kwargs_i = {
                "instruction": instructions[i],
                "subtask_generation": subtask_generations[i],
                "distribute": distributes[i],
            }
            prompts.append(
                _build_single_prompt(
                    data,
                    kwargs_i,
                    prompt_template,
                    prompt_priority_order,
                )
            )
        return prompts
    else:
        kwargs_single = {
            "instruction": instruction or "",
            "subtask_generation": subtask_generation or "",
            "distribute": distribute or "",
        }
        return _build_single_prompt(
            data,
            kwargs_single,
            prompt_template,
            prompt_priority_order,
        )


def _build_single_prompt(
    data,
    template_kwargs,
    prompt_template,
    prompt_priority_order,
):
    """Build the prompt string for a single sample."""
    # Priority mode: take the first non-empty field in the given order
    if prompt_priority_order:
        if isinstance(prompt_priority_order, str):
            prompt_priority_order = [
                k.strip() for k in prompt_priority_order.split(",")
            ]
        for key in prompt_priority_order:
            val = template_kwargs.get(key, "")
            if not val:
                raw = data.get(key, "")
                val = raw[0] if isinstance(raw, list) else (raw or "")
            if val:
                return val
        return ""


    if prompt_template:
        return prompt_template.format(**template_kwargs)

    # Default: concatenate in order
    out = ""
    if template_kwargs["instruction"]:
        out += template_kwargs["instruction"]
    if template_kwargs["subtask_generation"]:
        out += template_kwargs["subtask_generation"]
    if template_kwargs["distribute"]:
        out += template_kwargs["distribute"]
    return out
