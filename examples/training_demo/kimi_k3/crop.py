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
"""Build a small K3 training graph from a trusted local HF source snapshot."""

import os
from typing import Any

import torch
from transformers import AutoConfig, AutoProcessor

from hyper_parallel.models import HyperAutoModelForCausalLM


def build_model(*, moonep: bool = True, fp32_row_parallel: bool = True, **kwargs: Any) -> torch.nn.Module:
    """Keep the released first eight layer roles, vision path, latent experts and vocabulary."""
    config = AutoConfig.from_pretrained(os.environ["K3_SOURCE"], trust_remote_code=True, local_files_only=True)
    text, vision = config.text_config, config.vision_config
    text.num_hidden_layers = 8
    text.hidden_size = vision.text_hidden_size = 256
    text.num_attention_heads = 8
    text.num_key_value_heads = 1
    text.intermediate_size = 512
    text.moe_intermediate_size = text.routed_expert_hidden_size = 128
    text.num_experts = 8
    text.num_experts_per_token = 2
    text.num_expert_group = text.topk_group = 1
    text.q_lora_rank, text.kv_lora_rank = 256, 128
    text.attn_res_block_size = 4
    text.max_position_embeddings = 8192
    text.use_cache = False
    text.moonep = moonep
    config.fp32_row_parallel = fp32_row_parallel
    text.linear_attn_config["num_heads"] = 8
    for kind in ("kda_layers", "full_attn_layers"):
        layers = text.linear_attn_config[kind]
        text.linear_attn_config[kind] = [idx for idx in layers if idx <= text.num_hidden_layers]
    vision.vt_hidden_size = vision.mm_hidden_size = vision.qkv_hidden_size = 64
    vision.vt_intermediate_size = 128
    vision.vt_num_attention_heads = 4
    vision.vt_num_hidden_layers = 2
    vision._attn_implementation = "eager"
    for owner in (config, text):
        for name in ("quantization_config", "quantization_method"):
            vars(owner).pop(name, None)
    return HyperAutoModelForCausalLM.from_config(
        config, torch_dtype="float32", attn_implementation="eager", trust_remote_code=True, **kwargs,
    )


def processor(*, trust_remote_code: bool = True) -> Any:
    """Load local tokenizer and processor assets without fetching model weights."""
    return AutoProcessor.from_pretrained(os.environ["K3_SOURCE"], local_files_only=True,
                                         trust_remote_code=trust_remote_code)


def sample_rows(**_kwargs: Any) -> list[dict[str, torch.Tensor]]:
    """Generate ten global batches of mixed single-frame, three-frame and text-only samples."""
    generator = torch.Generator().manual_seed(99173)
    rows = []
    for index in range(80):
        ids = torch.randint(100, 10000, (63,), generator=generator)
        labels = ids.clone()
        row = {}
        if index % 2 == 0:
            frames = 1 if index % 4 == 0 else 3
            # Each 4x4 patch grid pools to four tokens, independent of the frame count.
            row.update(pixel_values=torch.randn(frames * 16, 3, 14, 14, generator=generator),
                       image_grid_thw=torch.tensor([[frames, 4, 4]]), image_token_starts=torch.tensor([1]))
            ids[1:5] = 163605
            labels[1:5] = -100
        targets = torch.roll(labels, -1)
        targets[30] = targets[-1] = -100
        row.update(input_ids=ids, labels=labels, shift_labels=targets, attention_mask=torch.ones_like(ids),
                   cu_seq_lens=torch.tensor([0, 31, 63], dtype=torch.int32))
        rows.append(row)
    return rows
