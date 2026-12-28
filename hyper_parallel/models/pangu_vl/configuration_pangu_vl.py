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
"""200BVL_A5 16K architecture and a small all-role configuration."""

from typing import Any

from transformers import PretrainedConfig


class PanguVLConfig(PretrainedConfig):
    """One-based attention and post-norm layers, zero-based dense and Engram indices."""

    model_type = "pangu_vl"
    vocab_size: int = 151552
    hidden_size: int = 3584
    num_hidden_layers: int = 41
    max_position_embeddings: int = 16384
    num_attention_heads: int = 64
    q_lora_rank: int = 1280
    kv_lora_rank: int = 512
    nope_dim: int = 192
    rope_sections: tuple = (12, 10, 10)
    value_dim: int = 256
    intermediate_size: int = 16128
    dense_indices: tuple = (0, 1, 2, 40)
    post_norm_layers: tuple = (1, 4, 12, 20, 24, 32)
    swa_layers: tuple = (1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23,
                         25, 27, 29, 31, 33, 35, 37, 39, 41)
    windows: tuple = (511,) * 16 + (127,) * 11
    cla_pairs: tuple = ((9, 5), (17, 13), (24, 21), (26, 21), (28, 21), (30, 21),
                        (32, 21), (34, 21), (36, 21), (38, 21), (40, 21))
    local_window: int = 127
    num_experts: int = 256
    megakernel: bool = False
    fix_router: bool = False
    use_sink_fa: bool = False
    query_chunk_size: int = 0
    recompute_blocks: bool = False
    top_k: int = 8
    expert_size: int = 1792
    engram_indices: tuple = (1, 15)
    bucket_size: int = 10401119
    ngram_heads: int = 8
    head_width: int = 160
    vision_layers: int = 24
    vision_width: int = 1024
    vision_heads: int = 16
    vision_sections: tuple = (8, 12, 12)
    patch_size: int = 14
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        """Validate dependencies before allocating tables or experts."""
        super().__post_init__(**kwargs)
        self.architectures = ["PanguVLForConditionalGeneration"]
        if self.query_chunk_size < 0:
            raise ValueError("query_chunk_size must be nonnegative")
        if self.bucket_size < 2 or self.ngram_heads < 1 or self.head_width < 1:
            raise ValueError("Invalid Engram table dimensions")
        if len(self.rope_sections) != 3 or min(self.rope_sections) < 1 or len(self.vision_sections) != 3:
            raise ValueError("Rotary sections must define three axes")
        if any(not 0 <= index < self.num_hidden_layers - 1 for index in self.engram_indices):
            raise ValueError("Engram indices must be in the backbone")
        if any(not 1 <= i <= self.num_hidden_layers for i in (*self.swa_layers, *self.post_norm_layers)):
            raise ValueError("Invalid one-based layer number")
        windows = dict(zip(self.swa_layers, self.windows, strict=True))
        sources = dict(self.cla_pairs)
        if len(windows) != len(self.swa_layers) or len(sources) != len(self.cla_pairs):
            raise ValueError("Duplicate attention layer")
        if any(not 1 <= src < dst <= self.num_hidden_layers or src in sources or src in windows or dst in windows
               for dst, src in self.cla_pairs):
            raise ValueError("CLA must reference an earlier full attention layer")
        if not 1 <= self.top_k <= self.num_experts or (
                self.vision_width != 2 * sum(self.vision_sections) * self.vision_heads):
            raise ValueError("Invalid router or vision head dimensions")
        if self.num_hidden_layers - 1 not in self.dense_indices or self.num_hidden_layers < 2:
            raise ValueError("The last layer must be a dense MTP layer")

    @classmethod
    def tiny(cls) -> "PanguVLConfig":
        """Keep all branch types while reducing depth, width and table sizes."""
        return cls(vocab_size=64, hidden_size=32, num_hidden_layers=5, num_attention_heads=2,
                   q_lora_rank=16, kv_lora_rank=8, nope_dim=8, rope_sections=(2, 1, 1), value_dim=16,
                   intermediate_size=64, dense_indices=(0, 4), post_norm_layers=(1, 3), swa_layers=(1, 5),
                   windows=(3, 1), cla_pairs=((3, 2), (4, 2)), local_window=1, num_experts=4, top_k=2,
                   expert_size=16, engram_indices=(1, 3), bucket_size=37, ngram_heads=2, head_width=4,
                   vision_layers=2, vision_width=32, vision_heads=2, vision_sections=(2, 3, 3), patch_size=2)

    @classmethod
    def aligned(cls) -> "PanguVLConfig":
        """Retain tiny layer roles with 64-aligned projections for FP8 training."""
        config = cls.tiny()
        config.hidden_size = config.q_lora_rank = config.expert_size = 128
        config.kv_lora_rank = config.nope_dim = config.value_dim = 64
        config.rope_sections = (12, 10, 10)
        config.intermediate_size = 256
        return config

    @classmethod
    def reduced_depth(cls) -> "PanguVLConfig":
        """Keep language layers 1, 4 and 41 (dense, routed and MTP) and the full vision tower."""
        return cls(num_hidden_layers=3, dense_indices=(0, 2), post_norm_layers=(1, 2),
                   swa_layers=(1, 2, 3), windows=(511, 511, 127), cla_pairs=(),
                   engram_indices=(), query_chunk_size=256)

    @classmethod
    def reduced_width(cls) -> "PanguVLConfig":
        """Retain all language and visual layer roles, full expert counts and attention windows."""
        return cls(vocab_size=256, hidden_size=128, num_attention_heads=2, q_lora_rank=128,
                   kv_lora_rank=64, nope_dim=64, value_dim=64, intermediate_size=256,
                   expert_size=128, bucket_size=37, ngram_heads=2, head_width=4, vision_width=32,
                   vision_heads=2, vision_sections=(2, 3, 3), query_chunk_size=512)

    @classmethod
    def ten_layers(cls, *, small_table: bool = False) -> "PanguVLConfig":
        """Keep layers 1–9 and MTP 41, with eight local experts at EP8."""
        overrides = {"bucket_size": 4093} if small_table else {}
        return cls(num_hidden_layers=10, dense_indices=(0, 1, 2, 9), post_norm_layers=(1, 4),
                   swa_layers=(1, 2, 3, 4, 6, 7, 8, 10), windows=(511,) * 7 + (127,),
                   cla_pairs=((9, 5),), engram_indices=(1,), num_experts=64, top_k=2,
                   query_chunk_size=128, recompute_blocks=True, **overrides)

    @classmethod
    def eight_layers(cls, narrow: bool = False, *, compact: bool = False) -> "PanguVLConfig":
        """Select original layers 1–6, 9 and 41; remap CLA 9→5 and keep the first memory."""
        if narrow and compact:
            raise ValueError("Compact experts and Engram require the wide model")
        config = cls.reduced_width() if narrow else cls()
        if compact:
            # Scale both the hash table and its projection without changing hash IDs.
            config.num_experts //= 8
            config.top_k = 8
            config.head_width //= 8
        config.num_hidden_layers = 8
        config.dense_indices = (0, 1, 2, 7)
        config.post_norm_layers = (1, 4)
        config.swa_layers = (1, 2, 3, 4, 6, 8)
        config.windows = (511,) * 5 + (127,)
        config.cla_pairs = ((7, 5),)
        config.engram_indices = (1,)
        config.bucket_size = 37 if narrow else 4093
        config.query_chunk_size = 256 if narrow else 128
        config.recompute_blocks = not narrow
        return config
