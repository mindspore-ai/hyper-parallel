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
"""Small DeepSeek attention models for CPU training and distributed checks."""

from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config


def tiny_v41_config() -> DeepseekV4Config:
    """Create a small V4.1 attention configuration."""
    config = DeepseekV4Config(  # pylint: disable=unexpected-keyword-arg
        vocab_size=64,
        hidden_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=16,
        num_experts_per_tok=2,
        n_routed_experts=4,
        n_shared_experts=1,
        max_position_embeddings=128,
        layer_types=["sliding_attention"] * 4,
        mlp_layer_types=["moe"] * 4,
        compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        compress_rope_theta=10000.0,
        sliding_window=8,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=4,
        index_head_dim=8,
        index_topk=2,
        rms_norm_eps=1.0e-6,
        use_cache=False,
        partial_rotary_factor=0.5,
    )
    config.v41_compress_ratios = [0, 0, 2, 2]
    config.v41_kv_source_layer_ids = [2]
    config.v41_index_source_layer_ids = [2]
    config.v41_indexer_loss_coeff = .01
    config.v41_vision_enabled = False
    return config
