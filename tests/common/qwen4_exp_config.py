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
"""Shared Qwen4 Exp configuration for unit and distributed tests."""

from copy import deepcopy

from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

_SETTINGS = {
    "architectures": ["Qwen4ExpForConditionalGeneration"],
    "image_token_id": 500,
    "language_model_only": False,
    "model_type": "qwen4_exp",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 511,
        "dtype": "bfloat16",
        "eos_token_id": 511,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 8,
        "head_dim": 64,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 64,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 32,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "indexed_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 6,
        "linear_value_head_dim": 16,
        "make_ngram_vocab_size_divisible_by": 128,
        "mamba_ssm_dtype": "float32",
        "max_position_embeddings": 262144,
        "model_type": "qwen4_exp_text",
        "moe_intermediate_size": 32,
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "ngram_vocab_size_base": 127,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts": 16,
        "num_experts_per_tok": 10,
        "num_hidden_layers": 3,
        "num_key_value_heads": 2,
        "number_of_conv_states": 3,
        "output_gate_type": "sigmoid",
        "output_router_logits": False,
        "pad_token_id": None,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 64,
        "ple_layer_ids": [
            2
        ],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [
                3,
                3,
                2
            ],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default"
        },
        "router_aux_loss_coef": 0.001,
        "seed": 1234,
        "shared_expert_intermediate_size": 32,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "use_cache": False,
        "vocab_size": 512
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.24.1",
    "video_token_id": 501,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 1,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 64,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 128,
        "model_type": "qwen4_exp_vision",
        "num_heads": 4,
        "num_position_embeddings": 2304,
        "out_hidden_size": 64,
        "patch_size": 16,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "rope_type": "axial"
        },
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
    },
    "vision_end_token_id": 503,
    "vision_start_token_id": 502
}


def tiny_config() -> Qwen4ExpConfig:
    """Exercise all decoder and vision branches without external checkpoint files."""
    config = Qwen4ExpConfig.from_dict(deepcopy(_SETTINGS))
    config.text_config.dtype = config.vision_config.dtype = "float32"
    config.update({"_attn_implementation": "sdpa", "_experts_implementation": "eager"})
    return config
