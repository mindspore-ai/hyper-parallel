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
"""Small, isolated K3 configs for model and pipeline tests."""
from types import SimpleNamespace

import pytest


@pytest.fixture
def k3_config() -> SimpleNamespace:
    """Use the released field nesting and exercise both mixer and FFN choices."""
    text = SimpleNamespace(
        hidden_act="situ", hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        rms_norm_eps=1e-5, vocab_size=32, pad_token_id=0, initializer_range=0.02,
        attn_res_block_size=2, is_kda_layer=lambda i: i == 0,
        linear_attn_config={"num_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4,
                            "gate_lower_bound": -5.0, "use_full_rank_gate": True},
        mla_use_nope=True, mla_use_output_gate=True, num_attention_heads=2, q_lora_rank=8, kv_lora_rank=4,
        qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8, first_k_dense_replace=1,
        num_experts=4, num_experts_per_token=2, num_shared_experts=1, routed_expert_hidden_size=8,
        latent_moe_use_norm=True, moe_intermediate_size=8, activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0, moe_router_activation_func="sigmoid", moe_renormalize=True,
        routed_scaling_factor=1.0,
    )
    vision = SimpleNamespace(
        vt_hidden_size=16, vt_num_hidden_layers=1, vt_num_attention_heads=2, vt_intermediate_size=32,
        patch_size=2, merge_kernel_size=(2, 2), merge_type="sd2_tpool", pos_emb_type="divided_fixed",
        init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=4, mm_projector_type="patchmergerv2",
        norm_type="rmsnorm", attn_implementation="sdpa", attn_bias=False, linear_bias=False,
        patch_embed_proj_bias=False, mm_hidden_size=16, text_hidden_size=16, projector_ln_eps=1e-5,
    )
    return SimpleNamespace(
        model_type="kimi_k3", architectures=["KimiK3ForConditionalGeneration"], text_config=text,
        vision_config=vision, media_placeholder_token_id=31, pad_token_id=0,
    )
