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
"""Architecture configuration for the OpenPangu text and vision models."""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation

# coding=utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Ignore retired no-op options when loading older checkpoint configurations.
_UNUSED_VISION_CONFIG_FIELDS = (
    "hidden_act", "layer_norm_type", "rope_scaling", "use_norm_pre",
)

_UNUSED_TEXT_CONFIG_FIELDS = (
    "add_dense_bias", "apply_FA_rescale", "attn_elementwise_gate", "attn_groupnorm", "bias_dropout_fusion",
    "dense_warmup_chunk_size", "emb_init_method_std", "enable_routing_replay", "experts_2d",
    "gqa_qkv_clone_for_mem", "kv_reuse_mapping", "layer_types", "mask_compress", "mask_type", "mhc_expand_linear",
    "micro_batch_size", "mla_mm_split", "moe_attn_post_norm_scale", "moe_aux_level", "moe_grouped_gemm",
    "moe_input_jitter_eps", "moe_layer_recompute", "moe_router_pre_softmax", "moe_router_scale",
    "moe_z_loss_coeff", "norm_topk_prob", "normalization", "padded_base_length", "param_sink_of_head_num",
    "param_sink_scalar", "param_sink_with_value", "qk_head_dim", "reset_attention_mask",
    "router_enable_expert_bias", "router_gating_in_fp32", "router_sliding_window", "sliding_window_list",
    "swa_attention_sink", "swa_layers", "use_flash_attn", "use_fused_mome", "use_fused_permute",
    "use_fused_rotary_pos_emb", "use_mhc_ascendc_post", "use_mhc_ascendc_pre", "use_sliding_window",
)


class OpenPanguV2VLVisionConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`OpenPanguVisionTransformerPretrainedModel`].
    It is used to instantiate the vision backbone of an OpenPanguV2-VL model according to the specified arguments,
    defining the model architecture.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        depth (`int`, *optional*, defaults to 24):
            Number of hidden layers (blocks) in the vision transformer.
        num_heads (`int`, *optional*, defaults to 16):
            Number of attention heads for each attention layer in the vision transformer.
        hidden_size (`int`, *optional*, defaults to 1024):
            Dimension of the hidden representations in the vision transformer.
        intermediate_size (`int`, *optional*, defaults to 4096):
            Dimension of the MLP representations in the vision transformer.
        mlp_bias (`bool`, *optional*, defaults to `True`):
            Whether to add bias to the vision MLP projections, independently of attention bias.
        attention_bias (`bool`, *optional*, defaults to `True`):
            Whether to add bias to the vision attention QKV and output projections.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the RMS normalization layers.
        norm_pre_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon for the pre-normalization layer.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings for the vision transformer.
        patch_size (`int`, *optional*, defaults to 14):
            The spatial patch size for the patch embedding.
        temporal_patch_size (`int`, *optional*, defaults to 2):
            The temporal patch size for the 3D patch embedding.
        in_channels (`int`, *optional*, defaults to 3):
            Number of input channels (e.g., 3 for RGB).
        spatial_merge_size (`int`, *optional*, defaults to 2):
            The spatial merge size for merging vision patches into LLM tokens.
        out_hidden_size (`int`, *optional*, defaults to 3584):
            The output hidden size after the vision patch merger.
        tokens_per_second (`int`, *optional*, defaults to 2):
            Number of tokens per second for temporal tokenization.
        window_size (`int`, *optional*, defaults to 112):
            The window size for windowed attention in the vision transformer.
        fullatt_block_indexes (`list[int]`, *optional*):
            Indices of blocks that use full (global) attention. Defaults to all blocks.
        mm_unit_vision_select_layer (`list[int]`, *optional*, defaults to `None`):
            Layer indices from which to select intermediate features for the patch merger.
            Negative indices count from the last layer.
        use_gatedmerger (`bool`, *optional*, defaults to `True`):
            Whether to use a gated merger for combining vision features.
        position_embedding_type (`str`, *optional*, defaults to `"3d_rope"`):
            Type of position embedding. One of `"3d_rope"`, `"rope"`.
        mrope_section (`str`, *optional*, defaults to `"8,12,12"`):
            Comma-separated string specifying the multi-modal RoPE dimension allocation for
            temporal, height, and width dimensions.
        rotary_interleaved (`bool`, *optional*, defaults to `True`):
            Whether to use interleaved RoPE in the vision transformer.
    """

    model_type = "openpangu_v2_vl_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        depth: int = 24,
        num_heads: int = 16,
        hidden_size: int = 1024,
        intermediate_size: int = 4096,
        rms_norm_eps: float = 1e-06,
        norm_pre_eps: float = 1e-05,
        initializer_range: float = 0.02,
        rope_theta: float = 10000.0,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        in_chans: Any = None,  # Legacy alias for in_channels
        spatial_merge_size: int = 2,
        out_hidden_size: int = 3584,
        tokens_per_second: int = 2,
        window_size: int = 112,
        fullatt_block_indexes: Any = None,
        mm_unit_vision_select_layer: Any = None,
        use_gatedmerger: bool = True,
        position_embedding_type: str = "3d_rope",
        mrope_section: str = "8,12,12",
        rotary_interleaved: bool = True,
        mlp_bias: bool = True,
        attention_bias: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        for name in _UNUSED_VISION_CONFIG_FIELDS:
            kwargs.pop(name, None)
        super().__init__(**kwargs)

        # Model architecture
        self.depth = depth
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.mlp_bias = mlp_bias
        self.attention_bias = attention_bias

        # Activation and normalization
        self.rms_norm_eps = rms_norm_eps
        self.norm_pre_eps = norm_pre_eps
        self.initializer_range = initializer_range

        # Rotary position encoding
        self.rope_theta = rope_theta
        self.position_embedding_type = position_embedding_type
        self.mrope_section = mrope_section
        self.rotary_interleaved = rotary_interleaved

        # Patch and window configuration
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels if in_chans is None else in_chans
        self.spatial_merge_size = spatial_merge_size

        # Output and tokens
        self.out_hidden_size = out_hidden_size
        self.tokens_per_second = tokens_per_second

        # Attention control
        self.window_size = window_size
        self.fullatt_block_indexes = (
            fullatt_block_indexes if fullatt_block_indexes is not None else list(range(self.depth))
        )

        # Vision select layer
        self.mm_unit_vision_select_layer = (
            mm_unit_vision_select_layer if mm_unit_vision_select_layer is not None else [-1, -3]
        )

        # Gated merger
        self.use_gatedmerger = use_gatedmerger


class OpenPanguV2VLTextConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`OpenPanguV2VLTextModel`]. It is used to
    instantiate the text backbone of an OpenPanguV2-VL model according to the specified arguments, defining the
    model architecture.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 151552):
            Vocabulary size of the OpenPanguV2-VL text model.
        hidden_size (`int`, *optional*, defaults to 2560):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 9216):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 46):
            Number of base Transformer decoder layers, excluding MTP layers.
        num_attention_heads (`int`, *optional*, defaults to 48):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*):
            Number of key-value heads for Grouped Query Attention. If not specified, defaults to
            `num_attention_heads`.
        head_dim (`int`, *optional*):
            The dimension of each attention head. If not specified, defaults to `hidden_size // num_attention_heads`.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 262144):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `False`):
            Whether or not the model should return the last key/values attentions.
        dtype (`str` or `torch.dtype`, *optional*):
            Parameter dtype; defaults to `torch_dtype` when provided, otherwise `"bfloat16"`.
        torch_dtype (`str` or `torch.dtype`, *optional*):
            Legacy dtype alias. An explicit `dtype` takes precedence.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.
        rope_theta (`float`, *optional*, defaults to 6400000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`Dict`, *optional*):
            Dictionary containing the scaling configuration for the RoPE embeddings.
        rope_interleaved (`bool`, *optional*, defaults to `False`):
            Whether to use interleaved RoPE.
        partial_rotary_factor (`float`, *optional*, defaults to 1):
            Fraction of each attention head using rotary embeddings.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, value and output projection layers during self-attention.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether to add bias to dense MLP and shared-expert projections, independently of attention bias.

    MLA parameters:
        use_mla (`bool`, *optional*, defaults to `True`):
            Whether to use Multi-Head Latent Attention.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            The LoRA rank for key-value compression in MLA.
        q_lora_rank (`int`, *optional*, defaults to 1024):
            The LoRA rank for query compression in MLA.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            The dimension of the non-positional-encoding part of the query/key head.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            The dimension of the positional-encoding part of the query/key head.
        v_head_dim (`int`, *optional*, defaults to 128):
            The dimension of the value head.
    MoE parameters:
        first_k_dense_replace (`int`, *optional*, defaults to 2):
            The first K layers use dense MLP instead of MoE.
        moe_intermediate_size (`int`, *optional*, defaults to 1024):
            The intermediate size of each routed MoE expert.
        n_routed_experts (`int`, *optional*, defaults to 256):
            Number of routed experts in MoE.
        n_shared_experts (`int`, *optional*, defaults to 1):
            Number of shared experts in MoE.
        num_experts_per_tok (`int`, *optional*, defaults to 8):
            Number of experts selected per token.
        routed_scaling_factor (`float`, *optional*, defaults to 2.5):
            The scaling factor for routed expert outputs.
        n_group (`int`, *optional*):
            Number of expert groups for group-limited routing.
        topk_group (`int`, *optional*, defaults to `None`):
            Number of groups to select in group-limited routing.
        moe_router_load_balancing_type (`str`, *optional*, defaults to `"noaux_tc"`):
            The load balancing type for the MoE router. One of `"aux_loss"`, `"noaux_tc"`, `"none"`.
        moe_aux_loss_coeff (`float`, *optional*, defaults to 0.0002):
            The coefficient for the MoE auxiliary loss.
        moe_use_sigmoid_gating (`bool`, *optional*, defaults to `True`):
            Whether to use sigmoid gating in the MoE router.
    MHC parameters:
        use_mhc (`bool`, *optional*, defaults to `True`):
            Whether to use Manifold-constrained Hyper Connection.
        mhc_backend (`str`, *optional*, defaults to `"cann"`):
            Backend for public MHC pre/post computation: `"cann"` or legacy `"omni"`.
        mhc_num_stream (`int`, *optional*, defaults to 4):
            Number of MHC streams.
        mhc_use_gamma (`bool`, *optional*, defaults to `True`):
            Whether to use gamma normalization in MHC.
        mhc_recur_norm (`int`, *optional*, defaults to 20):
            Number of Sinkhorn normalization iterations in MHC.
        mhc_init_alpha (`float`, *optional*, defaults to 0.01):
            Initial value for MHC branch alpha.
        mhc_init_gamma (`float`, *optional*, defaults to 0.1):
            Initial value for MHC norm gamma.
        mhc_hpre_renorm (`bool`, *optional*, defaults to `False`):
            Whether to renormalize h_pre in MHC.
    Norm parameters:
        sandwich_norm (`bool`, *optional*, defaults to `True`):
            Whether to use sandwich normalization (post-attention and post-MLP norms).
        use_sandwich_post_scale (`bool`, *optional*, defaults to `False`):
            Whether to use learnable scale instead of RMSNorm for sandwich post-norm.
        attn_pre_norm_scale (`float`, *optional*, defaults to 1.0):
            Scale factor for attention pre-norm weight initialization.
        ffn_pre_norm_scale (`float`, *optional*, defaults to 1.0):
            Scale factor for FFN pre-norm weight initialization.
        attn_post_norm_scale (`float`, *optional*, defaults to 0.04364):
            Scale factor for attention post-norm (sandwich).
        ffn_post_norm_scale (`float`, *optional*, defaults to 0.03086):
            Scale factor for FFN post-norm (sandwich).
        post_norm_layers (`list[int]`, *optional*):
            Indices of layers that have an additional block post layer-norm.
        post_norm_scale (`float`, *optional*, defaults to 1.0):
            Scale factor for block post layer-norm weight initialization.

    Param sink parameters:
        param_sink_number (`int`, *optional*, defaults to 128):
            Number of parameter sink tokens.
        use_fused_sink_fa (`bool`, *optional*, defaults to `False`):
            Whether to use fused sink flash attention kernel.
    DSA parameters:
        dsa_layers (`str`, *optional*):
            Comma-separated string of layer indices that use Dynamic Sparse Attention.
        dsa_loss_coeff (`float`, *optional*, defaults to 0.1):
            Coefficient for the DSA KL-divergence loss.
        dsa_dense_warm_up (`bool`, *optional*, defaults to `False`):
            Whether to use dense warm-up for DSA layers.
        freeze_DSA (`bool`, *optional*, defaults to `True`):
            Whether to freeze DSA parameters during training.
        index_head_dim (`int`, *optional*, defaults to 128):
            Head dimension for the DSA indexer.
        index_num_attention_heads (`int`, *optional*, defaults to 24):
            Number of attention heads for the DSA indexer.
        index_n_heads (`int`, *optional*):
            Inference alias overriding `index_num_attention_heads` when supplied.
        index_topk (`int`, *optional*, defaults to 2048):
            Top-k value for the DSA sparse index.
    MTP parameters:
        num_nextn_predict_layers (`int`, *optional*, defaults to 3):
            Number of multi-token prediction layers appended after the base Transformer layers.
        mtp_apply_separate_embedding (`bool`, *optional*, defaults to `False`):
            Whether MTP layers use separate embeddings.
        mtp_loss_weight (`float`, *optional*, defaults to 0.3):
            Weight of the averaged auxiliary MTP-head losses.

    MoME parameters:
        use_mome (`bool`, *optional*, defaults to `True`):
            Whether to use Mixture of Masked Experts (conv-based local mixing).
    Other parameters:
        add_qkv_bias (`bool`, *optional*):
            Whether to add bias to QKV projections. Defaults to `attention_bias`.
    Transformer execution and initialization:
        perform_initialization (`bool`, *optional*, defaults to `True`):
            Whether to perform weight initialization during model construction.
        gated_linear_unit (`bool`, *optional*, defaults to `True`):
            Whether to use a gated linear unit (SwiGLU) in the MLP.
        use_fused_swiglu (`bool`, *optional*, defaults to `False`):
            Whether to use NPU fused SwiGLU kernel.
        hidden_dropout (`float`, *optional*, defaults to 0.0):
            Dropout rate for hidden state residual connections.
        fp32_residual_connection (`bool`, *optional*, defaults to `False`):
            Whether to use fp32 for residual connections.
        moe_init_method_std (`float`, *optional*, defaults to 0.00206):
            Initialization standard deviation used by routed expert parameters.
    """

    model_type = "openpangu_v2_vl_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    latent_norm_type = "rms_norm"
    index_norm_type = "rms_norm"
    sparse_attention_dropout = 0.0
    # None selects the active construction dtype instead of the forward-compute dtype.
    parameter_init_dtype = None

    @property
    def bias(self) -> bool:
        """Expose the text MLP bias policy through the shared MLP contract."""
        return self.mlp_bias

    @property
    def qkv_bias(self) -> bool:
        """Return the fused down-projection bias policy."""
        return bool(self.attention_bias or self.add_qkv_bias)

    @property
    def q_b_proj_bias(self) -> bool:
        """Return the query up-projection bias policy."""
        return self.qkv_bias

    @property
    def kv_b_proj_bias(self) -> bool:
        """Return the KV up-projection bias policy."""
        return self.qkv_bias

    @property
    def o_proj_bias(self) -> bool:
        """Return the attention output bias policy."""
        return self.attention_bias

    @property
    def rotary_interleaved(self) -> bool:
        """Expose the model rotary convention through the shared attention contract."""
        return self.rope_interleaved

    @property
    def scaling(self) -> float:
        """Return the model's attention score scale."""
        return (self.qk_nope_head_dim + self.qk_rope_head_dim) ** -0.5

    @property
    def init_method_std(self) -> float:
        """Return the shared attention projection initialization scale."""
        return self.initializer_range

    @property
    def parameter_init_device(self) -> Any:
        """Honor an explicit placement or retain the active device context."""
        return getattr(self, "device", None)

    @property
    def index_projection_bias(self) -> bool:
        """Return the indexer projection bias policy."""
        return self.qkv_bias

    @property
    def index_norm_eps(self) -> float:
        """Return the indexer normalization epsilon."""
        return self.rms_norm_eps

    @property
    def freeze_indexer(self) -> bool:
        """Expose the indexer freeze policy through the shared attention contract."""
        return self.freeze_DSA

    @property
    def index_rotary_interleaved(self) -> bool:
        """Keep main-attention and indexer rotary conventions aligned."""
        return self.rope_interleaved

    def __init__(
        self,
        # Base architecture
        vocab_size: int = 151552,
        hidden_size: int = 2560,
        intermediate_size: int = 9216,
        num_hidden_layers: int = 46,
        num_attention_heads: int = 48,
        num_key_value_heads: Any = None,
        head_dim: Any = None,
        hidden_act: str = "silu",
        max_position_embeddings: int = 262144,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-05,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        rope_theta: float = 6400000.0,
        rope_scaling: Any = None,
        rope_interleaved: bool = False,
        partial_rotary_factor: int = 1,
        attention_dropout: float = 0.0,
        attention_bias: bool = False,
        # MLA parameters
        use_mla: bool = True,
        kv_lora_rank: int = 512,
        q_lora_rank: int = 1024,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        # MoE parameters
        first_k_dense_replace: int = 2,
        moe_intermediate_size: int = 1024,
        n_routed_experts: int = 256,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 8,
        routed_scaling_factor: float = 2.5,
        n_group: Any = None,
        topk_group: Any = None,
        moe_router_load_balancing_type: str = "noaux_tc",
        moe_aux_loss_coeff: float = 0.0002,
        moe_use_sigmoid_gating: bool = True,
        # MHC parameters
        use_mhc: bool = True,
        mhc_backend: str = "cann",
        mhc_num_stream: int = 4,
        mhc_use_gamma: bool = True,
        mhc_recur_norm: int = 20,
        hc_eps: float = 1e-6,
        mhc_init_alpha: float = 0.01,
        mhc_init_gamma: float = 0.1,
        mhc_hpre_renorm: bool = False,
        # Norm parameters
        sandwich_norm: bool = True,
        use_sandwich_post_scale: bool = False,
        attn_pre_norm_scale: float = 1.0,
        ffn_pre_norm_scale: float = 1.0,
        attn_post_norm_scale: float = 0.04364,
        ffn_post_norm_scale: float = 0.03086,
        post_norm_layers: Any = None,
        block_post_layernorm_idx: Any = None,  # Legacy alias for post_norm_layers
        post_norm_scale: float = 1.0,
        # Param sink parameters
        param_sink_number: int = 128,
        use_fused_sink_fa: bool = False,
        # DSA parameters
        dsa_layers: Any = None,
        dsa_loss_coeff: float = 0.1,
        dsa_dense_warm_up: bool = False,
        freeze_DSA: bool = True,
        index_head_dim: int = 128,
        index_num_attention_heads: int = 24,
        index_n_heads: Any = None,
        index_topk: int = 2048,
        # MTP parameters
        num_nextn_predict_layers: int = 3,
        mtp_apply_separate_embedding: bool = False,
        mtp_loss_weight: float = 0.3,
        # MoME parameters
        use_mome: bool = True,
        # Other parameters
        add_qkv_bias: Any = None,
        # Transformer execution and initialization
        perform_initialization: bool = True,
        gated_linear_unit: bool = True,
        use_fused_swiglu: bool = False,
        hidden_dropout: float = 0.0,
        fp32_residual_connection: bool = False,
        moe_init_method_std: float = 0.00206,
        dtype: Any = None,
        torch_dtype: Any = None,
        pad_token_id: Any = None,
        bos_token_id: Any = None,
        eos_token_id: Any = None,
        mlp_bias: bool = False,
        **kwargs: Any,
    ) -> None:
        # Base architecture
        """Initialize the module using the configuration described by its class."""
        # RMSNorm has one implementation; discard its retired selector from old configs.
        kwargs.pop("use_fused_rmsnorm", None)
        # Older model snapshots stored this derived alias alongside the canonical mlp_bias.
        kwargs.pop("bias", None)
        for name in _UNUSED_TEXT_CONFIG_FIELDS:
            kwargs.pop(name, None)
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads

        # For backward compatibility
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.rope_interleaved = rope_interleaved
        self.partial_rotary_factor = partial_rotary_factor
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias

        # MLA parameters
        self.use_mla = use_mla
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim

        # MoE parameters
        self.first_k_dense_replace = first_k_dense_replace
        self.moe_intermediate_size = moe_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.moe_router_load_balancing_type = moe_router_load_balancing_type
        self.moe_aux_loss_coeff = moe_aux_loss_coeff
        self.moe_use_sigmoid_gating = moe_use_sigmoid_gating

        # MHC parameters
        self.use_mhc = use_mhc
        if mhc_backend not in ("cann", "omni"):
            raise ValueError("mhc_backend must be 'cann' or 'omni'")
        self.mhc_backend = mhc_backend
        self.mhc_num_stream = mhc_num_stream
        self.mhc_use_gamma = mhc_use_gamma
        self.mhc_recur_norm = mhc_recur_norm
        self.hc_eps = hc_eps
        self.mhc_init_alpha = mhc_init_alpha
        self.mhc_init_gamma = mhc_init_gamma
        self.mhc_hpre_renorm = mhc_hpre_renorm

        # Norm parameters
        self.sandwich_norm = sandwich_norm
        self.use_sandwich_post_scale = use_sandwich_post_scale
        self.attn_pre_norm_scale = attn_pre_norm_scale
        self.ffn_pre_norm_scale = ffn_pre_norm_scale
        self.attn_post_norm_scale = attn_post_norm_scale
        # The pre-refactor MoEConfig has its own 1.0 default for this value,
        # independent from TransformerConfig.attn_post_norm_scale.
        self.ffn_post_norm_scale = ffn_post_norm_scale
        # RL inference config file uses 0-based indexing, while megatron uses 1-based indexing
        # Legacy compatibility: block_post_layernorm_idx is the old JSON key name
        self.post_norm_layers = post_norm_layers if post_norm_layers is not None else block_post_layernorm_idx
        self.post_norm_scale = post_norm_scale

        # Param sink parameters
        self.param_sink_number = param_sink_number
        self.use_fused_sink_fa = use_fused_sink_fa

        # DSA parameters
        self.dsa_layers = dsa_layers
        self.dsa_loss_coeff = dsa_loss_coeff
        self.dsa_dense_warm_up = dsa_dense_warm_up
        self.freeze_DSA = freeze_DSA
        self.index_head_dim = index_head_dim
        self.index_num_attention_heads = index_num_attention_heads if index_n_heads is None else index_n_heads
        self.index_topk = index_topk

        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.mtp_apply_separate_embedding = mtp_apply_separate_embedding
        self.mtp_loss_weight = mtp_loss_weight

        # MoME parameters
        self.use_mome = use_mome


        # Other parameters
        self.add_qkv_bias = add_qkv_bias if add_qkv_bias is not None else attention_bias

        # Transformer execution and initialization
        self.perform_initialization = perform_initialization
        self.gated_linear_unit = gated_linear_unit
        self.use_fused_swiglu = use_fused_swiglu
        self.hidden_dropout = hidden_dropout
        self.fp32_residual_connection = fp32_residual_connection
        self.moe_init_method_std = moe_init_method_std


        # RoPE scaling compatibility: map legacy "type" key to "rope_type"
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            if self.rope_scaling["type"] == "mrope":
                self.rope_scaling["type"] = "default"
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]

        rope_config_validation(self, ignore_keys={"mrope_section", "mrope_interleaved", "rotary_mode"})

        if dtype is None:
            dtype = torch_dtype if torch_dtype is not None else "bfloat16"
        super().__init__(tie_word_embeddings=tie_word_embeddings, dtype=dtype,
                         pad_token_id=pad_token_id, bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)


class OpenPanguV2VLConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`OpenPanguV2VLModel`]. It is used to instantiate
    an OpenPanguV2-VL model according to the specified arguments, defining the model architecture.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        text_config (`Union[PreTrainedConfig, dict]`, *optional*, defaults to `None`):
            The config object or dictionary of the text backbone.
        vision_config (`Union[PreTrainedConfig, dict]`, *optional*, defaults to `None`):
            The config object or dictionary of the vision backbone.
        image_token_id (`int`, *optional*, defaults to 148909):
            The image token index to encode the image prompt.
        video_token_id (`int`, *optional*, defaults to 148910):
            The video token index to encode the video prompt.
        vision_start_token_id (`int`, *optional*, defaults to 148907):
            The start token index to encode the vision prompt.
        vision_end_token_id (`int`, *optional*, defaults to 148908):
            The end token index to encode the vision prompt.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether the model's input and output word embeddings should be tied.

    ```python
    >>> from transformers import OpenPanguV2VL, OpenPanguV2VLConfig

    >>> # Initializing an OpenPanguV2-VL style configuration
    >>> configuration = OpenPanguV2VLConfig()

    >>> # Initializing a model from the OpenPanguV2-VL style configuration
    >>> model = OpenPanguV2VL(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "openpangu_v2_vl_moe"
    sub_configs = {"vision_config": OpenPanguV2VLVisionConfig, "text_config": OpenPanguV2VLTextConfig}
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        image_token_id: int = 148909,
        video_token_id: int = 148910,
        vision_start_token_id: int = 148907,
        vision_end_token_id: int = 148908,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the module using the configuration described by its class."""
        if isinstance(vision_config, dict):
            self.vision_config = self.sub_configs["vision_config"](**vision_config)
        elif vision_config is None:
            self.vision_config = self.sub_configs["vision_config"]()
        else:
            self.vision_config = vision_config

        if isinstance(text_config, dict):
            self.text_config = self.sub_configs["text_config"](**text_config)
        elif text_config is None:
            self.text_config = self.sub_configs["text_config"](**kwargs)
        else:
            self.text_config = text_config

        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id

        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)


__all__ = ["OpenPanguV2VLTextConfig", "OpenPanguV2VLConfig"]
