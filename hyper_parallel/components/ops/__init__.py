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
"""Public operator functions with process-wide backend selection."""

from . import catalog as _catalog
from .factory import ops
from .chunk_loss import CCEConfig, projection_cache
from .impl._vocab_chunk import VocabParallel
from .impl.chunked_cross_entropy import chunked_cross_entropy
from .impl.dsa.layout import DsaQueryLayout
from .impl.attention import (
    vision_attention,
    grouped_query_attention,
    multi_latent_attention,
    multi_latent_attention_with_stats,
)
from .impl.block_attention_residuals import block_attention_residuals
from .impl.block_sparse_attention import block_sparse_attention
from .impl.block_sparse_mla import block_sparse_mla
from .impl.pooled_indexer import pooled_indexer, select_block_routes, prepare_block_routes
from .impl.pooled_indexer_kl import pooled_indexer_kl, pooled_attention_kl
from .impl.causal_conv1d import causal_conv1d
from .impl.dsa.sparse_attention import (
    deepseek_sparse_attention_compressed_banks,
    deepseek_sparse_attention_absorbed,
    deepseek_sparse_attention_with_sink,
)
from .impl.dsa.indexer import dsa_indexer, dsa_indexer_packed
from .impl.dsa.indexer_kl import dsa_indexer_kl, dsa_indexer_kl_packed, dsa_indexer_kl_dense
from .impl.gated_residual import gated_residual
from .impl.gdn import gdn
from .impl.grouped_matmul import grouped_matmul
from .impl.grouped_swiglu import grouped_swiglu
from .impl.kda import kda
from .impl.mhc_post import mhc_post
from .impl.moe_router import moe_router, router_scores
from .impl.moe_token_permute import moe_token_permute
from .impl.moe_token_unpermute import moe_token_unpermute
from .impl.rms_norm import rms_norm, rms_norm_fp32_affine
from .impl.rope import rope, rope_interleaved, rope_interleaved_single
from .impl.sinkhorn import sinkhorn
from .impl.situ import situ, situ_packed
from .impl.swiglu import swiglu, swiglu_clamped

__all__ = [
    "chunked_cross_entropy",
    "VocabParallel",
    "CCEConfig",
    "projection_cache",
    "block_attention_residuals",
    "block_sparse_attention",
    "block_sparse_mla",
    "pooled_indexer",
    "pooled_indexer_kl",
    "select_block_routes",
    "prepare_block_routes",
    "pooled_attention_kl",
    "DsaQueryLayout",
    "ops",
    "router_scores",
    "vision_attention",
    "grouped_query_attention",
    "multi_latent_attention",
    "multi_latent_attention_with_stats",
    "causal_conv1d",
    "deepseek_sparse_attention_compressed_banks",
    "deepseek_sparse_attention_absorbed",
    "deepseek_sparse_attention_with_sink",
    "dsa_indexer",
    "dsa_indexer_packed",
    "dsa_indexer_kl",
    "dsa_indexer_kl_packed",
    "dsa_indexer_kl_dense",
    "gated_residual",
    "gdn",
    "grouped_matmul",
    "grouped_swiglu",
    "kda",
    "mhc_post",
    "moe_router",
    "moe_token_permute",
    "moe_token_unpermute",
    "rms_norm",
    "rms_norm_fp32_affine",
    "rope",
    "rope_interleaved",
    "rope_interleaved_single",
    "sinkhorn",
    "situ",
    "situ_packed",
    "swiglu",
    "swiglu_clamped",
]
