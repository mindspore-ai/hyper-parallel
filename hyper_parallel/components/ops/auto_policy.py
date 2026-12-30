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
"""Default backend orders for the built-in operator catalog."""

from .impl.attention import (
    GROUPED_QUERY_ATTENTION, MULTI_LATENT_ATTENTION, MULTI_LATENT_ATTENTION_WITH_STATS, VISION_ATTENTION,
)
from .impl.block_attention_residuals import BLOCK_ATTENTION_RESIDUALS
from .impl.causal_conv1d import CAUSAL_CONV1D
from .impl.dsa.indexer import DSA_INDEXER, DSA_MQA, DSA_PACKED_INDEXER, DSA_TOPK
from .impl.dsa.indexer_kl import DSA_DENSE_KL, DSA_INDEXER_KL, DSA_PACKED_KL
from .impl.dsa.sparse_attention import DSA_ABSORBED, DSA_ABSORBED_SINK, DSA_COMPRESSED_BANKS
from .impl.engram import ENGRAM_GATE, ENGRAM_HASH
from .impl.gated_residual import GATED_RESIDUAL
from .impl.gdn import GDN
from .impl.gemm import GEMM, HEAD_EINSUM
from .impl.block_sparse_attention import BLOCK_SPARSE_ATTENTION
from .impl.block_sparse_mla import BLOCK_SPARSE_MLA
from .impl.pooled_indexer import POOLED_INDEXER
from .impl.pooled_indexer_kl import POOLED_INDEXER_KL
from .impl.grouped_matmul import GROUPED_MATMUL, K_GROUPED_GEMM, M_GROUPED_GEMM
from .impl.grouped_swiglu import GROUPED_SWIGLU
from .impl.kda import KDA
from .impl.mhc_post import MHC_POST
from .impl.mhc_pre import MHC_PRE, MHC_PRE_APPLY, MHC_PRENORM, MHC_SPLIT
from .impl.moe_router import MOE_GATE, MOE_GATE_BACKWARD, MOE_ROUTER, ROUTING_NORMALIZE
from .impl.moe_token_permute import MOE_TOKEN_PERMUTE
from .impl.moe_token_unpermute import MOE_TOKEN_UNPERMUTE
from .impl.quantization import CAST_BACK, PER_BLOCK_CAST, PER_TOKEN_CAST
from .impl.rms_norm import RMS_NORM, RMS_NORM_FP32_AFFINE
from .impl.rope import ROPE, ROPE_CACHED, ROPE_INTERLEAVED, ROPE_INTERLEAVED_SINGLE
from .impl.sinkhorn import SINKHORN
from .impl.situ import SITU, SITU_PACKED
from .impl.swiglu import (
    SWIGLU, SWIGLU_BACKWARD, SWIGLU_CLAMPED, SWIGLU_FORWARD, SWIGLU_QUANTIZED, SWIGLU_QUANTIZED_BACKWARD,
)
from .registry import OpRegistry


def apply_auto_policy(registry: OpRegistry) -> None:
    """Set device-specific priorities independently of implementation registration."""
    for spec in (BLOCK_SPARSE_ATTENTION, BLOCK_SPARSE_MLA, POOLED_INDEXER_KL, POOLED_INDEXER):
        for device in ("cpu", "cuda", "npu"):
            registry.set_auto_order(spec, device=device, candidates=("native",))
    for spec in (DSA_MQA, MHC_PRENORM, GEMM, HEAD_EINSUM, M_GROUPED_GEMM, K_GROUPED_GEMM,
                 DSA_TOPK,
                 SWIGLU_FORWARD, SWIGLU_BACKWARD, SWIGLU_QUANTIZED, SWIGLU_QUANTIZED_BACKWARD,
                 ROPE_CACHED, ENGRAM_GATE, ENGRAM_HASH, MOE_GATE, MOE_GATE_BACKWARD, ROUTING_NORMALIZE,
                 CAST_BACK, PER_BLOCK_CAST, PER_TOKEN_CAST):
        for device in ("cpu", "cuda", "npu"):
            registry.set_auto_order(spec, device=device, candidates=("native",))
    for spec in (MHC_PRE, MHC_SPLIT, MHC_PRE_APPLY):
        for device in ("cpu", "cuda", "npu"):
            candidates = ("cann", "native") if spec == MHC_PRE and device == "npu" else ("native",)
            registry.set_auto_order(spec, device=device, candidates=candidates)
    for spec in (RMS_NORM, RMS_NORM_FP32_AFFINE, SWIGLU, SWIGLU_CLAMPED):
        registry.set_auto_order(spec, device="npu", candidates=("torch_npu",))
        registry.set_auto_order(spec, device="cuda", candidates=("native",))
        registry.set_auto_order(spec, device="cpu", candidates=("native",))
    registry.set_auto_order(MHC_POST, device="npu", candidates=("cann", "omni", "native"))
    registry.set_auto_order(MHC_POST, device="cuda", candidates=("native",))
    registry.set_auto_order(MHC_POST, device="cpu", candidates=("native",))
    registry.set_auto_order(GROUPED_MATMUL, device="npu", candidates=("torch_npu",))
    registry.set_auto_order(GROUPED_MATMUL, device="cuda", candidates=("torch_grouped_mm", "native"))
    registry.set_auto_order(GROUPED_MATMUL, device="cpu", candidates=("native",))
    registry.set_auto_order(GROUPED_SWIGLU, device="npu", candidates=("torch_npu", "native"))
    registry.set_auto_order(GROUPED_SWIGLU, device="cuda", candidates=("torch_grouped_mm", "native"))
    registry.set_auto_order(GROUPED_SWIGLU, device="cpu", candidates=("native",))
    for spec in (CAUSAL_CONV1D, GDN, KDA):
        registry.set_auto_order(spec, device="npu", candidates=("ascendc", "triton_ascend", "native"))
        registry.set_auto_order(spec, device="cuda", candidates=("native",))
        registry.set_auto_order(spec, device="cpu", candidates=("native",))
    for spec in (VISION_ATTENTION, GROUPED_QUERY_ATTENTION, MULTI_LATENT_ATTENTION, MULTI_LATENT_ATTENTION_WITH_STATS):
        registry.set_auto_order(spec, device="npu", candidates=("torch_npu", "native"))
        for device in ("cuda", "cpu"):
            registry.set_auto_order(spec, device=device, candidates=("sdpa", "native"))
    for spec, fused in (
        (SITU, "ascendc"), (SITU_PACKED, "ascendc"),
        (BLOCK_ATTENTION_RESIDUALS, "ascendc"), (GATED_RESIDUAL, "ascendc"),
        (ROPE, "torch_npu"), (ROPE_INTERLEAVED, "torch_npu"), (ROPE_INTERLEAVED_SINGLE, "torch_npu"),
        (SINKHORN, "omni"), (MOE_ROUTER, "megagate"),
        (MOE_TOKEN_PERMUTE, "torch_npu"), (MOE_TOKEN_UNPERMUTE, "torch_npu"),
        (DSA_COMPRESSED_BANKS, "cann"), (DSA_INDEXER, "cann"), (DSA_INDEXER_KL, "cann"),
        (DSA_PACKED_INDEXER, "cann"), (DSA_ABSORBED, "cann"), (DSA_ABSORBED_SINK, "omni"),
        (DSA_PACKED_KL, "cann"), (DSA_DENSE_KL, "cann"),
    ):
        registry.set_auto_order(spec, device="npu", candidates=(fused, "native"))
        registry.set_auto_order(spec, device="cuda", candidates=("native",))
        registry.set_auto_order(spec, device="cpu", candidates=("native",))
