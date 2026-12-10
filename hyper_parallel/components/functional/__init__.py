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
"""Public high-performance function interfaces.

Exports are resolved lazily (PEP 562): most functions wrap NPU-only kernels
whose modules import ``torch_npu`` at top level, so importing this package
must not force every backend onto CPU-only consumers that only need a
single submodule (e.g. ``functional.npu_grouped_swiglu``).
"""

# PEP 562 requires the special ``__getattr__`` name, and the public symbols
# listed in ``__all__`` are materialized dynamically by that hook.
# pylint: disable=invalid-name,undefined-all-variable

import importlib
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from hyper_parallel.components.functional.gated_residual import gated_residual
    from hyper_parallel.components.functional.swiglu import swiglu

_EXPORT_TO_MODULE = {
    "apply_rotary_pos_emb": "rotary_embedding",
    "apply_rotary_pos_emb_bsnd": "rotary_embedding",
    "local_swiglu": "swiglu",
    "swiglu_activation": "swiglu",
    "apply_rotary_pos_emb_interleave": "rotary_embedding",
    "apply_rotary_pos_emb_single": "rotary_embedding",
    "apply_rotary_pos_emb_single_freqs": "rotary_embedding",
    "attention_rescale": "attention_rescale",
    "block_attention_residuals": "attention_residuals",
    "dsa_indexer": "dsa_indexer",
    "dsa_dense_indexer_kl_loss": "dsa_dense",
    "dsa_dense_indexer_lse": "dsa_dense",
    "dsa_kl_loss": "dsa_kl_loss",
    "dsa_sparse_attention": "dsa_sparse_attention",
    "dsa_sparse_attention_rescale": "dsa_sparse_attention_rescale",
    "grouped_matmul": "grouped_matmul",
    "gated_residual": "gated_residual",
    "chunk_gated_delta_rule": "gated_delta_net",
    "fused_chunk_kda": "kimi_delta_attention",
    "make_gram_newton_schulz": "gram_newton_schulz",
    "mhc_post": "mhc_post",
    "mhc_pre": "mhc_pre",
    "moe_token_permute": "moe_token_permute",
    "moe_token_unpermute": "moe_token_unpermute",
    "npu_fusion_attention_forward": "npu_fusion_attention",
    "npu_grouped_swiglu": "npu_grouped_swiglu",
    "rms_norm": "rms_norm",
    "sink_attention": "sink_attention",
    "sinkhorn": "sinkhorn",
    "situ": "activation_situ",
    "situ_packed": "activation_situ",
    "swiglu": "swiglu",
}


def __getattr__(name: str) -> Any:
    """Resolve a public function by importing its owning submodule lazily."""
    submodule = _EXPORT_TO_MODULE.get(name)
    if submodule is None:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )
    module = importlib.import_module(
        f"hyper_parallel.components.functional.{submodule}"
    )
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "apply_rotary_pos_emb",
    "apply_rotary_pos_emb_bsnd",
    "local_swiglu",
    "swiglu_activation",
    "apply_rotary_pos_emb_interleave",
    "apply_rotary_pos_emb_single",
    "apply_rotary_pos_emb_single_freqs",
    "attention_rescale",
    "block_attention_residuals",
    "dsa_indexer",
    "dsa_dense_indexer_kl_loss",
    "dsa_dense_indexer_lse",
    "dsa_kl_loss",
    "dsa_sparse_attention",
    "dsa_sparse_attention_rescale",
    "grouped_matmul",
    "gated_residual",
    "chunk_gated_delta_rule",
    "fused_chunk_kda",
    "make_gram_newton_schulz",
    "mhc_post",
    "mhc_pre",
    "moe_token_permute",
    "moe_token_unpermute",
    "npu_fusion_attention_forward",
    "npu_grouped_swiglu",
    "rms_norm",
    "sink_attention",
    "sinkhorn",
    "situ",
    "situ_packed",
    "swiglu",
]
