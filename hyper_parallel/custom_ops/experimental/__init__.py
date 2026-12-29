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
"""Experimental custom operators for HyperParallel.

.. warning::
    This is an experimental API that subject to change or deletion.

These operators delegate to the platform-specific ``custom_ops`` interface.
On MindSpore they wrap Ascend NPU custom C++ kernels through the
``DFunction`` distributed dispatch framework.  On PyTorch they raise
``NotImplementedError``.

Usage::

    from hyper_parallel.custom_ops.experimental import npu_dense_lightning_indexer_softmax_lse
    softmax_max, softmax_sum = npu_dense_lightning_indexer_softmax_lse(
        query_index, key_index, weights, layout='BSND')

When inputs are ``DTensor`` objects, the call is automatically routed
through the registered ``DistributedOp`` for layout inference and
re-distribution where supported. IndexPool bindings consume local tensors after
DSAIndexPoolContextParallel has prepared the per-rank key prefixes. Chunk KDA explicit stage primitives are
local-Tensor-only: they provide neither distributed dispatch nor implicit
automatic differentiation. The caller owns CP communication and gradients.
"""
__all__ = [
    "POOL_KEY_INDEXER_BYPASSES_EXECUTOR_CACHE",
    "npu_dense_lightning_indexer_grad_kl_loss",
    "npu_dense_lightning_indexer_softmax_lse",
    "npu_flash_attention_varlen_v4",
    "npu_lightning_indexer",
    "npu_pool_key_indexer",
    "npu_index_pool_dense_kl_teacher_block",
    "npu_index_pool_sparse_teacher",
    "npu_lightning_indexer_enhance",
    "npu_mhc_post",
    "npu_mhc_pre_clamp_sinkhorn",
    "npu_mhc_pre_cmhc",
    "npu_mhc_pre_sinkhorn",
    "npu_situ_glu",
    "npu_sparse_flash_mla",
    "npu_sparse_flash_mla_grad",
    "npu_sparse_lightning_indexer_grad_kl_loss",
    "npu_sparse_lightning_indexer_kl_loss_grad",
    "npu_chunk_kda",
    "npu_chunk_kda_fwd_prepare",
    "npu_chunk_kda_pre_process_fwd",
    "npu_chunk_kda_fwd_h",
    "npu_chunk_kda_fwd_finalize",
    "npu_chunk_kda_bwd_prepare",
    "npu_chunk_kda_pre_process_bwd",
    "npu_chunk_kda_bwd_dhu",
    "npu_chunk_kda_bwd_finalize",
    "npu_chunk_kda_merge_fwd_bwd",
]

from hyper_parallel.custom_ops.experimental.experimental_ops import (
    npu_dense_lightning_indexer_grad_kl_loss,
    npu_dense_lightning_indexer_softmax_lse,
    npu_flash_attention_varlen_v4,
    npu_lightning_indexer,
    npu_pool_key_indexer,
    npu_index_pool_dense_kl_teacher_block,
    npu_index_pool_sparse_teacher,
    npu_lightning_indexer_enhance,
    npu_mhc_post,
    npu_mhc_pre_clamp_sinkhorn,
    npu_mhc_pre_cmhc,
    npu_mhc_pre_sinkhorn,
    npu_situ_glu,
    npu_sparse_flash_mla,
    npu_sparse_flash_mla_grad,
    npu_sparse_lightning_indexer_grad_kl_loss,
    npu_sparse_lightning_indexer_kl_loss_grad,
    npu_chunk_kda,
    npu_chunk_kda_fwd_prepare,
    npu_chunk_kda_pre_process_fwd,
    npu_chunk_kda_fwd_h,
    npu_chunk_kda_fwd_finalize,
    npu_chunk_kda_bwd_prepare,
    npu_chunk_kda_pre_process_bwd,
    npu_chunk_kda_bwd_dhu,
    npu_chunk_kda_bwd_finalize,
    npu_chunk_kda_merge_fwd_bwd,
)

# This flag describes the Python binding without loading the native extension.
POOL_KEY_INDEXER_BYPASSES_EXECUTOR_CACHE = True
