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
"""Torch platform custom operations — experimental ops are not supported.

.. warning::
    This is an experimental API that subject to change or deletion.

Custom operators are currently MindSpore-only.  Calling them from PyTorch
raises ``NotImplementedError``.
"""
from typing import Any


class TorchCustomOps:
    """Torch-side custom ops — raises NotImplementedError for all operators."""

    @staticmethod
    def npu_dense_lightning_indexer_softmax_lse(*args, **kwargs):
        """NPU dense lightning indexer softmax log-sum-exp operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_dense_lightning_indexer_softmax_lse is not supported "
            "on the PyTorch platform."
        )

    @staticmethod
    def npu_dense_lightning_indexer_grad_kl_loss(*args, **kwargs):
        """NPU dense lightning indexer gradient KL loss operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_dense_lightning_indexer_grad_kl_loss is not supported "
            "on the PyTorch platform."
        )

    @staticmethod
    def npu_sparse_lightning_indexer_grad_kl_loss(*args, **kwargs):
        """NPU sparse lightning indexer gradient KL loss operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_sparse_lightning_indexer_grad_kl_loss is not supported "
            "on the PyTorch platform."
        )

    @staticmethod
    def npu_flash_attention_varlen_v4(*args, **kwargs):
        """TND varlen FlashAttention via aclnn V4; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_flash_attention_varlen_v4 is MindSpore-only: it exists to reach aclnn V4's "
            "softmaxOutLayout, which torch_npu's FA wrapper does not expose."
        )

    @staticmethod
    def npu_mhc_post(*args, **kwargs):
        """NPU MHC post-processing operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_mhc_post is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_mhc_pre_sinkhorn(*args, **kwargs):
        """NPU MHC pre-Sinkhorn operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_mhc_pre_sinkhorn is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_mhc_pre_clamp_sinkhorn(*args, **kwargs):
        """NPU MHC pre-clamp-Sinkhorn operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_mhc_pre_clamp_sinkhorn is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_mhc_pre_cmhc(*args: Any, **kwargs: Any) -> Any:
        """NPU MHC pre-CMHC operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_mhc_pre_cmhc is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_situ_glu(*args: Any, **kwargs: Any) -> Any:
        """NPU SiTU-GLU operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_situ_glu is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_index_pool_dense_kl_teacher_block(*args: Any, **kwargs: Any) -> Any:
        """Report that the pooled Dense KL binding requires MindSpore."""
        raise NotImplementedError("npu_index_pool_dense_kl_teacher_block requires the MindSpore backend.")

    @staticmethod
    def npu_index_pool_sparse_teacher(*args: Any, **kwargs: Any) -> Any:
        """Report that the sparse Teacher requires MindSpore."""
        raise NotImplementedError("npu_index_pool_sparse_teacher requires the MindSpore backend.")

    @staticmethod
    def npu_pool_key_indexer(*args: Any, **kwargs: Any) -> Any:
        """Report that this local vendor binding is only registered on MindSpore."""
        raise NotImplementedError("npu_pool_key_indexer requires the MindSpore backend.")

    @staticmethod
    def npu_lightning_indexer(*args, **kwargs):
        """NPU lightning indexer operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_lightning_indexer is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_lightning_indexer_enhance(*args, **kwargs):
        """NPU enhanced lightning indexer operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_lightning_indexer_enhance is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_sparse_flash_mla(*args, **kwargs):
        """NPU sparse flash MLA operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_sparse_flash_mla is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_sparse_flash_mla_grad(*args, **kwargs):
        """NPU sparse flash MLA backward kernel; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_sparse_flash_mla_grad is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_sparse_lightning_indexer_kl_loss_grad(*args, **kwargs):
        """NPU sparse lightning indexer KL loss grad operator; not supported on PyTorch."""
        raise NotImplementedError(
            "npu_sparse_lightning_indexer_kl_loss_grad is not supported "
            "on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda(*args, **kwargs):
        """Differentiable Chunk KDA is available only on the MindSpore platform."""
        raise NotImplementedError(
            "npu_chunk_kda is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_fwd_prepare(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA forward preparation; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_fwd_prepare is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_pre_process_fwd(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA forward preprocessing; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_pre_process_fwd is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_fwd_h(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA state scan; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_fwd_h is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_fwd_finalize(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA forward finalization; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_fwd_finalize is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_bwd_prepare(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA backward preparation; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_bwd_prepare is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_pre_process_bwd(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA backward preprocessing; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_pre_process_bwd is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_bwd_dhu(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA state-gradient scan; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_bwd_dhu is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_bwd_finalize(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA backward finalization; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_bwd_finalize is not supported on the PyTorch platform."
        )

    @staticmethod
    def npu_chunk_kda_merge_fwd_bwd(*args: Any, **kwargs: Any) -> Any:
        """Chunk KDA forward/backward state merge; MindSpore Ascend only."""
        raise NotImplementedError(
            "npu_chunk_kda_merge_fwd_bwd is not supported on the PyTorch platform."
        )
