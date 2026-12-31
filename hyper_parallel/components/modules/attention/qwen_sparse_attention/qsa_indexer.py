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
"""Model-specific differentiable index projections and causal pooled routing."""
from __future__ import annotations

from typing import Any


import torch
from torch import nn

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNorm

from hyper_parallel.components.csa_layout import CSATNDPlan

from hyper_parallel.components.ops import rope

from hyper_parallel.components.ops import pooled_indexer, select_block_routes
from hyper_parallel.core.activation_memory.api import checkpoint_exclude_wrapper
from hyper_parallel.components.modules.common.pooled_teacher import PooledBlockTeacher

from ..compressed_sparse_attention2.document_layout import document_ranges, document_pool_indices


class QSAIndexer(nn.Module):
    """Qwen QSA: mean raw K, then RMSNorm and block-start partial RoPE."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None) -> None:
        """Construct an independent indexer or preserve HF parameter objects."""
        super().__init__()
        self._selection_region = None
        self.teacher = PooledBlockTeacher()
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        if module is not None:
            if isinstance(module, QSAIndexer):
                self.n_heads, self.head_dim = module.n_heads, module.head_dim
                self.pool_size = module.pool_size
                self.topk = module.topk if isinstance(module, QSAIndexer) else module.token_budget
                kv_heads = 1
            else:
                self.n_heads, self.head_dim = module.index_n_heads, module.index_head_dim
                self.pool_size, self.topk = module.compress_ratio, module.token_budget
                kv_heads = module.index_kv_heads
            self.index_qk_proj = module.index_qk_proj
            self.q_layernorm, self.k_layernorm = module.q_layernorm, module.k_layernorm
            self.training = module.training
        else:
            self.n_heads, self.head_dim = config.indexer_n_heads, config.indexer_head_dim
            self.pool_size, self.topk = config.indexer_compress_ratio, config.indexer_budget
            kv_heads = config.indexer_kv_heads
            self.index_qk_proj = Linear.from_shape(
                config.hidden_size,
                (self.n_heads + 1) * self.head_dim,
                bias=False,
                name='indexer.index_qk_proj',
            )
            self.q_layernorm = OffsetRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
            self.k_layernorm = OffsetRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
        if kv_heads != 1:
            raise ValueError("QSA indexer requires one index KV head")
        validate_budget(self.pool_size, self.topk)

    def enable_selection_exclude(self) -> None:
        """Cache discrete routes in each checkpoint invocation, preserving KL recomputation."""
        if self._selection_region is None:
            # This parameter-free callable caches IDs only, never the indexer projections.
            object.__setattr__(self, "_selection_region", checkpoint_exclude_wrapper(select_block_routes))

    def select_blocks(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Select normally, or reuse this checkpoint invocation's block IDs during replay."""
        select = select_block_routes if self._selection_region is None else self._selection_region
        return select(*args, **kwargs)

    def project(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce differentiable index Q and raw K from detached backbone states."""
        if hidden_states.ndim != 3:
            raise ValueError("QSA hidden states must have shape [B,S,H]")
        query, key = self.project_raw(hidden_states)
        return self.prepare_query(query, position_embeddings), key

    def project_raw(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep Q/K in one GEMM; Q normalization and RoPE may run after bank communication starts."""
        qk = self.index_qk_proj(hidden_states.detach())
        return qk.split((self.n_heads * self.head_dim, self.head_dim), dim=-1)

    def prepare_query(self, query: torch.Tensor,
                      position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Normalize and rotate index queries independently of pooled keys."""
        projection_dtype = query.dtype
        query = self.q_layernorm(query.unflatten(-1, (self.n_heads, self.head_dim)))
        cos, sin = position_embeddings
        return rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2)).to(projection_dtype)

    def pool(
        self, key: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_layout: CSATNDPlan | None = None,
    ) -> torch.Tensor:
        """Pool complete document blocks; rotate at the FIRST token's position."""
        if sequence_layout is None:
            blocks = torch.arange(key.shape[0] // self.pool_size * self.pool_size,
                                  device=key.device).reshape(-1, self.pool_size)
        else:
            blocks = document_pool_indices(sequence_layout.k_lengths, self.pool_size, key.device)
        count = blocks.shape[0]
        pooled = key[blocks].float().mean(1)
        pooled = self.k_layernorm(pooled.to(key.dtype))
        if count == 0:
            return pooled.to(key.dtype)
        cos, sin = position_embeddings
        # A block key has one head. Keep that axis for the common fused RoPE ABI.
        block_cos = cos[blocks[:, 0]].unsqueeze(1)
        block_sin = sin[blocks[:, 0]].unsqueeze(1)
        return rope(pooled.unsqueeze(1), block_cos, block_sin).squeeze(1).to(key.dtype)

    @torch.no_grad()
    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor], *,
        actual_seq_len: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Select original-token routes without materializing the main attention mask."""
        cos, sin = position_embeddings
        batch, length = hidden_states.shape[:2]
        if cos.ndim != 3 or cos.shape[:2] != (batch, length) or sin.shape != cos.shape:
            raise ValueError("QSA position embeddings must have shape [B,S,rotary_dim]")
        query, key = self.project(hidden_states, position_embeddings)
        result = torch.full((batch, length, self.topk + self.pool_size - 1), -1,
                            device=hidden_states.device, dtype=torch.int32)
        for b, start, end in document_ranges(batch, length, actual_seq_len):
            pooled = self.pool(key[b, start:end], (cos[b, start:end], sin[b, start:end]))
            route = pooled_indexer(query[b, start:end], pooled, None,
                                  pool_size=self.pool_size, topk=self.topk)
            result[b, start:end] = torch.where(route >= 0, route + start, route)
        return result


def validate_budget(pool_size: int, topk: int) -> None:
    """Require whole positive pools within the token budget."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (pool_size, topk)):
        raise ValueError("pool size and token budget must be positive integers")
    if topk % pool_size:
        raise ValueError("token budget must be divisible by pool size")
