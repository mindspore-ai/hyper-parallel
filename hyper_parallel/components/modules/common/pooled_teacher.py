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
"""Parameter-free teacher boundary for the standard checkpoint save/swap policy."""
from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan
from hyper_parallel.components.ops.impl.pooled_indexer_kl import sparse_block_teacher


class PooledBlockTeacher(nn.Module):
    """Expose only detached block probabilities to activation lifecycle management.

    This boundary must exclude neither the main attention nor the KL gradient
    kernel: their saved tensors are much larger than the teacher probabilities.
    """

    @torch.no_grad()
    def forward(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                indices: torch.Tensor, *, pool_size: int, scale: float,
                sequence_layout: CSATNDPlan | None = None,
                head_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor:
        """Return [B,local_Q,selected_blocks] probabilities with no input graph.

        Args:
            query: Main queries, including absorbed KPool queries.
            key: Original-token main keys, not the pooled indexer bank.
            lse: Main-attention logsumexp, including the forced tail.
            indices: Selected complete-block IDs; negative entries are padding.
            pool_size: Original tokens per selected block.
            scale: Main-attention score scale.
            sequence_layout: Document lengths and local-query offsets.
            head_reduce: Optional TP sum of raw teacher masses before normalization.
        """
        return sparse_block_teacher(query, key, lse, indices, pool_size=pool_size, scale=scale,
                                    sequence_layout=sequence_layout, head_reduce=head_reduce)
