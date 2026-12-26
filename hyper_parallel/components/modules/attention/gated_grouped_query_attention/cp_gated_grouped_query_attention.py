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
"""Gated GQA reuses CP transport and applies its mandatory gate to restored tokens."""

from __future__ import annotations

from typing import Any

from torch import nn

from ..grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule, RingCPGroupedQueryAttentionModule,
)
from ..grouped_query_attention.grouped_query_attention_family import _gqa_cp_options, _gqa_member_config
from .gated_grouped_query_attention import GatedGroupedQueryAttentionModule


class CPGatedGroupedQueryAttentionModule(CPGroupedQueryAttentionModule, GatedGroupedQueryAttentionModule):
    """Combine CP operand stages with the gated member's projection and output math.

    The Q/gate projection is already fused: there is no independent gate GEMM
    to schedule as in Kimi MLA. The gate stays token-local and is applied after
    output restoration; CP communication scheduling is shared with ordinary GQA.
    """


class RingCPGatedGroupedQueryAttentionModule(
    RingCPGroupedQueryAttentionModule, GatedGroupedQueryAttentionModule,
):
    """Gated GQA Ring member reusing Ring scheduling and gated projection math."""


def build_cp_gated_grouped_query_attention(*, module: nn.Module | None = None,
                                            config: Any = None, module_fqn: str = "",
                                            context: Any = None,
                                            ulysses_cp_size: int | None = None,
                                            ulysses_cp_strategy: str | None = None,
                                            kv_cp_size: int | None = None, kv_cp_strategy: str | None = None,
                                            ring_cp_size: int | None = None, ring_cp_strategy: str | None = None,
                                            ring_cp_load_balance: bool | str | None = None,
                                            cp_comm_overlap: bool | None = None,
                                            prune_documents: bool | None = None) -> nn.Module:
    """Construct the ordinary or Ring gated GQA CP member from CP factors."""
    config = _gqa_member_config(
        config, module, ulysses_cp_size=ulysses_cp_size, ulysses_cp_strategy=ulysses_cp_strategy,
        kv_cp_size=kv_cp_size, kv_cp_strategy=kv_cp_strategy,
        ring_cp_size=ring_cp_size, ring_cp_strategy=ring_cp_strategy,
        ring_cp_load_balance=ring_cp_load_balance, cp_comm_overlap=cp_comm_overlap,
        prune_documents=prune_documents,
    )
    options = _gqa_cp_options(config)
    member = (RingCPGatedGroupedQueryAttentionModule
              if options["ring_cp_size"] > 1 else CPGatedGroupedQueryAttentionModule)
    return member(config=config, module=module, module_fqn=module_fqn, context=context)
