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
"""Retain shared CP execution with model-owned Pangu parameter construction."""

from __future__ import annotations

from typing import Any, Callable

from hyper_parallel.components.modules.attention.multi_latent_attention.cp_multi_latent_attention import (
    CPMultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.cp_deepseek_sparse_attention import (
    CPDeepseekSparseAttentionModule,
)

from .attention import (
    OpenPanguV2MultiLatentAttentionModule, OpenPanguV2DeepseekSparseAttentionModule,
)


class OpenPanguV2CPMultiLatentAttentionModule(OpenPanguV2MultiLatentAttentionModule, CPMultiLatentAttentionModule):
    """Inherit CP transport and Pangu construction without duplicating either algorithm."""

    def __init__(
        self, *, config: Any, layer_idx: int | None = None,
        module_fqn: str = "", context: Any = None, strategy: str = "expanded_ulysses", overlap: bool = False,
        ulysses_degree: int | None = None, kv_exchange: str = "all_gather",
        rotary_fn: Callable | None = None, attention_interface: Callable | None = None,
    ) -> None:
        """Keep the model layer index while sharing CP construction and execution."""
        # Enter CP initialization after the model config hooks in the MRO, so its
        # internal source-module argument goes directly to the shared MLA base.
        CPMultiLatentAttentionModule.__init__(
            self, config=config, layer_idx=layer_idx, module_fqn=module_fqn, context=context,
            strategy=strategy, overlap=overlap, ulysses_degree=ulysses_degree, kv_exchange=kv_exchange,
            rotary_fn=rotary_fn, attention_interface=attention_interface,
        )


class OpenPanguV2CPDeepseekSparseAttentionModule(CPDeepseekSparseAttentionModule,
                                               OpenPanguV2DeepseekSparseAttentionModule):
    """Inherit CP sparse stages and Pangu construction without duplicating forward math."""
