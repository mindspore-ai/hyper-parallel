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
"""MiniCPM-o 4.5 module replacements onto the generic high-performance modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.models.replacement import module_replacement

__all__ = ["replace_minicpmo_text_attention"]


@module_replacement
def replace_minicpmo_text_attention(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> nn.Module:
    """Replace a MiniCPM-o Qwen3 text attention and its Q/K norms together.

    The generic ``GroupedQueryAttention`` keeps the source ``q_norm``/``k_norm``
    children. Replacing them separately through ``plan_overrides`` is rejected
    because the replacement planner cannot select a module and its descendant in
    one plan, so this model-local factory wraps them as nested RMSNorm modules
    while preserving the source attention projection and norm parameter identity.

    Args:
        module: Source ``Qwen3Attention`` with ``q_proj``/``k_proj``/``v_proj``/``o_proj``
            and optional direct-scale ``q_norm``/``k_norm`` children.
        module_fqn: Fully qualified source attention name supplied by replacement.
        context: Replacement context supplied by the framework.

    Returns:
        A ``GroupedQueryAttention`` replacement whose Q/K norms use the generic
        high-performance ``RMSNorm`` module.
    """
    # Lazy: the modules/functional packages may load NPU-only backends.
    from hyper_parallel.components.modules import GroupedQueryAttention, RMSNorm  # pylint: disable=C0415

    attention = GroupedQueryAttention(
        module=module,
        module_fqn=module_fqn,
        context=context,
    )
    for name in ("q_norm", "k_norm"):
        norm = getattr(attention, name, None)
        if norm is not None:
            setattr(
                attention,
                name,
                RMSNorm(
                    module=norm,
                    module_fqn=f"{module_fqn}.{name}",
                    context=context,
                ),
            )
    return attention
