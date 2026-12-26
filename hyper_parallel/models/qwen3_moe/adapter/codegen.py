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
"""Codegen source rendering for Qwen3-MoE replacements."""

from typing import Any, Callable

from hyper_parallel.codegen.inline.component_source import render_component_source
from hyper_parallel.codegen.inline.expansion import ExpandedSource


def render_replacement_source(component: type, *, interface: Callable[..., Any]) -> ExpandedSource:
    """Render the selected attention component and its kernel interface.

    Args:
        component: Attention module class selected by the replacement factory.
        interface: Attention kernel entry point to expand into the generated source.

    Returns:
        The generated Python source and its required imports.
    """
    return render_component_source(component, interface=interface)


__all__ = ["render_replacement_source"]
