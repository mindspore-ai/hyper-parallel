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
"""Module-replacement declarations shared by the Qwen3.5 families."""

from typing import Any


def load_replacements() -> Any:
    """Return the gated linear-attention family used by every Qwen3.5 decoder.

    The provider is a module: the build pipeline reads ``get_replacement_rules``
    from it, so the component package stays the single source of truth for which
    source modules become which HyperParallel families.
    """
    from hyper_parallel.components.modules.attention import gated_delta_net  # pylint: disable=C0415
    return gated_delta_net


__all__ = ["load_replacements"]
