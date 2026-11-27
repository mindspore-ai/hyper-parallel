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
"""OpenPangu V2 VL MoE with lazy, standalone model exports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {'OpenPanguV2VL': '.modeling_openpangu_vl',
            'OpenPanguV2ForCausalLM': '.modeling_openpangu_v2',
            'OpenPanguV2Model': '.modeling_openpangu_v2',
            'OpenPanguV2VLConfig': '.configuration_openpangu_v2vl',
            'OpenPanguV2VLTextConfig': '.configuration_openpangu_v2vl',
            'OpenPanguV2VLVisionConfig': '.configuration_openpangu_v2vl'}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Import a model or configuration class on first use."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
