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
"""GLM-5.3-Flash training model with optional Transformers dependencies."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .modeling_glm5_next import Glm5NextForConditionalGeneration

TRAINING_ARCHITECTURE = "Glm5NextForConditionalGeneration"
__all__ = ["Glm5NextForConditionalGeneration"]


def __getattr__(name: str) -> Any:
    """Resolve the HF model only when explicitly requested."""
    if name == TRAINING_ARCHITECTURE:
        return getattr(import_module(".modeling_glm5_next", __name__), name)
    raise AttributeError(name)
