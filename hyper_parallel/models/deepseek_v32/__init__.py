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
"""DeepSeek-V3.2 model family package."""

from typing import Optional

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import get_model_adapter


def get_adapter_spec() -> Optional[ModelAdapterSpec]:
    """Return this family's lazily discovered registration information."""
    return get_model_adapter("deepseek_v32")


__all__ = ["get_adapter_spec"]
