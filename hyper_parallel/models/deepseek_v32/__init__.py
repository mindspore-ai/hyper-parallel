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

from typing import Any, Optional

from torch import nn

from hyper_parallel import models


def from_pretrained(
    *,
    experimental_attention_variant: str = "dsa",
    dsa_layerwise_indexer_backward: bool = False,
    config_overrides: Optional[dict[str, Any]] = None,
    **kwargs: Any,
) -> nn.Module:
    """Build the V3.2 recipe with model-level DSA options."""
    if experimental_attention_variant != "dsa":
        raise ValueError("This V3.2 recipe requires experimental_attention_variant=dsa")
    overrides = dict(config_overrides or {})
    overrides["dsa_layerwise_indexer_backward"] = dsa_layerwise_indexer_backward
    return models.HyperAutoModelForCausalLM.from_pretrained(config_overrides=overrides, **kwargs)
