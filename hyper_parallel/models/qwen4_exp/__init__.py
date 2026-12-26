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
"""Qwen4 Exp model integration package."""
# pylint: disable=undefined-all-variable

from importlib import import_module
from typing import Any

__all__ = [
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "Qwen4ExpPreTrainedModel",
    "Qwen4ExpTextModel",
    "Qwen4ExpVisionModel",
    "get_adapter_spec",
    "load_model",
]


def get_adapter_spec() -> Any:
    """Return the Qwen4 Exp multimodal adapter specification through the shared registry."""
    from hyper_parallel.models.registry import get_model_adapter  # pylint: disable=import-outside-toplevel

    return get_model_adapter("qwen4_exp")


def _load_model_class(name: str) -> type:
    """Keep registration usable without importing the optional HF architecture."""
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".modeling_qwen4_exp", __name__), name)


__getattr__ = _load_model_class
