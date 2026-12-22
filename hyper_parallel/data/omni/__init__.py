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
"""Unified image, video, and audio data facade."""

from hyper_parallel.data.omni.omni_transform import (
    AutoProcessorTransform,
    OmniDataTransform,
    build_auto_processor,
)
from hyper_parallel.data.omni.build_dataset import (
    build_online_omni_iterable_dataset,
    build_online_omni_mapping_dataset,
)

__all__ = [
    "AutoProcessorTransform",
    "OmniDataTransform",
    "build_auto_processor",
    "build_online_omni_iterable_dataset",
    "build_online_omni_mapping_dataset",
]
