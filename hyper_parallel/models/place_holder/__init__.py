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
"""Pluggable SigLIP2 vision shell and adapter package for the 12B PlaceHolder model."""

from hyper_parallel.models.place_holder.configuration_place_holder_vl import PlaceHolderVLConfig
from hyper_parallel.models.place_holder.modeling_place_holder_vl import (
    PlaceHolderForConditionalGeneration,
    PlaceHolderVLModel,
    PlaceHolderVLOutput,
    register_place_holder_mtp_backbone,
    register_place_holder_text_backbone,
)

__all__ = [
    "PlaceHolderForConditionalGeneration",
    "PlaceHolderVLConfig",
    "PlaceHolderVLModel",
    "PlaceHolderVLOutput",
    "register_place_holder_mtp_backbone",
    "register_place_holder_text_backbone",
]
