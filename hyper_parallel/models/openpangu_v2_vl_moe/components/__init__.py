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
"""Model-owned building blocks used to assemble the shared-component multimodal model."""

from .loss import compute_mtp_loss
from .mhc import OpenPanguV2MhcPostProcess, OpenPanguV2MhcPostProcessModule
from .rotary import MultimodalRotaryEmbedding
from .scale import OpenPanguV2Scale
from .vision import (
    OpenPanguV2VLPatchMerger, OpenPanguVisionPatchEmbed, ProjectionSingle,
    OpenPanguVisionPatchEmbedding, OpenPanguVisionProjection, OpenPanguVisionMergerLinear,
)
from .vision_rotary import OpenPanguVideoRotaryEmbedding3D, OpenPanguVisionRotaryEmbedding

__all__ = [
    "compute_mtp_loss",
    "MultimodalRotaryEmbedding",
    "OpenPanguV2MhcPostProcess",
    "OpenPanguV2MhcPostProcessModule",
    "OpenPanguV2Scale",
    "OpenPanguV2VLPatchMerger",
    "OpenPanguVisionPatchEmbed",
    "OpenPanguVisionPatchEmbedding",
    "OpenPanguVisionProjection",
    "OpenPanguVisionMergerLinear",
    "ProjectionSingle",
    "OpenPanguVideoRotaryEmbedding3D",
    "OpenPanguVisionRotaryEmbedding",
]
