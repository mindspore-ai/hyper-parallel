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
"""Decoupled, pluggable HY4-Flash-style SigLIP2 vision tower and projector package."""

from hyper_parallel.components.modules.vision.config import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
)
from hyper_parallel.components.modules.vision.dp_balance_bridge import (
    Siglip2DPBalanceBridge,
    build_siglip2_encoder_parallel_spec,
)
from hyper_parallel.components.modules.vision.interface import (
    VISION_PROJECTOR_REGISTRY,
    VISION_TOWER_REGISTRY,
    PluggableVisionModule,
    VisionModalityOutput,
    build_vision_module,
    merge_visual_embeddings,
    register_vision_projector,
    register_vision_tower,
)
from hyper_parallel.components.modules.vision.policies import (
    configure_vision_activation_checkpointing,
    get_default_vlm_freeze_groups,
    get_vision_fsdp_excluded_subtrees,
    get_vision_fsdp_wrap_modules,
    order_vision_first_fsdp_units,
    validate_fsdp_only_parallelism,
)
from hyper_parallel.components.modules.vision.processor import (
    AnyResSiglip2ImageProcessor,
    collate_vision_fields,
)
from hyper_parallel.components.modules.vision.projector import (
    PerceptionConvProjector,
    VisionRMSNorm,
    compute_image_token_count,
    compute_merged_grid_hw,
)
from hyper_parallel.components.modules.vision.siglip2_encoder import (
    Siglip2Encoder,
    Siglip2EncoderLayer,
    Siglip2VisionAttention,
    Siglip2VisionEmbeddings,
    Siglip2VisionMLP,
    Siglip2VisionTransformer,
    normalize_grid_hw,
)

__all__ = [
    "AnyResSiglip2ImageProcessor",
    "PerceptionConvProjector",
    "PerceptionProjectorConfig",
    "PluggableVisionModule",
    "Siglip2DPBalanceBridge",
    "Siglip2Encoder",
    "Siglip2EncoderLayer",
    "Siglip2VisionAttention",
    "Siglip2VisionConfig",
    "Siglip2VisionEmbeddings",
    "Siglip2VisionMLP",
    "Siglip2VisionTransformer",
    "VISION_PROJECTOR_REGISTRY",
    "VISION_TOWER_REGISTRY",
    "VisionModalityOutput",
    "VisionRMSNorm",
    "build_siglip2_encoder_parallel_spec",
    "build_vision_module",
    "collate_vision_fields",
    "compute_image_token_count",
    "compute_merged_grid_hw",
    "configure_vision_activation_checkpointing",
    "get_default_vlm_freeze_groups",
    "get_vision_fsdp_excluded_subtrees",
    "get_vision_fsdp_wrap_modules",
    "merge_visual_embeddings",
    "normalize_grid_hw",
    "order_vision_first_fsdp_units",
    "register_vision_projector",
    "register_vision_tower",
    "validate_fsdp_only_parallelism",
]
