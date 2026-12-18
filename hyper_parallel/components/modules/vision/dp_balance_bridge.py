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
"""Model-neutral Encoder-DP rebalance bridge for :class:`PluggableVisionModule`."""

from __future__ import annotations

from torch import Tensor, nn

from hyper_parallel.components.modules.vision.interface import (
    PluggableVisionModule,
    VisionModalityOutput,
)
from hyper_parallel.components.modules.vision.projector import (
    compute_image_token_count,
    compute_merged_grid_hw,
)
from hyper_parallel.distributed.encoder_parallel.contracts import DPEncoderBalanceAdapterSpec


class Siglip2DPBalanceBridge:
    """Bind one mounted :class:`PluggableVisionModule` to :class:`DPEncoderBalanceRuntime`."""

    input_fields = ("pixel_values", "image_grid_hw")

    def __init__(self, model: nn.Module, *, prefix: str = "model.visual") -> None:
        """Locate and bind the pluggable vision composite at ``prefix``."""
        module_by_fqn = dict(model.named_modules())
        visual = module_by_fqn.get(prefix)
        if not isinstance(visual, PluggableVisionModule):
            raise ValueError(
                f"expected a PluggableVisionModule at {prefix!r}, got {type(visual).__name__}"
            )
        self.vision_module = visual
        self.prefix = prefix

    def compute_merged_grid(self, height: int, width: int) -> tuple[int, int]:
        """Return post-projector ``(out_h, out_w)`` grid size for one image."""
        proj_cfg = self.vision_module.config.projector
        return compute_merged_grid_hw(
            height,
            width,
            proj_cfg.spatial_merge_size,
            allow_spatial_pad=proj_cfg.allow_spatial_pad,
        )

    def compute_output_rows(self, height: int, width: int) -> int:
        """Return exact LLM token row count produced for one image grid."""
        proj_cfg = self.vision_module.config.projector
        return compute_image_token_count(
            height,
            width,
            proj_cfg.spatial_merge_size,
            use_image_newline=proj_cfg.use_image_newline,
            allow_spatial_pad=proj_cfg.allow_spatial_pad,
        )

    def estimate_work_cost(self, height: int, width: int) -> float:
        """Estimate vision transformer matrix FLOPs for one ``(height, width)`` image."""
        num_patches = height * width
        tower = self.vision_module.vision_tower
        if hasattr(tower, "estimate_image_flops"):
            return float(tower.estimate_image_flops(num_patches))
        return float(num_patches * num_patches)

    @staticmethod
    def make_output(
        *,
        features: Tensor,
        image_token_counts: tuple[int, ...],
        merged_grid_hw: tuple[tuple[int, int], ...],
        grad_anchor: Tensor | None = None,
    ) -> VisionModalityOutput:
        """Construct the standardized vision modality output."""
        return VisionModalityOutput(
            features=features,
            image_token_counts=image_token_counts,
            merged_grid_hw=merged_grid_hw,
            grad_anchor=grad_anchor,
        )


def build_siglip2_encoder_parallel_spec(prefix: str = "model.visual") -> DPEncoderBalanceAdapterSpec:
    """Create a reusable :class:`DPEncoderBalanceAdapterSpec` for any host model."""
    def _bind(model: nn.Module) -> Siglip2DPBalanceBridge:
        return Siglip2DPBalanceBridge(model, prefix=prefix)

    return DPEncoderBalanceAdapterSpec(
        isolated_subtrees=(prefix,),
        bind=_bind,
    )


__all__ = [
    "Siglip2DPBalanceBridge",
    "build_siglip2_encoder_parallel_spec",
]
