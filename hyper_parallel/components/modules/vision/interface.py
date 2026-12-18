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
"""Pluggable vision registry, composite vision module, and embedding merge helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils import _pytree

from hyper_parallel.components.modules.vision.config import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
)
from hyper_parallel.components.modules.vision.projector import (
    PerceptionConvProjector,
    compute_image_token_count,
)
from hyper_parallel.components.modules.vision.siglip2_encoder import (
    Siglip2VisionTransformer,
    normalize_grid_hw,
)


VISION_TOWER_REGISTRY: dict[str, Callable[[Any], nn.Module]] = {}
VISION_PROJECTOR_REGISTRY: dict[str, Callable[[int, Any], nn.Module]] = {}


def register_vision_tower(name: str, factory: Callable[[Any], nn.Module], *, overwrite: bool = False) -> None:
    """Register a pluggable vision tower builder under ``name``."""
    if not isinstance(name, str) or not name:
        raise ValueError("vision tower registry name must be a non-empty string")
    if name in VISION_TOWER_REGISTRY and not overwrite:
        raise ValueError(f"vision tower {name!r} is already registered")
    VISION_TOWER_REGISTRY[name] = factory


def register_vision_projector(
    name: str,
    factory: Callable[[int, Any], nn.Module],
    *,
    overwrite: bool = False,
) -> None:
    """Register a pluggable vision projector builder under ``name``."""
    if not isinstance(name, str) or not name:
        raise ValueError("vision projector registry name must be a non-empty string")
    if name in VISION_PROJECTOR_REGISTRY and not overwrite:
        raise ValueError(f"vision projector {name!r} is already registered")
    VISION_PROJECTOR_REGISTRY[name] = factory


@dataclass(frozen=True)
class VisionModalityOutput:
    """Standardized output returned by :class:`PluggableVisionModule`."""

    features: Tensor
    image_token_counts: tuple[int, ...]
    merged_grid_hw: tuple[tuple[int, int], ...]
    grad_anchor: Tensor | None = None


_pytree.register_pytree_node(
    VisionModalityOutput,
    lambda out: ([out.features, out.grad_anchor], (out.image_token_counts, out.merged_grid_hw)),
    lambda values, ctx: VisionModalityOutput(
        features=values[0],
        image_token_counts=ctx[0],
        merged_grid_hw=ctx[1],
        grad_anchor=values[1],
    ),
)


def _module_has_trainable_params(module: nn.Module) -> bool:
    """Return True when at least one parameter in ``module`` requires gradients."""
    return any(param.requires_grad for param in module.parameters())


class PluggableVisionModule(nn.Module):
    """Decoupled, pluggable vision composite owning ``vision_tower`` and ``projector``.

    Mount this module at ``model.visual`` on any host LLM. The two child subtrees
    (``vision_tower`` and ``projector``) stay structurally disjoint so freezing,
    FSDP2 unit wrapping, activation checkpointing, and checkpoint weight mapping
    never cross modality boundaries.
    """

    def __init__(
        self,
        config: Siglip2VisionConfig,
        vision_tower: nn.Module,
        projector: nn.Module,
    ) -> None:
        """Bind a constructed vision tower and bridge projector under one facade."""
        super().__init__()
        self.config = config
        self.vision_tower = vision_tower
        self.projector = projector

    @property
    def output_hidden_size(self) -> int:
        """Return projected embedding dimension aligned with the host LLM."""
        return int(self.projector.output_hidden_size)

    @property
    def patch_size(self) -> int:
        """Return vision patch edge length ``P``."""
        return int(self.config.patch_size)

    @property
    def num_channels(self) -> int:
        """Return input image channel count."""
        return int(self.config.num_channels)

    @property
    def spatial_merge_size(self) -> int:
        """Return projector spatial downsampling factor ``s``."""
        return int(self.config.projector.spatial_merge_size)

    def has_trainable_params(self) -> bool:
        """Return whether either the vision tower or projector has trainable weights."""
        return _module_has_trainable_params(self.vision_tower) or _module_has_trainable_params(self.projector)

    def train(self, mode: bool = True) -> "PluggableVisionModule":
        """Toggle training mode while keeping fully frozen visual subtrees in eval mode."""
        super().train(mode)
        if mode:
            if not _module_has_trainable_params(self.vision_tower):
                self.vision_tower.eval()
            if not _module_has_trainable_params(self.projector):
                self.projector.eval()
        return self

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize both vision tower and projector using their native contracts."""
        if hasattr(self.vision_tower, "init_weights"):
            self.vision_tower.init_weights()
        if hasattr(self.projector, "init_weights"):
            self.projector.init_weights()

    def make_dummy_inputs(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, tuple[tuple[int, int], ...]]:
        """Create one minimal valid ``(s, s)`` zero-patch image for FSDP synchronization."""
        merge_s = self.spatial_merge_size
        dummy_pixels = torch.zeros(
            (merge_s * merge_s, self.num_channels, self.patch_size, self.patch_size),
            dtype=dtype,
            device=device,
        )
        return dummy_pixels, ((merge_s, merge_s),)

    def forward_local(
        self,
        pixel_values: Tensor,
        image_grid_hw: Tensor | Sequence[Sequence[int]],
    ) -> tuple[Tensor, tuple[tuple[int, int], ...]]:
        """Run local ``vision_tower -> projector`` with freeze-aware ``no_grad`` scoping.

        Args:
            pixel_values: Packed RGB patches ``[total_patches, C_in, P, P]``.
            image_grid_hw: Per-image ``(grid_h, grid_w)`` pairs.

        Returns:
            Projected visual rows ``[total_out_tokens, H_llm]`` and per-image merged grids.
        """
        grid_hw = normalize_grid_hw(image_grid_hw)
        tower_trainable = _module_has_trainable_params(self.vision_tower)
        projector_trainable = _module_has_trainable_params(self.projector)

        if tower_trainable:
            vision_features = self.vision_tower(pixel_values, grid_hw)
        else:
            # Skip activation capture and checkpoint replay when the vision tower is frozen.
            with torch.no_grad():
                vision_features = self.vision_tower(pixel_values, grid_hw)

        if tower_trainable or projector_trainable:
            # Keep autograd active whenever tower OR projector is trainable so gradients
            # can still flow through a frozen projector back into a trainable vision tower.
            return self.projector(vision_features, grid_hw)

        with torch.no_grad():
            return self.projector(vision_features, grid_hw)

    def _infer_device_and_dtype(self, pixel_values: Tensor | None) -> tuple[torch.device, torch.dtype]:
        """Infer execution device and floating dtype without triggering host-device sync."""
        first_param = next(self.parameters(), None)
        if pixel_values is not None:
            return pixel_values.device, pixel_values.dtype
        if first_param is not None:
            return first_param.device, first_param.dtype
        return torch.device("cpu"), torch.float32

    def forward(
        self,
        pixel_values: Tensor | None = None,
        image_grid_hw: Tensor | Sequence[Sequence[int]] | None = None,
        *,
        encoder_parallel_plan: Any | None = None,
        force_dummy_on_empty: bool = False,
        fsdp_group: Any | None = None,
    ) -> VisionModalityOutput:
        """Encode and project images locally or via an attached Encoder-DP balance plan.

        Args:
            pixel_values: Packed patches ``[total_patches, C_in, P, P]`` or ``None``.
            image_grid_hw: Per-image ``(grid_h, grid_w)`` pairs or ``None``.
            encoder_parallel_plan: Optional deferred cross-DP Encoder-DP balance plan.
            force_dummy_on_empty: Execute one zero-anchored dummy visual pass even when
                every rank has zero images (required when the language tower is frozen).
            fsdp_group: Optional process group used to align empty-image ranks under FSDP
                when ``encoder_parallel_plan`` is ``None``.

        Returns:
            :class:`VisionModalityOutput` carrying aligned LLM visual embeddings and
            an optional zero-valued gradient anchor.
        """
        if encoder_parallel_plan is not None:
            return encoder_parallel_plan.execute(
                self,
                pixel_values,
                image_grid_hw,
                force_dummy_on_empty=force_dummy_on_empty,
            )

        has_pixels = pixel_values is not None and pixel_values.numel() > 0
        has_grids = image_grid_hw is not None and (
            image_grid_hw.numel() > 0 if isinstance(image_grid_hw, Tensor) else len(image_grid_hw) > 0
        )
        if has_pixels != has_grids:
            raise ValueError(
                "pixel_values and image_grid_hw must both be provided or both be empty/None"
            )

        device, dtype = self._infer_device_and_dtype(pixel_values if has_pixels else None)
        global_active = has_pixels
        if self.config.sync_empty_vision_rank and dist.is_initialized():
            active_flag = torch.tensor([int(has_pixels)], dtype=torch.int64, device=device)
            dist.all_reduce(active_flag, op=dist.ReduceOp.MAX, group=fsdp_group)
            global_active = bool(active_flag.item())

        if not global_active and not force_dummy_on_empty:
            return VisionModalityOutput(
                features=torch.empty((0, self.output_hidden_size), dtype=dtype, device=device),
                image_token_counts=(),
                merged_grid_hw=(),
                grad_anchor=None,
            )

        if not has_pixels:
            dummy_pixels, dummy_hw = self.make_dummy_inputs(device, dtype)
            dummy_feats, _ = self.forward_local(dummy_pixels, dummy_hw)
            anchor = dummy_feats.sum() * 0.0 if dummy_feats.requires_grad else None
            return VisionModalityOutput(
                features=dummy_feats.new_empty((0, self.output_hidden_size)),
                image_token_counts=(),
                merged_grid_hw=(),
                grad_anchor=anchor,
            )

        grid_hw = normalize_grid_hw(image_grid_hw)
        features, merged_grids = self.forward_local(pixel_values, grid_hw)
        token_counts = tuple(
            compute_image_token_count(
                height,
                width,
                self.spatial_merge_size,
                use_image_newline=self.config.projector.use_image_newline,
                allow_spatial_pad=self.config.projector.allow_spatial_pad,
            )
            for height, width in grid_hw
        )
        return VisionModalityOutput(
            features=features,
            image_token_counts=token_counts,
            merged_grid_hw=merged_grids,
            grad_anchor=None,
        )


def build_vision_module(raw_vision_config: Any, *, llm_hidden_size: int) -> PluggableVisionModule:
    """Construct a pluggable vision composite from a config dict or dataclass.

    Args:
        raw_vision_config: Mapping, HF config-like object, or :class:`Siglip2VisionConfig`.
        llm_hidden_size: Host language model hidden width ``H_llm``.

    Returns:
        Constructed :class:`PluggableVisionModule`.

    Raises:
        ValueError: If the requested ``vision_arch`` or ``projector_type`` is unregistered.
    """
    config = Siglip2VisionConfig.from_any(raw_vision_config, llm_hidden_size=llm_hidden_size)
    tower_factory = VISION_TOWER_REGISTRY.get(config.vision_arch)
    if tower_factory is None:
        raise ValueError(
            f"unregistered vision_arch={config.vision_arch!r}; available={sorted(VISION_TOWER_REGISTRY)}"
        )
    projector_type = config.projector.projector_type
    projector_factory = VISION_PROJECTOR_REGISTRY.get(projector_type)
    if projector_factory is None:
        raise ValueError(
            f"unregistered projector_type={projector_type!r}; available={sorted(VISION_PROJECTOR_REGISTRY)}"
        )
    vision_tower = tower_factory(config)
    projector = projector_factory(config.hidden_size, config.projector)
    return PluggableVisionModule(config=config, vision_tower=vision_tower, projector=projector)


def merge_visual_embeddings(
    inputs_embeds: Tensor,
    input_ids: Tensor,
    visual_features: Tensor,
    image_token_id: int,
    *,
    grad_anchor: Tensor | None = None,
    validate_counts: bool = True,
) -> Tensor:
    """Replace ``image_token_id`` positions in ``inputs_embeds`` with projected visual rows.

    Args:
        inputs_embeds: Text embeddings of shape ``[B, S, H_llm]``.
        input_ids: Token IDs of shape ``[B, S]``.
        visual_features: Projected visual rows of shape ``[N_vis, H_llm]``.
        image_token_id: Placeholder token ID replaced by visual features.
        grad_anchor: Optional zero-valued scalar keeping autograd connected on empty-image ranks.
        validate_counts: Verify exact equality between placeholder count and ``N_vis``.

    Returns:
        Merged embeddings of shape ``[B, S, H_llm]``.

    Raises:
        ValueError: If visual feature width or placeholder token count does not match.
    """
    if visual_features.ndim != 2 or visual_features.shape[1] != inputs_embeds.shape[-1]:
        raise ValueError(
            f"visual_features must have shape [N_vis, {inputs_embeds.shape[-1]}], "
            f"got {tuple(visual_features.shape)}"
        )
    mask = input_ids.eq(image_token_id)
    if visual_features.shape[0] == 0:
        if validate_counts and bool(mask.any().item()):
            placeholder_count = int(mask.sum().item())
            raise ValueError(
                f"input_ids contains {placeholder_count} image placeholders (id={image_token_id}) "
                "but visual_features is empty"
            )
        if grad_anchor is not None:
            return inputs_embeds + grad_anchor.to(dtype=inputs_embeds.dtype) * 0.0
        return inputs_embeds

    if validate_counts:
        placeholder_count = int(mask.sum().item())
        if placeholder_count != visual_features.shape[0]:
            raise ValueError(
                f"image placeholder count ({placeholder_count}) does not match "
                f"visual_features rows ({visual_features.shape[0]})"
            )
    merged = inputs_embeds.clone()
    expanded_mask = mask.unsqueeze(-1).expand_as(merged)
    merged = merged.masked_scatter(expanded_mask, visual_features.to(dtype=merged.dtype))
    if grad_anchor is not None:
        merged = merged + grad_anchor.to(dtype=merged.dtype) * 0.0
    return merged


# Register built-in HY4-Flash SigLIP2 tower and Perception Conv2d projector.
register_vision_tower("siglip2", Siglip2VisionTransformer)
register_vision_projector("perception_conv", PerceptionConvProjector)


__all__ = [
    "PerceptionProjectorConfig",
    "PluggableVisionModule",
    "Siglip2VisionConfig",
    "VISION_PROJECTOR_REGISTRY",
    "VISION_TOWER_REGISTRY",
    "VisionModalityOutput",
    "build_vision_module",
    "merge_visual_embeddings",
    "register_vision_projector",
    "register_vision_tower",
]
