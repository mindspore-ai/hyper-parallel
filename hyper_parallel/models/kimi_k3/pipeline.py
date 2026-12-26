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
"""K3 pipeline endpoints and differentiable Attention Residual history."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from hyper_parallel.components.checkpoint.load_groups import LoadReport
from hyper_parallel.models.kimi_k3.components.vision import empty_media_inputs, project_media
from hyper_parallel.models.pipeline import PipelineAdapterSpec, PipelinePartition


def install_stage(model: nn.Module, partition: PipelinePartition) -> None:
    """Keep image fusion on the input stage and the objective on the output stage."""
    if partition.preprocess_replica and (model.vision_tower is None or model.mm_projector is None):
        raise ValueError("K3 MPipe requires both the vision tower and projector")
    decoder = model.language_model.model
    decoder.pipeline_partition = partition
    # Carry real media embeddings to the loss stage, which owns the lookahead exchange.
    decoder.carry_mtp_embeddings = model.language_model.mtp is not None
    if not partition.is_first:
        decoder.embed_tokens = None
    if not (partition.is_first or partition.preprocess_replica):
        model.vision_tower = model.mm_projector = None
    if not partition.is_last:
        decoder.norm = model.language_model.lm_head = None
        model.language_model.mtp = None
        if decoder.use_attn_residuals:
            decoder.output_attn_res = None


class _K3MPipeVision(nn.Module):
    """Execute the shared K3 vision path on the microbatch owner and replay it on stage zero."""

    # All images share one tower and projector call. Empty batches use one masked patch.
    supports_mpipe_dp = True

    def __init__(self, tower: nn.Module, projector: nn.Module, config: Any) -> None:
        super().__init__()
        self.tower = tower
        self.projector = projector
        self.config = config

    def take_inputs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Consume owner pixels while retaining decoder geometry and token indices."""
        pixels = batch.pop("pixel_values", None)
        grid = batch.get("image_grid_thw")
        if (pixels is None) != (grid is None):
            raise ValueError("K3 MPipe requires pixel_values and image_grid_thw together")
        if pixels is not None and pixels.ndim != 4:
            raise ValueError("K3 MPipe expects pixel_values shaped [patches, channels, height, width]")
        if pixels is None:
            pixels, grid = empty_media_inputs(self.config.vision_config, batch["input_ids"])
        return pixels.contiguous(), grid.to(pixels.device).contiguous()

    def forward(self, pixels: Tensor, grid: Tensor) -> Tensor:
        """Produce decoder-width features for a variable number of image or video patches."""
        return project_media(self.tower, self.projector, pixels, grid)


class _LocalChunks(nn.Module):
    """Expose the local execution roots under the original K3 checkpoint names."""

    def __init__(self, parts: tuple[nn.Module, ...], pp_group: dist.ProcessGroup) -> None:
        super().__init__()
        # The schedule calls each independent FSDP root. Registering the roots here
        # would introduce a second, chunk-prefixed name for every parameter.
        self.parts = parts
        first, last = parts[0], parts[-1]
        self.config = first.config
        self.mtp_weight = last.mtp_weight
        self._hp_pipeline_parameter_order = first._hp_pipeline_parameter_order
        self._hp_pipeline_partition = last.language_model.model.pipeline_partition
        self.language_model = lm = nn.Module()
        lm.model = decoder = nn.Module()
        decoder.embed_tokens = first.language_model.model.embed_tokens
        decoder.layers = nn.ModuleDict({
            key: layer for part in parts for key, layer in part.language_model.model.layers.items()
        })
        decoder.norm = last.language_model.model.norm
        decoder.output_attn_res = getattr(last.language_model.model, "output_attn_res", None)
        lm.lm_head = last.language_model.lm_head
        lm.mtp = last.language_model.mtp

        expected = [(name, param) for part in parts for name, param in part.named_parameters()]
        replica_keys = self._register_vision(first)
        expected = [(name, param) for name, param in expected if name not in replica_keys]
        owned = dict(self.named_parameters())
        if len(owned) != len(expected) or any(owned.get(name) is not param for name, param in expected):
            raise ValueError("K3 pipeline chunks must preserve unique global parameter names and identities")
        self._merge_load_reports(pp_group, replica_keys)

    def _register_vision(self, first: nn.Module) -> set[str]:
        """Move MPipe execution out of the decoder root, keeping one optimizer owner."""
        partition = first.language_model.model.pipeline_partition
        if partition.is_first:
            self.vision_tower, self.mm_projector = first.vision_tower, first.mm_projector
        if not partition.mpipe:
            return set()
        # Keep replicas accessible to the schedule without registering them on other ranks.
        self._visual_modules = (first.vision_tower, first.mm_projector)
        first.vision_tower = first.mm_projector = None
        if partition.is_first:
            return set()
        return {f"{name}.{key}" for name, module in zip(("vision_tower", "mm_projector"), self._visual_modules)
                for key in module.state_dict()}

    def _merge_load_reports(self, pp_group: dist.ProcessGroup, replica_keys: set[str]) -> None:
        """Report a source key as unused only when no stage of the pipeline consumed it."""
        reports = [getattr(part, "_hp_checkpoint_load_report", None) for part in self.parts]
        if all(report is None for report in reports):
            return
        if any(report is None for report in reports):
            raise ValueError("K3 pipeline chunks must use the same weight loading policy")
        unused = set.intersection(*(set(report.unexpected_keys) for report in reports))
        by_rank = [None] * dist.get_world_size(pp_group)
        dist.all_gather_object(by_rank, unused, group=pp_group)
        self._hp_checkpoint_load_report = LoadReport(
            loaded_keys=tuple(sorted({key for report in reports for key in report.loaded_keys} - replica_keys)),
            missing_keys=tuple(sorted({key for report in reports for key in report.missing_keys} - replica_keys)),
            unexpected_keys=tuple(sorted(set.intersection(*by_rank))),
        )
        # AttnRes renamings apply to every chunk. MLA and expert mappings are layer-scoped.
        conversions = {}
        for part in self.parts:
            for rule in getattr(part, "_weight_conversions", None) or ():
                conversions.setdefault((rule.scope_prefix, tuple(rule.target_patterns)), rule)
        self._weight_conversions = list(conversions.values())

    def build_mpipe_preprocess(self) -> nn.Module:
        """Reuse the visual modules after FSDP wrapping and checkpoint loading."""
        return _K3MPipeVision(*self._visual_modules, self.config)

    def train(self, mode: bool = True) -> nn.Module:
        """Propagate mode changes to the unregistered execution roots and visual replicas."""
        for part in self.parts:
            part.train(mode)
        if self._hp_pipeline_partition.mpipe and not hasattr(self, "vision_tower"):
            for module in self._visual_modules:
                module.train(mode)
        return super().train(mode)


def get_pipeline_spec() -> PipelineAdapterSpec:
    """Use the public contiguous decoder partitioner with global layer names."""
    return PipelineAdapterSpec("language_model.model.layers", install_stage, _LocalChunks)
