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

import torch
import torch.distributed as dist
from torch import Tensor, nn

from hyper_parallel.components.checkpoint.load_groups import LoadReport
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.kimi_k3.components.encoder_parallel import pack_mpipe_features
from hyper_parallel.models.kimi_k3.components.vision import prepare_media_inputs, project_media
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
    """Execute the shared K3 vision tower and projector on the microbatch owner."""

    # All images share one tower and projector call. Empty batches use one masked patch.
    supports_mpipe_dp = True
    # Each TP/CP rank can select its local token rows from the full projected images.
    supports_mpipe_replicated_vision = True
    # The visual FSDP units run outside the decoder roots and finalize before the PP sum.
    supports_mpipe_fsdp_owner_backward = True

    def __init__(self, tower: nn.Module, projector: nn.Module) -> None:
        super().__init__()
        # Retain the original paths for the encoder attention audit and vision bridge.
        self.vision_tower = tower
        self.mm_projector = projector
        self.mpipe_active = True

    def prepare_mpipe_step(self, batches: list[dict], mesh: MeshContext) -> None:
        """Agree on visual work across all microbatches before any owner runs."""
        if "encoder_parallel_plan" in batches[0]:
            # Each plan already includes the other DP replicas, even on non-owners.
            self.mpipe_active = any(batch["encoder_parallel_plan"].active for batch in batches)
            return
        # PP, TP and CP peers share the grids. Only DP replicas see different samples.
        self.mpipe_active = any(batch.get("image_grid_thw") is not None for batch in batches)
        if mesh.dp_size > 1:
            active = batches[0]["input_ids"].new_tensor(int(self.mpipe_active), dtype=torch.int32)
            dist.all_reduce(active, op=dist.ReduceOp.MAX, group=mesh.device_mesh["dp"].get_group())
            self.mpipe_active = self.mpipe_active or bool(active.item())

    def take_inputs(self, batch: dict) -> tuple[Tensor, ...]:
        """Consume local patches or the unsharded media bundle on the owner."""
        plan = batch.get("encoder_parallel_plan")
        if plan is not None:
            if plan.active:
                return (batch.pop("encoder_parallel_inputs").patches,)
            return (batch["input_ids"].new_zeros(1, dtype=torch.float32),)
        pixels, grid = prepare_media_inputs(
            self.vision_tower, batch["input_ids"], batch.pop("pixel_values", None), batch.get("image_grid_thw"),
        )
        return pixels.contiguous(), grid.to(pixels.device).contiguous()

    def forward(self, pixels: Tensor, grid: Tensor | None = None, *,
                encoder_parallel_plan: EncoderParallelPlan | None = None) -> Tensor:
        """Run the local encoder plan or project a complete image batch."""
        width = self.mm_projector.proj[-1].out_features
        if not self.mpipe_active or (encoder_parallel_plan is not None and not encoder_parallel_plan.active):
            return pixels.new_zeros(1, width)
        if encoder_parallel_plan is not None:
            return pack_mpipe_features(encoder_parallel_plan, pixels, width)
        return project_media(self.vision_tower, self.mm_projector, pixels, grid)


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

        partition = first.language_model.model.pipeline_partition
        if partition.is_first:
            self.vision_tower, self.mm_projector = first.vision_tower, first.mm_projector
        if partition.mpipe:
            # Only the input stage registers visual parameters with the optimizer.
            self._visual_modules = (first.vision_tower, first.mm_projector)
            first.vision_tower = first.mm_projector = None
        self._merge_load_reports(pp_group, partition.mpipe and not partition.is_first)

    def forward(self, *args, **kwargs):
        """Require the scheduler to execute individual chunks in pipeline order."""
        raise NotImplementedError("The pipeline schedule must run each K3 chunk separately")

    def _merge_load_reports(self, pp_group: dist.ProcessGroup, vision_replica: bool) -> None:
        """Report a source key as unused only when no stage of the pipeline consumed it."""
        reports = [getattr(part, "_hp_checkpoint_load_report", None) for part in self.parts]
        if all(report is None for report in reports):
            return
        if any(report is None for report in reports):
            raise ValueError("K3 pipeline chunks must use the same weight loading policy")
        unused = set.intersection(*(set(report.unexpected_keys) for report in reports))
        by_rank = [None] * dist.get_world_size(pp_group)
        dist.all_gather_object(by_rank, unused, group=pp_group)
        skip = ("vision_tower.", "mm_projector.") if vision_replica else ()
        self._hp_checkpoint_load_report = LoadReport(
            loaded_keys=tuple(sorted({k for r in reports for k in r.loaded_keys if not k.startswith(skip)})),
            missing_keys=tuple(sorted({k for r in reports for k in r.missing_keys if not k.startswith(skip)})),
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
        return _K3MPipeVision(*self._visual_modules)

    def train(self, mode: bool = True) -> nn.Module:
        """Propagate mode changes to the unregistered execution roots and visual replicas."""
        for part in self.parts:
            part.train(mode)
        if self._hp_pipeline_partition.mpipe:
            for module in self._visual_modules:
                module.train(mode)
        # The execution roots above already visited every shared layer. Only the
        # checkpoint containers themselves still need the new mode.
        decoder = self.language_model.model
        for container in (self, self.language_model, decoder, decoder.layers):
            container.training = mode
        return self


def get_pipeline_spec() -> PipelineAdapterSpec:
    """Use the public contiguous decoder partitioner with global layer names."""
    return PipelineAdapterSpec("language_model.model.layers", install_stage, _LocalChunks)
