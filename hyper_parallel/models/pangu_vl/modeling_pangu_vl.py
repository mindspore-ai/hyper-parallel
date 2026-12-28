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
"""Configuration-first PanGu 200BVL A5 training graph."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, PreTrainedModel
from transformers.utils import ModelOutput

from hyper_parallel.components.modules import RMSNorm
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.modules.mlp import SwiGLUMLPModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.pangu_vl.attention import LatentAttention, VisionTower, text_angles
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.decoder import DecoderBlock, RoutedMLP
from hyper_parallel.models.pangu_vl.memory import NgramMemory, StreamMixer
from hyper_parallel.models.pangu_vl.precision import apply_precision


@dataclass
class PanguVLOutput(ModelOutput):
    """Main logits, future-token logits and router regularization."""

    loss: Tensor | None = None
    logits: Tensor | None = None
    mtp_logits: Tensor | None = None
    aux_loss: Tensor | None = None


def packed_loss(logits: Tensor, labels: Tensor, segments: Tensor, shift: int) -> Tensor:
    """Use unshifted HF labels and square-root document weighting within one batch."""
    if labels.size(1) <= shift:
        return logits.sum() * 0
    docs = segments[:, :-shift]
    targets = labels[:, shift:].masked_fill(docs != segments[:, shift:], -100)
    ce = F.cross_entropy(logits[:, :-shift].transpose(1, 2), targets, reduction="none")
    mask = (targets != -100).float()
    counts = torch.zeros_like(labels, dtype=torch.float32).scatter_add_(1, docs, mask)
    weights = counts.clamp_min(1).rsqrt().gather(1, docs)
    return (ce * weights).sum() / (counts.sqrt().sum() + 1e-9)


class PanguVLForConditionalGeneration(PreTrainedModel):
    """Eager training graph for prepacked language and visual inputs."""

    config_class = PanguVLConfig
    _no_split_modules = ["DecoderBlock", "VisionBlock"]

    def __init__(self, config: PanguVLConfig, *, context: Mapping | None = None,
                 precision_recipe: str | None = None, cp_group=None) -> None:
        super().__init__(config)
        if context and any(context.get(key, 1) != 1 for key in ("tp_size", "pp_size")):
            raise ValueError("PanGu VL eager execution requires TP and PP degrees of one")
        self.cp_group = cp_group
        self.cp_size = cp_group.size() if cp_group is not None else 1
        if context and context.get("cp_size", 1) != self.cp_size:
            raise ValueError("CP requires the matching process group")
        width = config.hidden_size
        self.embed_tokens = nn.Embedding(config.vocab_size, width)
        self.visual = VisionTower(config)
        self.layers = nn.ModuleList(DecoderBlock(config, i, context) for i in range(config.num_hidden_layers))
        for block in self.layers:
            block.self_attn.cp_group = cp_group
            if block.routed:
                block.mlp.cp_group = cp_group
        self.readout = StreamMixer(width)
        self.prev_norm = RMSNorm(hidden_size=width, eps=1e-5, context=context)
        self.emb_norm = RMSNorm(hidden_size=width, eps=1e-5, context=context)
        self.prev_proj = nn.Linear(width * 2, width, bias=False)
        self.norms = nn.ModuleList(RMSNorm(hidden_size=width, eps=1e-5, context=context) for _ in range(2))
        self.lm_head = nn.Linear(width, config.vocab_size, bias=False)
        # The native initializer owns the sandwich scales and unscaled expert FC2.
        # A second family reset after initialize_weights() would overwrite both.
        for member in self.modules():
            if isinstance(member, (RMSNormModule, SwiGLUMLPModule, GroupedExpertsModule)):
                member._hp_reset_after_materialization = False
        self.post_init()
        if precision_recipe is not None:
            apply_precision(self, precision_recipe, context)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.01056443)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNormModule):
            module.weight.fill_(getattr(module, "pangu_init_scale", 1.0))
        elif isinstance(module, (nn.LayerNorm, StreamMixer)):
            module.reset_parameters()
        elif isinstance(module, NgramMemory):
            module.query_scale.fill_(1)
            module.key_scale.fill_(1)
        elif isinstance(module, LatentAttention):
            nn.init.normal_(module.sink, std=0.01056443)
            if module.source:
                nn.init.normal_(module.local_sink, std=0.01056443)
        elif isinstance(module, GroupedExpertsModule):
            nn.init.normal_(module.gate_up_proj, std=module.config.init_method_std)
            nn.init.normal_(module.down_proj, std=module.config.init_method_std)
        elif isinstance(module, RoutedMLP):
            module.counts.zero_()
            module.router.reset_parameters()

    def _gather(self, tensor: Tensor) -> Tensor:
        if self.cp_group is None:
            return tensor
        return differentiable_all_gather_concat(tensor, self.cp_group, self.cp_size, 1)

    def update_router_bias(self) -> None:
        """Call exactly once per optimizer step after gradient accumulation."""
        for layer in self.layers:
            if layer.routed:
                layer.mlp.update_bias()

    def _logits(self, x, head):
        logits = self.lm_head(self.norms[head](x))
        # Match the projection's output rounding before FP32 cross entropy.
        return (30.0 * torch.tanh(logits.float() / 30.0)).to(logits.dtype).float()

    def _chunk_loss(self, x, head, labels, segments, span, chunk):
        """Compute a global document denominator and local numerators, including CP boundary targets."""
        shift = head + 1
        targets = labels.roll(-shift, 1).masked_fill(segments != segments.roll(-shift, 1), -100)
        targets[:, -shift:] = -100
        counts = torch.zeros_like(labels, dtype=torch.float32).scatter_add_(1, segments, (targets != -100).float())
        weights = counts.clamp_min(1).rsqrt().gather(1, segments[:, span])

        def numerator(hidden, target, weight):
            logits = self._logits(hidden, head)
            ce = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            return (ce * weight).sum()

        total = sum(checkpoint(numerator, hidden, target, weight, use_reentrant=False, preserve_rng_state=False)
                    for hidden, target, weight in zip(x.split(chunk, 1), targets[:, span].split(chunk, 1),
                                                       weights.split(chunk, 1)))
        return self._gather(total.view(1, 1)).sum() / (counts.sqrt().sum() + 1e-9)

    def forward(
        self, input_ids: Tensor, labels: Tensor | None = None, position_ids: Tensor | None = None,
        segment_starts: Tensor | None = None, pixel_values: Tensor | None = None,
        patch_positions: Tensor | None = None, media_ids: Tensor | None = None,
        visual_mask: Tensor | None = None, loss_chunk_size: int = 0,
    ) -> PanguVLOutput:
        """Consume [B,S] token IDs and optional [B,S,3] language THW positions.

        Visual inputs are flattened patches [B,P,6*patch_size**2], [B,P,3] coordinates,
        [B,P] media IDs and a boolean [B,S] placeholder mask. Labels use -100 for exclusions.
        """
        if loss_chunk_size < 0 or (loss_chunk_size and labels is None):
            raise ValueError("Chunked loss requires labels and a positive chunk size")
        batch, length = input_ids.shape
        if not 0 < length <= self.config.max_position_embeddings:
            raise ValueError("Invalid sequence length")
        if labels is not None and labels.shape != input_ids.shape:
            raise ValueError("Labels must match input_ids")
        index = torch.arange(length, device=input_ids.device).expand(batch, -1)
        starts = index == 0 if segment_starts is None else segment_starts.bool() | (index == 0)
        segments = starts.long().cumsum(1) - 1
        if length % self.cp_size:
            raise ValueError("Sequence length must be divisible by CP degree")
        rank = self.cp_group.rank() if self.cp_group is not None else 0
        size = length // self.cp_size
        span = slice(rank * size, (rank + 1) * size)
        if self.config.use_sink_fa and input_ids.device.type == "npu" and batch == 1 and segment_starts is None:
            # A5 sparse modes 3 and 4 consume a shared compressed causal mask.
            distance = torch.ones((2048, 2048), dtype=torch.bool, device=input_ids.device).triu_(1)
        else:
            distance = index[:, span, None] - index[:, None, :]
            distance = distance.masked_fill(segments[:, span, None] != segments[:, None, :], -1)
        x = self.embed_tokens(input_ids)
        if pixel_values is not None:
            if any(value is None for value in (visual_mask, patch_positions, media_ids, position_ids)):
                raise ValueError("Visual inputs require a mask, media IDs and patch and language positions")
            if visual_mask.dtype != torch.bool or visual_mask.shape != input_ids.shape or pixel_values.size(0) != batch:
                raise ValueError("Expected matching visual batches and a boolean placeholder mask")
            if not torch.all(visual_mask.sum(1) * 4 == pixel_values.size(1)):
                raise ValueError("Expected one placeholder per four visual patches in each sample")
            features = self.visual(pixel_values.to(x.dtype), patch_positions, media_ids)
            x = x.masked_scatter(visual_mask.unsqueeze(-1), features)
        else:
            if any(value is not None for value in (visual_mask, patch_positions, media_ids)):
                raise ValueError("Visual metadata requires pixel_values")
            visual_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if position_ids is None:
            position_ids = index - index.masked_fill(~starts, 0).cummax(1).values
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(-1).expand(-1, -1, 3)
        if position_ids.shape != (batch, length, 3):
            raise ValueError("Expected language positions [B,S] or [B,S,3]")
        angles = text_angles(position_ids, self.config.rope_sections)
        cache = {}
        hidden = x[:, span].unsqueeze(2).expand(-1, -1, 4, -1)
        aux = x.new_zeros((), dtype=torch.float32)
        inputs = input_ids, visual_mask, segments, angles, distance
        for block in self.layers[:-1]:
            hidden, penalty, cache = block(hidden, *inputs, cache)
            aux = aux + penalty
        main, _, _ = self.readout(hidden)
        logits = None if loss_chunk_size else self._logits(self._gather(main), 0)
        future = x.roll(-1, 1).masked_fill(starts.roll(-1, 1).unsqueeze(-1), 0)
        projected = self.prev_proj(torch.cat((self.prev_norm(main), self.emb_norm(future[:, span])), -1))
        mtp, _, _ = self.layers[-1](projected, *inputs, cache)
        mtp_logits = None if loss_chunk_size else self._logits(self._gather(mtp), 1)
        if self.cp_size > 1:
            aux = self._gather(aux.view(1, 1)).mean()
        loss = None
        if loss_chunk_size:
            loss = self._chunk_loss(main, 0, labels, segments, span, loss_chunk_size)
            loss = loss + 0.3 * self._chunk_loss(mtp, 1, labels, segments, span, loss_chunk_size) + aux
        elif labels is not None:
            loss = packed_loss(logits, labels, segments, 1) + 0.3 * packed_loss(mtp_logits, labels, segments, 2) + aux
        return PanguVLOutput(loss=loss, logits=logits, mtp_logits=mtp_logits, aux_loss=aux)


def model_factory(recipe, setup):
    """Borrow the CP submesh from the same setup used by the layout planner."""
    mesh = setup.mesh_context if setup else None
    group = mesh.cp_mesh.get_group() if mesh and mesh.cp_size > 1 else None
    return partial(PanguVLForConditionalGeneration, precision_recipe=recipe, cp_group=group)


def load_model(
    pretrained_model_name_or_path: str | None = None, *, tiny: bool = False,
    precision_recipe: str | None = None, config: PanguVLConfig | None = None, **kwargs: Any,
) -> PanguVLForConditionalGeneration:
    """Build a new graph or restore a checkpoint saved by this model through HyperAutoModel."""
    kwargs.setdefault("attn_implementation", "eager")
    factory = model_factory(precision_recipe, kwargs.get("distributed_setup"))
    if pretrained_model_name_or_path is not None:
        if tiny or config is not None:
            raise ValueError("Checkpoint config determines the model size. Omit tiny and config when restoring weights")
        AutoConfig.register(PanguVLConfig.model_type, PanguVLConfig, exist_ok=True)
        return HyperAutoModelForImageTextToText.from_pretrained(
            pretrained_model_name_or_path, model_factory=factory, **kwargs,
        )
    if config is not None and tiny:
        raise ValueError("Choose either tiny or an explicit config")
    if config is None:
        config = PanguVLConfig()
    if tiny:
        config = PanguVLConfig.aligned() if precision_recipe else PanguVLConfig.tiny()
    return HyperAutoModelForImageTextToText.from_config(
        config, model_factory=factory, **kwargs,
    )
