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
"""Opt-in Qwen3.5 and Qwen3.6 image Encoder-DP/CP bridge, separate from the text adapter."""

from __future__ import annotations

import importlib
from contextvars import ContextVar
from functools import wraps
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional
from transformers.modeling_outputs import BaseModelOutputWithPooling

from hyper_parallel import HSDPModule
from hyper_parallel.distributed.context_parallel.collectives import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import current_encoder_attention_context
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderLocalInputs, EncoderParallelAdapterSpec, EncoderSegment, EncoderWorkItem,
)
from hyper_parallel.models.qwen3_5.components.vlm_chunk_loss import _chunk_loss_forward
from hyper_parallel.models.qwen3_5.components.vlm_cp import validate_row_boundaries
from hyper_parallel.models.replacement import module_replacement


class QwenEncoderAttention(nn.Module):
    """Keep native parameter names; exchange sequence/head axes only when active."""

    def __init__(self, source: nn.Module, module_fqn: str) -> None:
        """Retain the Torch/HF module state and its inactive forward implementation."""
        super().__init__()
        self.__dict__.update(source.__dict__)
        self._modules = source._modules.copy()
        self._parameters = source._parameters.copy()
        self._buffers = source._buffers.copy()
        self.source_forward = type(source).forward
        self.module_fqn = module_fqn

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor | None = None,
                position_embeddings: tuple | None = None, max_seqlen: int | None = None,
                **kwargs: Any) -> torch.Tensor:
        """Apply independent, padding-masked image attention over Encoder-CP.

        Args:
            hidden_states: Packed local vision tokens.
            cu_seqlens: Cumulative token counts for the native attention path.
            position_embeddings: Cosine and sine values for vision rotary positions.
            max_seqlen: Native per-segment maximum sequence length.
            **kwargs: Additional arguments for native attention.
        """
        context = current_encoder_attention_context()
        if context is None:
            return self.source_forward(self, hidden_states, cu_seqlens=cu_seqlens,
                                       position_embeddings=position_embeddings, max_seqlen=max_seqlen,
                                       **kwargs)
        context.record(self.module_fqn)
        context.validate_runtime_head_counts(module_fqn=self.module_fqn, query_heads=self.num_heads,
                                             key_heads=self.num_heads, value_heads=self.num_heads)
        query, key, value = self.qkv(hidden_states).reshape(-1, 3, self.num_heads, self.head_dim).unbind(1)
        cosine, sine = (entry.float().unsqueeze(-2) for entry in position_embeddings)

        def rotate(tensor: torch.Tensor) -> torch.Tensor:
            """Apply Qwen's FP32 vision rotary calculation and restore Q/K dtype.

            Args:
                tensor: A packed query or key tensor.
            """
            left, right = tensor.float().chunk(2, dim=-1)
            return (tensor.float() * cosine + torch.cat((-right, left), dim=-1) * sine).to(tensor.dtype)

        query, key = rotate(query), rotate(key)
        outputs = []
        for segment in context.segments:
            start, length = segment.packed_offset, segment.local_padded_length
            parts = [tensor[start:start + length] for tensor in (query, key, value)]
            if context.cp_mesh.size() > 1:
                parts = [ulysses_seq_to_head(tensor, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
                         for tensor in parts]
            valid = parts[0].shape[0] if segment.is_dummy else segment.item.sequence_length
            mask = torch.arange(parts[0].shape[0], device=hidden_states.device) < valid
            result = functional.scaled_dot_product_attention(  # pylint: disable=not-callable
                *(tensor.transpose(0, 1).unsqueeze(0) for tensor in parts),
                attn_mask=mask.reshape(1, 1, 1, -1), dropout_p=0.0, is_causal=False, scale=self.scaling,
            ).squeeze(0).transpose(0, 1).contiguous()
            if context.cp_mesh.size() > 1:
                result = ulysses_head_to_seq(result, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            outputs.append(result.reshape(length, -1))
        return self.proj(torch.cat(outputs, dim=0))


@module_replacement
def replace_vision_attention(*, module: nn.Module, module_fqn: str, context: Mapping[str, Any]) -> nn.Module:
    """Replace the visual attention without renaming or duplicating weights."""
    del context
    return QwenEncoderAttention(module, module_fqn)


class QwenVisionBridge:
    """Bind the native patch embedding, vision blocks and spatial merger."""

    payload_field = "pixel_values"
    input_fields = (payload_field, "image_grid_thw")

    def __init__(self, model: nn.Module, *, install_forward: bool = True) -> None:
        """Bind the native visual subtree without registering duplicate parameters."""
        self.model = model
        self.vision = model.model.visual
        self.merge_size = self.vision.spatial_merge_size
        self.image_token_id = model.config.image_token_id
        self.feature_context = ContextVar("qwen_encoder_features", default=None)
        if install_forward:
            self.install_forward()

    @property
    def empty_payload_shape(self) -> tuple[int]:
        """Return the flattened width of one Qwen image patch."""
        config = self.vision.config
        return (config.in_channels * config.temporal_patch_size * config.patch_size ** 2,)

    @property
    def head_counts(self) -> dict[str, int]:
        """Return native visual head counts, independent of decoder TP."""
        return dict.fromkeys(("query", "key", "value"), self.vision.config.num_heads)

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject modes whose HF feature insertion contract is not yet adapted.

        Args:
            options: Encoder runtime training options.
        """
        if isinstance(self.vision, HSDPModule) or isinstance(self.model.model, HSDPModule):
            raise NotImplementedError("Wrap visual children, not model.visual/model as standalone FSDP units")
        if options.get("micro_batch_size", 1) < 1:
            raise ValueError("Qwen encoder parallel requires a positive micro_batch_size")
        if options.get("loss_parallel"):
            raise NotImplementedError("Qwen image insertion requires loss_parallel=false")
        if getattr(self.vision, "gradient_checkpointing", False):
            raise NotImplementedError("Qwen encoder parallel does not support vision gradient checkpointing")

    def parse_images(self, batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
        """Validate image/token correspondence before launching visual collectives.

        Args:
            batch: Decoder tokens and the corresponding image payload and grids.
        """
        if "_qwen_decoder_error" in batch:
            raise ValueError(batch["_qwen_decoder_error"])
        tokens = batch.get("vlm_global_input_ids", batch["input_ids"])
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Qwen encoder parallel requires nonempty conversation rows")
        validate_row_boundaries(batch, tokens)
        self._validate_image_batch(batch)
        positions = (tokens == self.image_token_id).nonzero().tolist()
        pixels, grids = (batch.get(name) for name in self.input_fields)
        if pixels is None and grids is None:
            if positions:
                raise ValueError("Image tokens are present without image tensors")
            return ()
        self._validate_image_payload(pixels, grids)
        items, offset, token_offset = [], 0, 0
        for index, (temporal, height, width) in enumerate(grids.tolist()):
            length = self._image_patch_count(temporal, height, width)
            rows = length // self.merge_size ** 2
            span = positions[token_offset:token_offset + rows]
            if len(span) != rows:
                raise ValueError("Image token span is truncated or does not match image_grid_thw")
            row, start = span[0]
            if span[-1] != [row, start + rows - 1]:
                raise ValueError("Image token span must be contiguous within one conversation")
            items.append(EncoderWorkItem(index, row, length, rows, start, rows, offset, offset + length,
                                         {"grid": (temporal, height, width)}))
            offset += length
            token_offset += rows
        if offset != pixels.shape[0] or token_offset != len(positions):
            raise ValueError("Image payload/token count does not match image_grid_thw")
        return tuple(items)

    def _image_patch_count(self, temporal: int, height: int, width: int) -> int:
        """Return the patch count for a single frame after validating its grid."""
        if temporal != 1 or min(height, width) <= 0 or height % self.merge_size or width % self.merge_size:
            raise ValueError("Images require T=1 and positive H/W divisible by spatial_merge_size")
        return height * width

    @staticmethod
    def _validate_image_batch(batch: Mapping[str, Any]) -> None:
        """Reject unsupported packed samples and video inputs."""
        if batch.get("pixel_values_videos") is not None or batch.get("video_grid_thw") is not None:
            raise NotImplementedError("Qwen encoder parallel currently supports images, not videos")

    def _validate_image_payload(self, pixels: torch.Tensor, grids: torch.Tensor) -> None:
        """Check flattened image patches and integer grid metadata."""
        if not torch.is_tensor(pixels) or not torch.is_tensor(grids) or pixels.ndim != 2:
            raise ValueError("Qwen image tensors must contain flattened patches and grid_thw")
        if pixels.shape[1:] != self.empty_payload_shape:
            raise ValueError(f"Qwen pixel_values patches must have shape {self.empty_payload_shape}")
        if grids.ndim != 2 or grids.shape[1] != 3 or grids.dtype not in (torch.int32, torch.int64):
            raise ValueError("image_grid_thw must be an integer [images, 3] tensor")

    def pack_payload(self, batch: Mapping[str, Any], segments: tuple[EncoderSegment, ...],
                     *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Pack only the requested patches, with zero rows for padding and dummy work.

        Args:
            batch: Source batch containing the flattened image patches.
            segments: Local image ranges and their positions in the packed tensor.
            device: Device on which to allocate the packed payload.
        """
        pixels = batch.get(self.payload_field)
        dtype = pixels.dtype if pixels is not None else torch.float32
        count = sum(segment.local_padded_length for segment in segments)
        packed = torch.zeros((count, *self.empty_payload_shape), dtype=dtype, device=device)
        for segment in segments:
            length = segment.local_valid_length
            if segment.is_dummy or not length:
                continue
            if pixels is None:
                raise ValueError("real image segment requires pixel_values")
            start = segment.item.payload_start + segment.local_start
            offset = segment.packed_offset
            packed[offset:offset + length].copy_(pixels[start:start + length])
        return packed

    def _local_inputs(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                      segments: tuple[EncoderSegment, ...]) -> tuple:
        """Pair the local patches with positional metadata from each image's full grid."""
        helpers = importlib.import_module("transformers.vision_utils")
        parameter = next(self.vision.parameters())
        device = parameter.device
        patches = batch.patches if isinstance(batch, EncoderLocalInputs) else self.pack_payload(
            batch, segments, device=device,
        )
        indices, weights, positions = [], [], []
        for segment in segments:
            length, valid = segment.local_padded_length, segment.local_valid_length
            index = torch.zeros(4, length, device=device, dtype=torch.long)
            weight = torch.zeros(4, length, device=device)
            position = torch.zeros(length, 2, device=device, dtype=torch.long)
            if not segment.is_dummy:
                grid = torch.tensor([segment.item.metadata["grid"]], device=device, dtype=torch.long)
                interpolate = getattr(helpers, "get_vision_interpolation_indices_and_weights", None)
                if interpolate is None:
                    full_index, full_weight = helpers.get_vision_bilinear_indices_and_weights(
                        grid, self.vision.num_grid_per_side, self.merge_size)
                else:
                    index_rows, weight_rows = interpolate(
                        grid, self.vision.num_grid_per_side, mode="bilinear", align_corners=True,
                        spatial_merge_size=self.merge_size)
                    full_index, full_weight = index_rows.T, weight_rows.T
                full_position = helpers.get_vision_position_ids(grid, self.merge_size)
                start = segment.local_start
                index[:, :valid] = full_index[:, start:start + valid]
                weight[:, :valid] = full_weight[:, start:start + valid]
                position[:valid] = full_position[start:start + valid]
            indices.append(index)
            weights.append(weight)
            positions.append(position)
        patches = patches.to(device=device, dtype=parameter.dtype)
        return patches, torch.cat(indices, 1), torch.cat(weights, 1), torch.cat(positions)

    def encode_local(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: tuple[EncoderSegment, ...]) -> torch.Tensor:
        """Run each FSDP visual child once, including ranks with only dummy work.

        Args:
            batch: Transported local patches or a native source image batch.
            segments: Local padded segments in packed token order.
        """
        patches, indices, weights, positions = self._local_inputs(batch, segments)
        hidden = self.vision.patch_embed(patches)
        positional = (self.vision.pos_embed(indices) * weights.unsqueeze(-1)).sum(0)
        hidden = hidden + positional.to(hidden.dtype)
        rotary = self.vision.rotary_pos_emb
        if hasattr(rotary, "attention_scaling"):
            position_embeddings = rotary(hidden, positions)
        else:
            angles = rotary(positions).reshape(hidden.shape[0], -1)
            embedding = torch.cat((angles, angles), -1)
            position_embeddings = (embedding.cos(), embedding.sin())
        lengths = [0] + [segment.local_padded_length for segment in segments]
        cu_seqlens = torch.tensor(lengths, device=hidden.device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
        for block in self.vision.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)
        return hidden

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Apply native spatial merging after gathering an image's complete grid.

        Args:
            hidden: Encoded patches for one image or a dummy item.
            item: Image metadata, or None for a dummy item.
        """
        if item is None:
            hidden = hidden[:1].expand(self.merge_size ** 2, -1) * 0.0
        return self.vision.merger(hidden)

    def install_forward(self) -> None:
        """Inject routed image features without replacing the HF decoder forward."""
        if getattr(self.model, "_hp_vlm_cp_enabled", False):
            # The CP forward consumes the same plan but inserts only locally owned image rows.
            return
        if getattr(self.model, "_hp_qwen_encoder_forward_installed", False):
            return
        original_forward = self.model.forward
        original_visual = self.vision.forward

        @wraps(original_visual)
        def visual_forward(*args: Any, **kwargs: Any) -> Any:
            """Use routed features only within the active outer forward."""
            features = self.feature_context.get()
            if features is None:
                return original_visual(*args, **kwargs)
            return BaseModelOutputWithPooling(pooler_output=features)

        @wraps(original_forward)
        def forward(*args: Any, **kwargs: Any) -> Any:
            """Run encoder work under the outer FSDP call and retain dummy gradients."""
            if "vlm_cp_inputs" in kwargs:
                return original_forward(*args, **kwargs)
            plan = kwargs.pop("encoder_parallel_plan", None)
            local_inputs = kwargs.pop("encoder_parallel_inputs", None)
            if plan is None:
                return original_forward(*args, **kwargs)
            records, anchor = plan.encode_and_route(kwargs if local_inputs is None else local_inputs)
            features = torch.cat([feature for _, feature in records]) if records else None
            if features is not None and local_inputs is not None:
                # Trigger native image insertion while the visual wrapper supplies the routed features.
                kwargs[self.payload_field] = local_inputs.patches[:0]
                kwargs["image_grid_thw"] = torch.tensor(
                    [item.metadata["grid"] for item, _ in records], device=features.device, dtype=torch.long,
                )
            token = self.feature_context.set(features)
            try:
                if "chunk_loss_targets" in kwargs:
                    output = _chunk_loss_forward(self.model, **kwargs)
                else:
                    output = original_forward(*args, **kwargs)
            finally:
                self.feature_context.reset(token)
            if anchor is not None:
                if getattr(output, "loss_sum", None) is not None:
                    output.loss_sum = output.loss_sum + anchor
                elif getattr(output, "loss", None) is not None:
                    output.loss = output.loss + anchor
                else:
                    raise ValueError("Qwen encoder training requires a ModelOutput with loss or loss_sum")
            return output

        self.vision.forward = visual_forward
        self.model.forward = forward
        self.model._hp_qwen_encoder_forward_installed = True  # pylint: disable=protected-access


def get_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Return the Qwen VLM-only visual ownership contract."""
    return EncoderParallelAdapterSpec(("model.visual",), "model.visual.blocks.*.attn",
                                      QwenEncoderAttention, QwenVisionBridge)
