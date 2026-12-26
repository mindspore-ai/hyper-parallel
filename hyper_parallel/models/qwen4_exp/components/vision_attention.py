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
"""Qwen4Exp vision attention, encoder-parallel bindings and attention replacement.

Upstream: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/
qwen4_exp/modeling_qwen4_exp.py
Reference Transformers: 5.24.1 (checkpoint/precision); repository compatibility: 5.19.0.
"""

from __future__ import annotations

from math import prod
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from hyper_parallel.components.modules.module_family import (
    ModuleFamily,
    build_family,
    register_module_family,
)
from hyper_parallel.components.ops import rope, vision_attention
from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.context_parallel import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    current_encoder_attention_context,
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderFeature,
    EncoderLocalInputs,
    EncoderParallelAdapterSpec,
    EncoderSegment,
    EncoderWorkItem,
)
from hyper_parallel.models.replacement import module_replacement

from ..data.image_metadata import derive_image_token_starts

def vision_rope(query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor,
                sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep axial rotation in FP32, including the multiply before rounding."""
    cosine, sine = (x.float()[None, :, None, :] for x in (cos, sin))
    return (rope(query.float()[None], cosine, sine)[0].to(query.dtype),
            rope(key.float()[None], cosine, sine)[0].to(key.dtype))


class Qwen4ExpVisionAttention(hf.Qwen4ExpVisionAttention):
    """Keep each image or video frame in its own attention segment."""

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                position_embeddings: tuple | None = None, max_seqlen: int | None = None,
                **kwargs: object) -> torch.Tensor:
        """Apply visual RoPE and attend without cross-frame keys."""
        del max_seqlen, kwargs  # Frame lengths come from the packed boundaries.
        if position_embeddings is None:
            raise ValueError("Qwen4 Exp vision attention requires rotary positional embeddings")
        length = hidden_states.shape[0]
        query, key, value = self.qkv(hidden_states).reshape(length, 3, self.num_heads, -1).unbind(1)
        query, key = vision_rope(query, key, *position_embeddings)
        lengths = cu_seqlens.diff().tolist()
        chunks = [x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for x in (query, key, value)]
        output = torch.cat([vision_attention(*frame) for frame in zip(*chunks)], dim=1)
        return self.proj(output.reshape(length, -1))

_IMAGE_FIELDS = ("pixel_values", "image_grid_thw", "image_token_starts")
_SUPPORTED_ATTN_IMPLEMENTATIONS = ("eager", "sdpa")


def fuse_vision_features(embeddings: torch.Tensor, global_start: int, records: Sequence[EncoderFeature],
                         anchor: torch.Tensor) -> torch.Tensor:
    """Insert routed full or partial image rows into a local decoder embedding shard.

    Args:
        embeddings: Local text embeddings in batch, sequence, channel order.
        global_start: First global decoder position on this rank.
        records: Routed features, possibly starting partway through an image.
        anchor: Zero-valued dependency keeping backward collectives live on empty ranks.
    """
    fused = embeddings.clone()
    for item, feature in records:
        first = item.decoder_token_start + item.feature_row_start
        lo = max(first, global_start)
        hi = min(first + feature.shape[0], global_start + embeddings.shape[1])
        if lo < hi:
            fused[item.batch_index, lo - global_start:hi - global_start] = feature[lo - first:hi - first].to(fused)
    return fused + anchor.to(fused)


def _require_tensor(batch: Mapping[str, Any], name: str) -> torch.Tensor:
    """Return one required tensor field or reject the batch."""
    value = batch.get(name)
    if not torch.is_tensor(value):
        raise ValueError(f"encoder image field must be a tensor; field={name}; actual_type={type(value).__name__}")
    return value


def _validate_grid(pixels: torch.Tensor, grid: torch.Tensor) -> None:
    """Check the packed patch matrix against the per-image ``(t, h, w)`` grid."""
    if pixels.ndim != 2:
        raise ValueError(
            "Qwen4Exp pixel_values must be a packed patch matrix; "
            f"actual_shape={tuple(pixels.shape)}; expected_rank=2"
        )
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(
            "image_grid_thw must have shape (num_images, 3); "
            f"actual_shape={tuple(grid.shape)}"
        )
    if grid.shape[0] < 1:
        raise ValueError("image_grid_thw must describe at least one image")
    if bool((grid <= 0).any()):
        raise ValueError("image_grid_thw requires positive dimensions")
    temporal = grid[:, 0]
    if bool((temporal != 1).any()):
        raise NotImplementedError(
            "Qwen4Exp encoder parallel v1 supports images only; "
            f"temporal_patches={temporal.tolist()}; video frames share image_token_id and are out of scope"
        )
    rows = int(grid.prod(-1).sum())
    if rows != pixels.shape[0]:
        raise ValueError(
            "pixel_values rows do not match image_grid_thw; "
            f"grid_rows={rows}; pixel_rows={pixels.shape[0]}; grid={grid.tolist()}"
        )


def _validate_starts(starts: torch.Tensor, count: int) -> list[int]:
    """Check one global decoder start position per image."""
    values = [int(value) for value in starts.reshape(-1)]
    if len(values) != count:
        raise ValueError(
            "image_token_starts must hold one entry per image; "
            f"starts={len(values)}; images={count}"
        )
    if any(value < 0 for value in values):
        raise ValueError(f"image_token_starts must be non-negative; actual={values}")
    return values


class Qwen4ExpVisionBridge:
    """Bind the native Qwen4Exp vision tower to one constructed model."""

    # Drop only the payload. HF still needs image_grid_thw for global multimodal positions.
    input_fields = ("pixel_values",)
    payload_field = "pixel_values"

    def __init__(self, model: nn.Module) -> None:
        """Keep a direct reference to the existing vision tower."""
        backbone = getattr(model, "model", model)
        vision = getattr(backbone, "visual", None)
        if vision is None:
            raise ValueError("Qwen4Exp encoder parallel requires an enabled model.visual tower")
        self.vision = vision
        self.image_token_id = getattr(getattr(backbone, "config", None), "image_token_id", None)

    @property
    def spatial_merge_size(self) -> int:
        """Return the fixed ``m x m`` grouping of the spatial merger."""
        return int(self.vision.spatial_merge_size)

    @property
    def empty_payload_shape(self) -> tuple[int, ...]:
        """Describe one packed patch row from the convolution geometry alone."""
        projection = self.vision.patch_embed.proj
        width = int(projection.in_channels * prod(int(size) for size in projection.kernel_size))
        return (width,)

    @property
    def head_counts(self) -> dict[str, int]:
        """Declare the native Q/K/V head count for Ulysses validation."""
        heads = int(self.vision.config.num_heads)
        return {"query": heads, "key": heads, "value": heads}

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject unsupported execution modes before deriving process groups.

        Args:
            options: Trainer microbatch, loss-layout and placement settings.
        """
        if options.get("overlap"):
            raise ValueError("Qwen4Exp vision attention does not support overlap")
        if options.get("micro_batch_size") != 1:
            raise ValueError(
                "Qwen4Exp encoder parallel requires micro_batch_size=1; "
                f"micro_batch_size={options.get('micro_batch_size')}; "
                "config_path=training.micro_batch_size"
            )
        if options.get("loss_parallel"):
            raise NotImplementedError(
                "unsupported encoder loss layout; config_path=accelerator.loss_parallel"
            )
        implementation = getattr(self.vision.config, "_attn_implementation", None)
        if implementation is not None and str(implementation) not in _SUPPORTED_ATTN_IMPLEMENTATIONS:
            raise NotImplementedError(
                "encoder parallel segments each image, so only eager and sdpa vision attention are audited; "
                f"attn_implementation={implementation}; supported={_SUPPORTED_ATTN_IMPLEMENTATIONS}"
            )
        forbidden = self._unbound_checkpoint_modules()
        if forbidden:
            raise RuntimeError(
                "encoder requires context-preserving full vision-block checkpoints; "
                f"offenders={forbidden}"
            )

    def _unbound_checkpoint_modules(self) -> list[str]:
        """List vision checkpoint wrappers that would drop the Encoder-CP replay context."""
        offenders = []
        for name, module in self.vision.named_modules():
            if not isinstance(module, CheckpointWrapper):
                continue
            bound = (
                module.checkpoint_kwargs.get("context_fn") is encoder_attention_checkpoint_contexts
                and module.checkpoint_kwargs.get("early_stop") is False
            )
            if not bound:
                offenders.append(name)
        return offenders

    def parse_images(self, batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
        """Validate the native image batch and expose complete image jobs.

        Args:
            batch: Packed patches, image grids and global decoder tokens or explicit starts.

        Returns:
            One work item per image, in payload order.

        Raises:
            NotImplementedError: If the batch carries video frames or tokens.
            ValueError: If any field shape, grid row count, or decoder span is inconsistent.
        """
        if "_qwen_decoder_error" in batch:
            raise ValueError(batch["_qwen_decoder_error"])
        for name in ("pixel_values_videos", "video_grid_thw"):
            if batch.get(name) is not None:
                raise NotImplementedError(
                    "Qwen4Exp encoder parallel v1 supports images only; "
                    f"field={name} is present and video spans are out of scope"
                )
        if not any(batch.get(name) is not None for name in _IMAGE_FIELDS):
            return ()
        pixels = _require_tensor(batch, "pixel_values")
        grid = _require_tensor(batch, "image_grid_thw")
        _validate_grid(pixels, grid)
        starts = derive_image_token_starts(batch, {
            "image_token_id": self.image_token_id, "spatial_merge_size": self.spatial_merge_size,
        })
        if starts is None:
            starts = _require_tensor(batch, "image_token_starts")
        width = self.empty_payload_shape[0]
        if pixels.shape[1] != width:
            raise ValueError(
                "pixel_values patch width does not match the vision patch embedding; "
                f"actual={pixels.shape[1]}; expected={width}"
            )
        count = int(grid.shape[0])
        start_values = _validate_starts(starts, count)
        merge = self.spatial_merge_size
        merge_area = merge * merge
        items = []
        offset = 0
        for index in range(count):
            temporal, height, patch_width = (int(value) for value in grid[index])
            # The merger groups consecutive packed rows into ``m x m`` blocks, so both
            # axes must be whole multiples of the merge size. Checking only
            # ``t * h * w % m ** 2`` would let e.g. (4, 3) through with m = 2 and then
            # group rows across an image row boundary.
            if height % merge or patch_width % merge:
                raise ValueError(
                    "image height and width must divide by the spatial merge size; "
                    f"item_id={index}; height={height}; width={patch_width}; merge_size={merge}"
                )
            rows = temporal * height * patch_width
            output_rows = rows // merge_area
            items.append(EncoderWorkItem(
                item_id=index,
                batch_index=0,
                sequence_length=rows,
                output_rows=output_rows,
                decoder_token_start=start_values[index],
                decoder_token_length=output_rows,
                payload_start=offset,
                payload_stop=offset + rows,
                metadata={"grid_thw": (temporal, height, patch_width)},
            ))
            offset += rows
        return tuple(items)

    def pack_payload(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: Sequence[EncoderSegment], *,
                     device: torch.device | str = "cpu") -> torch.Tensor:
        """Copy only the selected patch intervals and zero padding into one buffer.

        Args:
            batch: Native image bundle retained on its source device, or prepared local patches.
            segments: Ordered image intervals assigned to this Encoder-CP rank.
            device: Device of the packed output; CPU for training input transport.

        Returns:
            Packed patch rows with explicit zero padding and dummy rows.
        """
        if isinstance(batch, EncoderLocalInputs):
            return batch.patches
        pixels = batch.get("pixel_values")
        dtype = pixels.dtype if pixels is not None else torch.float32
        count = sum(segment.local_padded_length for segment in segments)
        packed = torch.zeros((count, *self.empty_payload_shape), dtype=dtype, device=device)
        for segment in segments:
            if segment.is_dummy or not segment.local_valid_length:
                continue
            if pixels is None:
                raise ValueError("a real image segment requires pixel_values")
            start = segment.item.payload_start + segment.local_start
            length = segment.local_valid_length
            packed[segment.packed_offset:segment.packed_offset + length].copy_(pixels[start:start + length])
        return packed

    def _packed_positions(self, reference: torch.Tensor, segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Call the FSDP-wrapped position table once per rank, including empty buckets."""
        indices, weights = [], []
        for segment in segments:
            # Empty buckets use a one-row dummy to keep the tower in the backward graph.
            length = 0 if segment.is_dummy else segment.local_valid_length
            if length:
                grid = torch.tensor([segment.item.metadata["grid_thw"]], dtype=torch.long, device=reference.device)
                index, weight = get_vision_interpolation_indices_and_weights(
                    grid, self.vision.num_grid_per_side, mode=self.vision.interpolation_mode,
                    align_corners=self.vision.interpolation_align_corners, spatial_merge_size=self.spatial_merge_size,
                )
                start = segment.local_start
                indices.append(index[start:start + length])
                weights.append(weight[start:start + length])
            pad = segment.local_padded_length - length
            if pad:
                # Bilinear interpolation uses four neighbours. Zero weights retain the gradient edge.
                indices.append(torch.zeros((pad, 4), dtype=torch.long, device=reference.device))
                weights.append(torch.zeros((pad, 4), dtype=torch.float32, device=reference.device))
        embedded = self.vision.pos_embed(torch.cat(indices))
        return (embedded * torch.cat(weights).unsqueeze(-1)).sum(1).to(reference.dtype)

    def _segment_cos_sin(self, reference: torch.Tensor,
                         segment: EncoderSegment) -> tuple[torch.Tensor, torch.Tensor]:
        """Build this rank's axial RoPE coefficients for one segment.

        Upstream derives position ids for the whole image in merge-block order, so a
        shard reuses the same tensor and takes its own global row interval. Dummy
        segments keep all-zero positions, which is the identity rotation.
        """
        if segment.is_dummy or not segment.local_valid_length:
            position_ids = torch.zeros((segment.local_padded_length, 2), dtype=torch.long, device=reference.device)
        else:
            grid = torch.tensor([list(segment.item.metadata["grid_thw"])], dtype=torch.long, device=reference.device)
            positions = get_vision_position_ids(grid, self.spatial_merge_size)
            start = segment.local_start
            stop = start + segment.local_valid_length
            position_ids = positions[start:stop]
            pad = segment.local_padded_length - segment.local_valid_length
            if pad:
                position_ids = torch.cat((position_ids, position_ids.new_zeros((pad, 2))), dim=0)
        return self.vision.rotary_pos_emb(reference, position_ids)

    def _pack_local_inputs(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                           segments: Sequence[EncoderSegment]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack patch rows, learned positions, RoPE coefficients, and segment boundaries."""
        if isinstance(batch, EncoderLocalInputs):
            patches = batch.patches
        else:
            pixels = batch.get("pixel_values")
            device = pixels.device if pixels is not None else self.vision.patch_embed.proj.weight.device
            patches = self.pack_payload(batch, segments, device=device)
        counts = [segment.local_padded_length for segment in segments]
        total = sum(counts)
        if patches.shape[0] != total:
            raise ValueError(
                "packed patch count does not match the segment table; "
                f"packed={patches.shape[0]}; expected={total}"
            )
        embedded = self.vision.patch_embed(patches)
        hidden = embedded + self._packed_positions(embedded, segments)
        cosine_parts = []
        sine_parts = []
        for segment in segments:
            cosine, sine = self._segment_cos_sin(hidden, segment)
            cosine_parts.append(cosine)
            sine_parts.append(sine)
        boundaries = [0]
        for count in counts:
            boundaries.append(boundaries[-1] + count)
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int32, device=hidden.device)
        return hidden, torch.cat(cosine_parts), torch.cat(sine_parts), cu_seqlens

    def encode_local(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Run patch embedding, learned positions, RoPE and the ViT blocks on packed shards.

        Args:
            batch: Prepared local patches, or a native bundle for direct callers.
            segments: This Encoder-CP rank's padded image shards.

        Returns:
            Local packed pre-merge hidden rows.
        """
        hidden, cosine, sine, cu_seqlens = self._pack_local_inputs(batch, segments)
        for block in self.vision.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=(cosine, sine))
        return hidden

    def estimate_work_cost(self, items: Sequence[EncoderWorkItem], encoder_cp_size: int) -> dict[int, float]:
        """Estimate per-rank ViT matrix FLOPs for attention and the two-linear Qwen MLP."""
        config = self.vision.config
        width = config.hidden_size
        linear = 8 * width ** 2 + 4 * width * config.intermediate_size
        return {
            item.item_id: len(self.vision.blocks) * item.sequence_length
            * (linear + 4 * width * item.sequence_length) / encoder_cp_size
            for item in items
        }

    @property
    def projector_patch_count(self) -> int:
        """Return the number of consecutive packed patches per merged token."""
        return self.spatial_merge_size ** 2

    def projector_input_indices(self, item: EncoderWorkItem, start: int, stop: int) -> torch.Tensor:
        """Select complete merge groups for the requested image-local output rows."""
        if not 0 <= start <= stop <= item.output_rows:
            raise ValueError(f"invalid projector interval [{start}, {stop}) for {item.output_rows} rows")
        area = self.projector_patch_count
        return torch.arange(start * area, stop * area, dtype=torch.int64)

    def project_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        """Run the original Qwen merger on complete spatial blocks."""
        if blocks.ndim != 3 or blocks.shape[1] != self.projector_patch_count:
            raise ValueError(f"expected [rows, {self.projector_patch_count}, channels], got {tuple(blocks.shape)}")
        return self._merge_patches(blocks.flatten(0, 1))

    @staticmethod
    def feature_interval(item: EncoderWorkItem, token_start: int, token_stop: int) -> tuple[int, int]:
        """Clip the decoder interval to image rows, one token per merged row."""
        start = item.decoder_token_start
        return (min(max(token_start - start, 0), item.output_rows),
                min(max(token_stop - start, 0), item.output_rows))

    def _merge_patches(self, hidden: torch.Tensor) -> torch.Tensor:
        """Group consecutive rows into ``m x m`` blocks and run the native merger."""
        merge_area = self.spatial_merge_size ** 2
        if hidden.shape[0] % merge_area:
            raise ValueError(
                "pre-merge rows must divide evenly into merger groups; "
                f"rows={hidden.shape[0]}; merge_area={merge_area}"
            )
        return self.vision.merger(hidden)

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Run the native merger on Encoder-CP rank zero, or a graph-connected dummy elsewhere.

        Args:
            hidden: Complete pre-merge rows for a real image, or local rows for a dummy.
            item: Real image geometry, or None for a zero-valued dummy call.

        Returns:
            Merged feature rows with an autograd path to the vision tower.
        """
        merge_area = self.spatial_merge_size ** 2
        if item is None:
            # One dummy image is enough to keep every merger parameter in the graph.
            return self._merge_patches(hidden[:1].expand(merge_area, -1) * 0.0)
        feature = self._merge_patches(hidden)
        if feature.shape[0] != item.output_rows:
            raise ValueError(
                "merger output does not match the planned rows; "
                f"item_id={item.item_id}; actual_rows={feature.shape[0]}; expected_rows={item.output_rows}"
            )
        return feature


class Qwen4ExpEncoderParallelAttention(Qwen4ExpVisionAttention):
    """Structure-preserving vision attention with a segmented Ulysses path."""

    def __init__(self, config: hf.Qwen4ExpVisionConfig, *, module_fqn: str = "") -> None:
        """Create the vision attention and retain its direct-build execution path."""
        super().__init__(config)
        self.module_fqn = module_fqn

    @classmethod
    def from_source(cls, source: Qwen4ExpVisionAttention, *,
                    module_fqn: str) -> "Qwen4ExpEncoderParallelAttention":
        """Retain source projections, parameter names, dtype, and training state.

        Args:
            source: Native visual attention module to replace.
            module_fqn: Final path used by execution diagnostics.
        """
        result = cls(source.config)
        result.qkv = source.qkv
        result.proj = source.proj
        result.module_fqn = module_fqn
        result.train(source.training)
        return result

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                max_seqlen: int | None = None, **kwargs: Any) -> torch.Tensor:
        """Use native packed attention outside an active encoder execution.

        Args:
            hidden_states: Local image patch states.
            cu_seqlens: Packed image boundaries of the local segment table.
            position_embeddings: Axial RoPE cosine and sine for the local rows.
            max_seqlen: Maximum packed sequence length, unused by the segmented path.
        """
        context = current_encoder_attention_context()
        if context is None:
            return super().forward(hidden_states, cu_seqlens, position_embeddings=position_embeddings,
                                   max_seqlen=max_seqlen, **kwargs)
        context.record(self.module_fqn)
        count = hidden_states.shape[0]
        query, key, value = (
            tensor.reshape(count, self.num_heads, self.head_dim)
            for tensor in self.qkv(hidden_states).chunk(3, dim=-1)
        )
        if position_embeddings is None:
            raise ValueError(
                "segmented vision attention requires position embeddings; "
                f"module_fqn={self.module_fqn}"
            )
        cosine, sine = position_embeddings
        query, key = vision_rope(query, key, cosine, sine)
        context.validate_runtime_head_counts(
            module_fqn=self.module_fqn, query_heads=query.shape[1],
            key_heads=key.shape[1], value_heads=value.shape[1],
        )
        if context.packed_sequence_lengths is not None:
            return self._packed_forward(query, key, value, context)
        outputs = []
        for segment in context.segments:
            start = segment.packed_offset
            stop = start + segment.local_padded_length
            q = ulysses_seq_to_head(query[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            k = ulysses_seq_to_head(key[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            v = ulysses_seq_to_head(value[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            global_length = segment.local_padded_length * context.cp_mesh.size()
            key_length = global_length if segment.is_dummy else segment.item.sequence_length
            attended = _segmented_attention(q, k, v, key_length=key_length)
            outputs.append(ulysses_head_to_seq(attended, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh))
        return self.proj(torch.cat(outputs, dim=0).reshape(count, -1))

    def _packed_forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                        context: EncoderAttentionContext) -> torch.Tensor:
        """Exchange each packed tensor once and isolate attention within each image."""
        mesh = context.cp_mesh
        q, k, v = (ulysses_seq_to_head(tensor, seq_dim=0, head_dim=1, cp_mesh=mesh)
                   for tensor in (query, key, value))
        outputs = []
        start = 0
        for length in context.packed_sequence_lengths:
            stop = start + length
            outputs.append(_segmented_attention(q[start:stop], k[start:stop], v[start:stop]))
            start = stop
        rows = torch.cat(outputs, dim=0)
        if start < q.shape[0]:
            rows = functional.pad(rows, (0, 0, 0, 0, 0, q.shape[0] - start))
        local = ulysses_head_to_seq(rows, seq_dim=0, head_dim=1, cp_mesh=mesh)
        return self.proj(local.reshape(query.shape[0], -1))


def _segmented_attention(query: torch.Tensor, key: torch.Tensor,
                         value: torch.Tensor, key_length: int | None = None) -> torch.Tensor:
    """Attend one image without materializing its padding mask.

    Args:
        query: Query rows in sequence/head/dimension order, including padding.
        key: Key rows in the same order.
        value: Value rows in the same order.
        key_length: Valid key/value prefix length, or None for a complete image.

    Returns:
        Attended rows in sequence/head/dimension order.
    """
    if key_length is not None:
        key = key[:key_length]
        value = value[:key_length]
    heads, head_dim = query.shape[1:]
    query = query.transpose(0, 1).contiguous().view(1, heads, query.shape[0], head_dim)
    key = key.transpose(0, 1).contiguous().view(1, heads, key.shape[0], head_dim)
    value = value.transpose(0, 1).contiguous().view(1, heads, value.shape[0], head_dim)
    return vision_attention(query, key, value).squeeze(0)


def build_vision_attention(*, config: hf.Qwen4ExpVisionConfig, module_fqn: str = "",
                           context: Any = None) -> Qwen4ExpVisionAttention:
    """Build the encoder-parallel-capable vision attention with direct provenance."""
    del context
    return build_family(build_vision_attention, config=config, module_fqn=module_fqn)


def vision_attention_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                              context: Any) -> ModuleShardingSpec:
    """Keep direct-built vision attention parameters and activations replicated."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.axis_sizes if axis in ("tp", "cp")}
    params = {name: dict(replicated) for name, _ in module.named_parameters()}
    activations = {"hidden_states": dict(replicated)}
    outputs = {"output": dict(replicated)}
    return ModuleShardingSpec(
        params=params,
        in_src=activations,
        in_dst=activations,
        out_src=outputs,
        out_dst=outputs,
    )


register_module_family(ModuleFamily(
    name="qwen4_exp_vision_attention",
    baseline=build_vision_attention,
    variants={"encoder": f"{__name__}.Qwen4ExpEncoderParallelAttention"},
    default_variant="encoder",
    sharding=vision_attention_sharding,
))


@module_replacement
def replace_vision_attention(*, module: Qwen4ExpVisionAttention,
                             module_fqn: str, context: Any) -> Qwen4ExpEncoderParallelAttention:
    """Install the visual attention replacement independent of runtime mode."""
    del context
    return Qwen4ExpEncoderParallelAttention.from_source(module, module_fqn=module_fqn)


def get_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare model-owned visual boundaries and the runtime bridge."""
    return EncoderParallelAdapterSpec(
        # The model sharding provider and native vision attention already own all layouts.
        isolated_subtrees=(),
        attention_pattern="model.visual.blocks.*.attn",
        replacement_attention_type=Qwen4ExpEncoderParallelAttention,
        bind=Qwen4ExpVisionBridge,
    )


__all__ = [
    "Qwen4ExpEncoderParallelAttention",
    "Qwen4ExpVisionAttention",
    "Qwen4ExpVisionBridge",
    "build_vision_attention",
    "fuse_vision_features",
    "get_encoder_parallel_spec",
    "replace_vision_attention",
    "vision_rope",
]
