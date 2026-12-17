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
"""Image planning and sharded vision execution for the GLM training tower."""

from __future__ import annotations

from math import prod
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from transformers.vision_utils import get_vision_position_ids

from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.distributed.encoder_parallel.attention import encoder_attention_checkpoint_contexts
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderLocalInputs,
    EncoderSegment,
    EncoderWorkItem,
)

from .image_metadata import take_source_batch_error

_IMAGE_FIELDS = ("pixel_values", "image_grid_thw", "image_token_starts")
"""Fields the data side must provide for one image batch.

``image_token_starts`` holds each image's first decoder position in the *global*
sequence of its row. Multi-row batches use [image, (batch_index, start)].
The tower cannot derive it from ``input_ids`` because Encoder-CP only
sees its own local slice, so the data side owns that coordinate.
"""

_SUPPORTED_ATTN_IMPLEMENTATIONS = ("eager", "sdpa")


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
            "GLM-5.3 pixel_values must be a packed patch matrix; "
            f"actual_shape={tuple(pixels.shape)}; expected_rank=2"
        )
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(
            "image_grid_thw must have shape (num_images, 3); "
            f"actual_shape={tuple(grid.shape)}"
        )
    if grid.shape[0] < 1:
        raise ValueError("image_grid_thw must describe at least one image")
    temporal = grid[:, 0]
    if bool((temporal != 1).any()):
        raise ValueError(
            "GLM-5.3 encoder parallel v1 supports images only; "
            f"temporal_patches={temporal.tolist()}; video frames share image_token_id and are out of scope"
        )
    rows = int(grid.prod(-1).sum())
    if rows != pixels.shape[0]:
        raise ValueError(
            "pixel_values rows do not match image_grid_thw; "
            f"grid_rows={rows}; pixel_rows={pixels.shape[0]}; grid={grid.tolist()}"
        )


def _image_coordinates(starts: torch.Tensor, count: int, batch_size: int) -> list[tuple[int, int]]:
    """Decode row ownership without flattening a multi-row sequence."""
    if starts.dtype != torch.long:
        raise ValueError("image_token_starts must be a long tensor")
    if batch_size == 1 and starts.numel() == count:
        coordinates = [(0, start) for start in starts.reshape(-1).tolist()]
    elif starts.shape == (count, 2):
        coordinates = [tuple(pair) for pair in starts.tolist()]
    else:
        raise ValueError(
            "image_token_starts must hold one entry per image; "
            f"starts={starts.numel()}; images={count}; shape={starts.shape}"
        )
    if any(row < 0 or row >= batch_size for row, _ in coordinates):
        raise ValueError("image batch_index outside the decoder batch")
    if any(start < 0 for _, start in coordinates):
        raise ValueError("image_token_starts must be non-negative")
    return coordinates


class Glm5NextVisionParallelMixin:
    """Expose the owner's vision tower as an Encoder Parallel bridge."""

    input_fields = _IMAGE_FIELDS
    payload_field = "pixel_values"

    @property
    def empty_payload_shape(self) -> tuple[int, ...]:
        """Describe one packed patch row from the convolution geometry alone."""
        projection = self.patch_embed.proj
        width = int(projection.in_channels * prod(int(size) for size in projection.kernel_size))
        return (width,)

    @property
    def head_counts(self) -> dict[str, int]:
        """Declare the native Q/K/V head count for Ulysses validation."""
        heads = int(self.config.num_heads)
        return {"query": heads, "key": heads, "value": heads}

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject unsupported execution modes before deriving process groups.

        Args:
            options: Trainer microbatch, loss-layout and placement settings.
        """
        size = options.get("micro_batch_size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(
                "GLM-5.3 encoder parallel requires positive micro_batch_size; "
                f"micro_batch_size={options.get('micro_batch_size')}; "
                "config_path=training.micro_batch_size"
            )
        if options.get("loss_parallel"):
            raise NotImplementedError(
                "unsupported encoder loss layout; config_path=accelerator.loss_parallel"
            )
        implementation = getattr(self.config, "_attn_implementation", None)
        if implementation is not None and str(implementation) not in _SUPPORTED_ATTN_IMPLEMENTATIONS:
            raise NotImplementedError(
                "encoder parallel segments each image, so only eager and sdpa vision attention are audited; "
                f"attn_implementation={implementation}; supported={_SUPPORTED_ATTN_IMPLEMENTATIONS}"
            )
        # The native block applies attention dropout between the softmax and the
        # value product; the segmented path calls the shared vision kernel, which
        # has no dropout input. A non-zero value would therefore train a different
        # objective the moment encoder parallel is turned on, without any error.
        dropout = getattr(self.config, "attention_dropout", 0.0)
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError(
                "vision_config.attention_dropout must be a number; "
                f"actual={dropout!r}; config_path=vision_config.attention_dropout"
            )
        if float(dropout) != 0.0:
            raise NotImplementedError(
                "encoder parallel vision attention has no dropout, so attention_dropout must be 0; "
                f"attention_dropout={float(dropout)}; config_path=vision_config.attention_dropout"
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
        for name, module in self.named_modules():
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
            batch: CPU batch with ``pixel_values``, ``image_grid_thw`` and the
                global ``image_token_starts`` derived before CP sharding.

        Returns:
            One work item per image, in payload order.

        Raises:
            ValueError: For unsupported video or inconsistent image payload or decoder spans.
        """
        deferred = take_source_batch_error(batch)
        if deferred is not None:
            raise ValueError(
                "source batch rejected before CP sharding; "
                f"detail={deferred}"
            )
        for name in ("pixel_values_videos", "video_grid_thw"):
            if batch.get(name) is not None:
                raise ValueError(
                    "GLM-5.3 encoder parallel v1 supports images only; "
                    f"field={name} is present and video spans are out of scope"
                )
        if not any(batch.get(name) is not None for name in _IMAGE_FIELDS):
            return ()
        pixels = _require_tensor(batch, "pixel_values")
        grid = _require_tensor(batch, "image_grid_thw")
        _validate_grid(pixels, grid)
        starts = _require_tensor(batch, "image_token_starts")
        width = self.empty_payload_shape[0]
        if pixels.shape[1] != width:
            raise ValueError(
                "pixel_values patch width does not match the vision patch embedding; "
                f"actual={pixels.shape[1]}; expected={width}"
            )
        count = int(grid.shape[0])
        ids = batch.get("input_ids")
        coordinates = _image_coordinates(starts, count, ids.shape[0] if ids is not None else 1)
        merge = self.spatial_merge_size
        merge_area = merge * merge
        items = []
        offset = 0
        for index in range(count):
            temporal, height, patch_width = (int(value) for value in grid[index])
            # Merge blocks are cut straight out of the packed row order, exactly as upstream
            # does, so both axes must be whole multiples of the merge size. Checking only
            # ``t * h * w % m ** 2`` would let, for example, (4, 3) through with m = 2 and
            # then group rows across an image row boundary.
            if height % merge or patch_width % merge:
                raise ValueError(
                    "image height and width must divide by the connector merge size; "
                    f"item_id={index}; height={height}; width={patch_width}; merge_size={merge}"
                )
            rows = temporal * height * patch_width
            output_rows = rows // merge_area
            items.append(EncoderWorkItem(
                item_id=index,
                batch_index=coordinates[index][0],
                sequence_length=rows,
                output_rows=output_rows,
                decoder_token_start=coordinates[index][1],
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
        return self.rotary_pos_emb(reference, position_ids)

    def _pack_local_inputs(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                           segments: Sequence[EncoderSegment]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack patch rows, their RoPE coefficients, and the packed segment boundaries."""
        if isinstance(batch, EncoderLocalInputs):
            patches = batch.patches
        else:
            pixels = batch.get("pixel_values")
            device = pixels.device if pixels is not None else self.patch_embed.proj.weight.device
            patches = self.pack_payload(batch, segments, device=device)
        counts = [segment.local_padded_length for segment in segments]
        total = sum(counts)
        if patches.shape[0] != total:
            raise ValueError(
                "packed patch count does not match the segment table; "
                f"packed={patches.shape[0]}; expected={total}"
            )
        hidden = self.patch_embed(patches)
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
        """Run patch embedding, the ViT blocks and the final norm on packed shards.

        Args:
            batch: Prepared local patches, or a native bundle for direct callers.
            segments: This Encoder-CP rank's padded image shards.

        Returns:
            Local packed pre-merge hidden rows.
        """
        hidden, cosine, sine, cu_seqlens = self._pack_local_inputs(batch, segments)
        for block in self.blocks:
            hidden = block(hidden, cu_seqlens=cu_seqlens, position_embeddings=(cosine, sine))
        return self.post_layernorm(hidden)

    def _merge_patches(self, hidden: torch.Tensor) -> torch.Tensor:
        """Group rows into ``m x m`` blocks and run the native connector."""
        merge = self.spatial_merge_size
        area = merge * merge
        if hidden.shape[0] % area:
            raise ValueError(
                "pre-merge rows must divide evenly into connector merge groups; "
                f"rows={hidden.shape[0]}; merge_area={area}"
            )
        grouped = hidden.view(-1, merge, merge, hidden.shape[-1]).permute(0, 3, 1, 2)
        downsampled = self.downsample(grouped).view(-1, self.config.out_hidden_size)
        return self.merger(downsampled)

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Run the native connector on Encoder-CP rank zero, or a graph-connected dummy elsewhere.

        Args:
            hidden: Complete pre-merge rows for a real image, or local rows for a dummy.
            item: Real image geometry, or None for a zero-valued dummy call.

        Returns:
            Merged feature rows with an autograd path to the vision tower.
        """
        if item is None:
            merge = self.spatial_merge_size
            # One dummy image is enough to keep every connector parameter in the graph.
            return self._merge_patches(hidden[:1].expand(merge * merge, -1) * 0.0)
        feature = self._merge_patches(hidden)
        if feature.shape[0] != item.output_rows:
            raise ValueError(
                "connector output does not match the planned rows; "
                f"item_id={item.item_id}; actual_rows={feature.shape[0]}; expected_rows={item.output_rows}"
            )
        return feature

    def estimate_work_cost(self, items: Sequence[EncoderWorkItem],
                           encoder_cp_size: int) -> dict[int, float]:
        """Estimate ViT matrix FLOPs for FLOPs-balanced Encoder-DP buckets.

        The attention term stays quadratic in the packed sequence length; the
        linear term covers QKV/output projections and the gated MLP, matching
        the DeepSeek V4.1 reference cost model. Each image's total work is
        divided by ``encoder_cp_size`` because the planner balances the work one
        Encoder-CP rank actually performs. Callers must not divide again.

        Args:
            items: Images to assign to Encoder-DP buckets.
            encoder_cp_size: Common sequence-sharding degree of those buckets.

        Returns:
            Positive per-rank cost in arbitrary FLOP units for every image ID.
        """
        width = int(self.config.hidden_size)
        blocks = list(self.blocks)
        linear = sum(8 * width * width + 6 * width * int(block.mlp.down_proj.in_features)
                     for block in blocks)
        quadratic = 4 * len(blocks) * width
        return {
            item.item_id: (quadratic * item.sequence_length ** 2
                           + linear * item.sequence_length) / encoder_cp_size
            for item in items
        }

    @property
    def projector_patch_count(self) -> int:
        """Number of raster patches merged into each decoder row."""
        return self.spatial_merge_size ** 2

    def projector_input_indices(self, item: EncoderWorkItem, start: int,
                                stop: int) -> torch.Tensor:
        """Map merged rows to their raster patch indices.

        GLM-5.3 groups merge blocks straight out of the packed row order, so
        row ``i`` consumes patch rows ``[i * area, (i + 1) * area)`` and no
        spatial padding index (-1) can occur.

        Args:
            item: Image geometry for the spatial merge.
            start: First requested output row within the image.
            stop: Exclusive end of the requested output rows.
        """
        if not 0 <= start <= stop <= item.output_rows:
            raise ValueError(
                "projector row interval is outside the image; "
                f"item_id={item.item_id}; start={start}; stop={stop}; rows={item.output_rows}"
            )
        area = self.projector_patch_count
        return torch.arange(start * area, stop * area, dtype=torch.int64)

    def project_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        """Project pre-grouped merge blocks through the native connector.

        Args:
            blocks: Spatial patches in [output_rows, patches_per_block, channels] order.
        """
        area = self.projector_patch_count
        if blocks.ndim != 3 or blocks.shape[1] != area:
            raise ValueError(
                "projector blocks must be [rows, patches_per_block, channels]; "
                f"shape={tuple(blocks.shape)}; patches_per_block={area}"
            )
        return self._merge_patches(blocks.reshape(-1, blocks.shape[-1]))

    @staticmethod
    def feature_interval(item: EncoderWorkItem, token_start: int,
                         token_stop: int) -> tuple[int, int]:
        """Map a decoder token interval to merged feature rows.

        The GLM-5.3 decoder stores one token per merged row without separators,
        so the mapping is linear and only needs clamping to the image span.

        Args:
            item: Image token span and spatial output geometry.
            token_start: First token owned by this decoder rank.
            token_stop: Exclusive end of the decoder token interval.
        """
        rows = item.output_rows
        return (
            min(max(token_start - item.decoder_token_start, 0), rows),
            min(max(token_stop - item.decoder_token_start, 0), rows),
        )


def bind_vision_tower(model: nn.Module) -> Glm5NextVisionParallelMixin:
    """Return the model's vision tower after checking the replacement contract.

    Args:
        model: Constructed model or a shell exposing ``model.visual``.

    Returns:
        The tower that owns the Encoder-CP execution surface.
    """
    backbone = getattr(model, "model", model)
    vision = getattr(backbone, "visual", None)
    if vision is None:
        raise ValueError("GLM-5.3 encoder parallel requires an enabled model.visual tower")
    if not isinstance(vision, Glm5NextVisionParallelMixin):
        raise TypeError(
            "model.visual must be built as Glm5NextVisionModel; "
            f"actual_type={type(vision).__name__}; "
            "construct the model with the GLM training loader"
        )
    return vision


__all__ = ["Glm5NextVisionParallelMixin", "bind_vision_tower"]
