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
"""V4.1 image geometry, rotary vision attention and encoder-parallel integration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.components.ops import rms_norm_fp32_affine, vision_attention
from hyper_parallel.components.quantization.functional._saved_quantized import save_weight_references
from hyper_parallel.components.quantization.functional.base_linear_func import LinearStrategy
from hyper_parallel.components.quantization.tensor import QuantizedTensor
from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.distributed.context_parallel.ulysses_overlap import (
    UlyssesQKVA2AState,
    UlyssesInputA2AState,
    finish_qkv_inputs,
    launch_input_a2a,
)
from hyper_parallel.distributed.context_parallel import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    current_encoder_attention_context,
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderParallelAdapterSpec,
    EncoderLocalInputs,
    EncoderSegment,
    EncoderWorkItem,
)


def _vision_cos_sin(
        grid_height: int,
        grid_width: int,
        rope_dim: int,
        rope_theta: float,
        device: torch.device,
        *,
        patch_start: int = 0,
        patch_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build DeepSeek's flattened 2D RoPE coefficients for one image grid."""
    inverse_frequency = 1.0 / (
        rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    count = grid_height * grid_width if patch_count is None else patch_count
    positions = torch.arange(patch_start, patch_start + count, device=device)
    frequencies = torch.stack((positions // grid_width, positions % grid_width), dim=-1).unsqueeze(-1).float()
    frequencies = (frequencies * inverse_frequency).flatten(1)
    return frequencies.cos().unsqueeze(1), frequencies.sin().unsqueeze(1)


def _apply_vision_rotary(
        tensor: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
) -> torch.Tensor:
    """Apply the released split-half 2D RoPE convention to vision Q or K."""
    data_type = tensor.dtype
    first_half, second_half = tensor.float().chunk(2, dim=-1)
    return torch.cat((first_half * cosine - second_half * sine, second_half * cosine + first_half * sine), dim=-1).to(
        data_type
    )


def _vision_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_length: int | None = None,
) -> torch.Tensor:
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
    # Canonical singleton strides are required by native attention entry points.
    query = query.transpose(0, 1).contiguous().view(1, heads, query.shape[0], head_dim)
    key = key.transpose(0, 1).contiguous().view(1, heads, key.shape[0], head_dim)
    value = value.transpose(0, 1).contiguous().view(1, heads, value.shape[0], head_dim)
    return vision_attention(query, key, value).squeeze(0)


def _vision_packed_attention(query: torch.Tensor, key: torch.Tensor,
                             value: torch.Tensor, lengths: tuple[int, ...]) -> torch.Tensor:
    """Attend each image independently with its own valid keys."""
    return torch.cat([_vision_attention(q, k, v) for q, k, v in
                      zip(query.split(lengths), key.split(lengths), value.split(lengths))], dim=0)


class DeepseekV41VisionRMSNorm(RMSNormModule):
    """Retain vision scales in FP32 and round after affine multiplication."""

    rms_norm_cast_order = "after_weight"
    fp32_weight = True
    fp32_parameter_names = ("weight",)

    def __init__(self, hidden_size: int, eps: float = 1.0e-6) -> None:
        """Initialize the vision direct scale in FP32."""
        super().__init__(hidden_size=hidden_size, eps=eps)
        self.float()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> DeepseekV41VisionRMSNorm:
        """Preserve loaded FP32 scales and gradients during model dtype conversion."""
        protected = {id(self.weight)}
        if self.weight.grad is not None:
            protected.add(id(self.weight.grad))

        def preserve_scale(tensor: torch.Tensor) -> torch.Tensor:
            """Move protected tensors without rounding their loaded values.

            Args:
                tensor: Parameter, gradient or buffer being transformed.
            """
            converted = fn(tensor)
            if id(tensor) not in protected or converted.dtype == torch.float32:
                return converted
            return (converted.float() if tensor.is_meta
                    else tensor.to(device=converted.device, dtype=torch.float32))

        return super()._apply(preserve_scale, recurse=recurse)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize and scale in FP32 before restoring the activation dtype.

        Args:
            hidden_states: Activations normalized over their final dimension.

        Returns:
            Scaled normalized activations in the input dtype.
        """
        return rms_norm_fp32_affine(hidden_states, self.weight, self.eps)


class DeepseekV41VisionAttention(nn.Module):
    """Bidirectional full-image attention with DeepSeek 2D RoPE."""

    _qkv_cls = Linear

    def __init__(self, hidden_size: int, num_attention_heads: int) -> None:
        """Create fused QKV and output projections.

        Args:
            hidden_size: Vision hidden dimension.
            num_attention_heads: Number of equal-size attention heads.
        """
        super().__init__()
        if hidden_size % num_attention_heads:
            raise ValueError("vision hidden_size must divide evenly into num_attention_heads")
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        # Keep the released checkpoint names (wqkv / wo) stable for future
        # full-checkpoint loading.
        self.wqkv = self._qkv_cls.from_shape(hidden_size, 3 * hidden_size, bias=True, name="wqkv")
        self.wo = Linear.from_shape(hidden_size, hidden_size, bias=True, name="wo")

    def forward(
            self,
            hidden_states: torch.Tensor,
            cosine: torch.Tensor,
            sine: torch.Tensor,
    ) -> torch.Tensor:
        """Run full bidirectional attention for one image's patch sequence.

        Args:
            hidden_states: Image patches in raster order.
            cosine: Two-dimensional rotary cosine values.
            sine: Two-dimensional rotary sine values.
        """
        token_count = hidden_states.shape[0]
        query, key, value = (
            value.view(token_count, self.num_attention_heads, self.head_dim)
            for value in self.wqkv(hidden_states).chunk(3, dim=-1)
        )
        query = _apply_vision_rotary(query, cosine, sine)
        key = _apply_vision_rotary(key, cosine, sine)
        attention_output = _vision_attention(query, key, value)
        return self.wo(attention_output.reshape(token_count, -1))


_IMAGE_FIELDS = (
    "pixel_values", "image_patch_offsets", "image_vit_grid_hw", "image_llm_grid_hw",
    "image_batch_indices", "image_token_starts",
)


@lru_cache(maxsize=64)
def _spatial_projector_indices(height: int, width: int, ratio: int) -> torch.Tensor:
    """Cache CPU spatial block indices; callers must not mutate the returned table."""
    output_height = (height + ratio - 1) // ratio
    output_width = (width + ratio - 1) // ratio
    rows = torch.arange(output_height * output_width, dtype=torch.int64, device="cpu").unsqueeze(1)
    offsets = torch.arange(ratio * ratio, dtype=torch.int64, device="cpu").unsqueeze(0)
    patch_row = rows.div(output_width, rounding_mode="floor") * ratio + offsets.div(ratio, rounding_mode="floor")
    patch_col = rows.remainder(output_width) * ratio + offsets.remainder(ratio)
    indices = patch_row * width + patch_col
    return indices.masked_fill((patch_row >= height) | (patch_col >= width), -1)


def _bundle_shapes_valid(pixels: torch.Tensor, offsets: torch.Tensor,
                         vit_hw: torch.Tensor, llm_hw: torch.Tensor,
                         indices: torch.Tensor, starts: torch.Tensor, count: int) -> bool:
    """Check tensor ranks and image counts before reading individual values."""
    return (pixels.ndim == 4 and count > 0 and vit_hw.shape == (count, 2)
            and llm_hw.shape == (count, 2) and offsets.numel() == count + 1
            and indices.numel() == count and starts.numel() == count)


def _offsets_valid(values: Sequence[int], patch_count: int) -> bool:
    """Check image patch offsets cover a single monotonic payload."""
    return (values[0] == 0 and values[-1] == patch_count
            and all(left <= right for left, right in zip(values, values[1:])))


def _invalid_image_items(vit_hw: torch.Tensor, llm_hw: torch.Tensor,
                         indices: torch.Tensor, starts: torch.Tensor,
                         offsets: Sequence[int]) -> list[int]:
    """Locate image records whose grid or decoder metadata is invalid."""
    invalid = []
    for index in range(vit_hw.shape[0]):
        vit_h, vit_w = (int(value) for value in vit_hw[index])
        llm_h, llm_w = (int(value) for value in llm_hw[index])
        if (min(vit_h, vit_w, llm_h, llm_w) <= 0
                or offsets[index + 1] - offsets[index] != vit_h * vit_w
                or int(indices[index]) != 0 or int(starts[index]) < 0):
            invalid.append(index)
    return invalid


def _validate_image_bundle(batch: Mapping[str, Any]) -> int:
    """Validate image metadata tensors and return the image count."""
    non_tensors = [name for name in _IMAGE_FIELDS if not torch.is_tensor(batch[name])]
    if non_tensors:
        raise ValueError(f"image metadata must be tensors; non_tensors={non_tensors}")
    pixels = batch["pixel_values"]
    offsets = batch["image_patch_offsets"].reshape(-1)
    vit_hw = batch["image_vit_grid_hw"]
    llm_hw = batch["image_llm_grid_hw"]
    indices = batch["image_batch_indices"].reshape(-1)
    starts = batch["image_token_starts"].reshape(-1)
    count = int(vit_hw.shape[0]) if vit_hw.ndim == 2 else -1
    shapes_valid = _bundle_shapes_valid(pixels, offsets, vit_hw, llm_hw, indices, starts, count)
    offset_values = [int(value) for value in offsets] if shapes_valid else []
    offsets_valid = shapes_valid and _offsets_valid(offset_values, pixels.shape[0])
    invalid = _invalid_image_items(vit_hw, llm_hw, indices, starts, offset_values) if offsets_valid else []
    if not shapes_valid or not offsets_valid or invalid:
        raise ValueError(
            "invalid DeepSeek image metadata bundle; "
            f"valid_shapes={shapes_valid}; valid_offsets={offsets_valid}; invalid_items={invalid}"
        )
    return count


def build_deepseek_v41_work_items(batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
    """Convert the native image metadata bundle into model-neutral work.

    Args:
        batch: DeepSeek Omni batch with native image fields.
    """
    input_ids = batch.get("input_ids")
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            "DeepSeek-V4.1 encoder parallel requires input flattened before CP to [1, sequence]; "
            f"input_shape={getattr(input_ids, 'shape', None)}"
        )
    present = [batch.get(name) is not None for name in _IMAGE_FIELDS]
    if not any(present):
        return ()
    if not all(present):
        missing = [name for name in _IMAGE_FIELDS if batch.get(name) is None]
        raise ValueError(f"incomplete DeepSeek image metadata bundle: missing={missing}")
    if batch.get("token_types") is None:
        raise ValueError("DeepSeek image inputs require token_types")
    count = _validate_image_bundle(batch)
    items = []
    for index in range(count):
        vit_h, vit_w = (int(value) for value in batch["image_vit_grid_hw"][index])
        llm_h, llm_w = (int(value) for value in batch["image_llm_grid_hw"][index])
        items.append(EncoderWorkItem(
            item_id=index, batch_index=int(batch["image_batch_indices"][index]),
            sequence_length=vit_h * vit_w, output_rows=llm_h * llm_w,
            decoder_token_start=int(batch["image_token_starts"][index]),
            decoder_token_length=llm_h * (llm_w + 1) + 2,
            payload_start=int(batch["image_patch_offsets"][index]),
            payload_stop=int(batch["image_patch_offsets"][index + 1]),
            metadata={"vit_hw": (vit_h, vit_w), "llm_hw": (llm_h, llm_w)},
        ))
    return tuple(items)


class DeepseekV41VisionBridge:
    """Bind native DeepSeek image operators to one constructed model."""

    input_fields = _IMAGE_FIELDS
    payload_field = "pixel_values"

    def __init__(self, model: nn.Module) -> None:
        """Keep direct references to the existing ViT and aligner modules."""
        backbone = getattr(model, "model", model)
        if backbone.vision is None or backbone.aligner is None:
            raise ValueError("DeepSeek vision and aligner must be enabled")
        self.vision = backbone.vision
        self.aligner = backbone.aligner

    @property
    def empty_payload_shape(self) -> tuple[int, int, int]:
        """Describe a dummy patch without allocating model-device storage."""
        return (3, self.vision.patch_size, self.vision.patch_size)

    @property
    def head_counts(self) -> dict[str, int]:
        """Declare the native Q/K/V head count for Ulysses validation."""
        return {name: self.vision.num_attention_heads for name in ("query", "key", "value")}

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject model-specific execution modes before deriving process groups.

        Args:
            options: Trainer microbatch and loss-layout settings.
        """
        if options.get("loss_parallel"):
            raise NotImplementedError(
                "unsupported encoder loss layout; config_path=accelerator.loss_parallel"
            )
        supported = {id(block) for block in self.vision.blocks
                     if isinstance(block, CheckpointWrapper)
                     and block.checkpoint_kwargs.get("context_fn") is encoder_attention_checkpoint_contexts
                     and block.checkpoint_kwargs.get("early_stop") is False}
        forbidden = [name for name, module in self.vision.named_modules()
                     if isinstance(module, CheckpointWrapper) and id(module) not in supported]
        forbidden.extend(name for name, module in self.aligner.named_modules()
                         if isinstance(module, CheckpointWrapper))
        if forbidden:
            raise RuntimeError(f"encoder requires context-preserving full vision-block checkpoints: {forbidden}")

    def parse_images(self, batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
        """Validate native image metadata and expose complete image jobs.

        Args:
            batch: Native DeepSeek image fields, normally on the CPU before transport.

        Returns:
            Validated image jobs in their original order.
        """
        items = build_deepseek_v41_work_items(batch)
        if items and tuple(batch["pixel_values"].shape[1:]) != self.empty_payload_shape:
            raise ValueError(f"pixel_values patches must have shape {self.empty_payload_shape}")
        return items

    def estimate_work_cost(self, items: Sequence[EncoderWorkItem], encoder_cp_size: int) -> dict[int, float]:
        """Estimate ViT matrix FLOPs, without calibrated timing or projector costs.

        Args:
            items: Images to assign to Encoder-DP buckets.
            encoder_cp_size: Common sequence-sharding degree of those buckets.

        Returns:
            Costs including attention, QKV/output projection, and SwiGLU.
        """
        width = self.vision.hidden_size
        linear = sum(8 * width * width + 6 * width * block.mlp.intermediate_size
                     for block in self.vision.blocks)
        quadratic = 4 * len(self.vision.blocks) * width
        return {item.item_id: (quadratic * item.sequence_length ** 2 + linear * item.sequence_length)
                / encoder_cp_size for item in items}

    def pack_payload(self, batch: Mapping[str, Any], segments: Sequence[EncoderSegment],
                     *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Copy only the selected patch intervals and zero padding into one buffer.

        Args:
            batch: Native image bundle retained on its source device.
            segments: Ordered image intervals assigned to the destination rank.
            device: Device of the packed output; CPU for training input transport.

        Returns:
            Packed patches with explicit zero padding and dummy rows.
        """
        pixels = batch.get("pixel_values")
        dtype = pixels.dtype if pixels is not None else torch.float32
        count = sum(segment.local_padded_length for segment in segments)
        packed = torch.zeros((count, *self.empty_payload_shape), dtype=dtype, device=device)
        for segment in segments:
            if segment.is_dummy or not segment.local_valid_length:
                continue
            if pixels is None:
                raise ValueError("real image segment requires pixel_values")
            start = segment.item.payload_start + segment.local_start
            length = segment.local_valid_length
            packed[segment.packed_offset:segment.packed_offset + length].copy_(pixels[start:start + length])
        return packed

    def _pack_local_inputs(self, batch: Mapping[str, Any] | EncoderLocalInputs, segments: Sequence[EncoderSegment]
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack image shards and identity RoPE for padded positions."""
        vision = self.vision
        if isinstance(batch, EncoderLocalInputs):
            patches = batch.patches
        else:
            pixels = batch.get("pixel_values")
            device = pixels.device if pixels is not None else vision.patch_embed.proj.weight.device
            patches = self.pack_payload(batch, segments, device=device)
        cosine_parts = []
        sine_parts = []
        for segment in segments:
            if segment.is_dummy:
                cosine = torch.ones((segment.local_padded_length, 1, vision.rope_dim),
                                    dtype=torch.float32, device=patches.device)
                sine = torch.zeros_like(cosine)
            else:
                item = segment.item
                pad_count = segment.local_padded_length - segment.local_valid_length
                cosine, sine = _vision_cos_sin(
                    *item.metadata["vit_hw"], vision.rope_dim, vision.rope_theta, patches.device,
                    patch_start=segment.local_start, patch_count=segment.local_valid_length,
                )
                if pad_count:
                    cosine = torch.cat((cosine, torch.ones((pad_count, 1, vision.rope_dim),
                                                           device=cosine.device, dtype=cosine.dtype)))
                    sine = torch.cat((sine, torch.zeros((pad_count, 1, vision.rope_dim),
                                                        device=sine.device, dtype=sine.dtype)))
            cosine_parts.append(cosine)
            sine_parts.append(sine)
        return patches, torch.cat(cosine_parts), torch.cat(sine_parts)

    def encode_local(self, batch: Mapping[str, Any] | EncoderLocalInputs,
                     segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Run native patch embedding, ViT blocks and final norm on packed shards.

        Args:
            batch: Prepared local device patches, or a native bundle for direct callers.
            segments: This Encoder-CP rank's padded image shards.

        Returns:
            Local packed ViT hidden rows.
        """
        patches, cosine, sine = self._pack_local_inputs(batch, segments)
        if patches.shape[0] != sum(segment.local_padded_length for segment in segments):
            raise ValueError("packed patch count does not match segment table")
        hidden = self.vision.patch_embed(patches)
        for block in self.vision.blocks:
            hidden = block(hidden, cosine, sine)
        return self.vision.norm(hidden)

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Run real aligner on ECP rank zero or a graph-connected dummy elsewhere.

        Args:
            hidden: Complete ViT rows for a real image, or local rows for a dummy.
            item: Real image geometry, or None for a zero-valued dummy call.

        Returns:
            Native aligner output with an autograd path to the ViT.
        """
        if item is None:
            ratio = self.aligner.downsample_ratio
            hidden = hidden[:1].expand(ratio * ratio, -1) * 0.0
            height, width = ratio, ratio
        else:
            height, width = item.metadata["vit_hw"]
        return self.aligner(hidden, height, width)

    @property
    def projector_patch_count(self) -> int:
        """Number of spatial patches contributing to each independent output row."""
        return self.aligner.downsample_ratio ** 2

    def projector_input_indices(self, item: EncoderWorkItem, start: int, stop: int) -> torch.Tensor:
        """Map output rows to raster patch indices; -1 denotes spatial padding.

        Args:
            item: Image geometry for the spatial merge.
            start: First requested output row within the image.
            stop: Exclusive end of the requested output rows.
        """
        height, width = item.metadata["vit_hw"]
        ratio = self.aligner.downsample_ratio
        return _spatial_projector_indices(height, width, ratio)[start:stop]

    def project_blocks(self, blocks: torch.Tensor) -> torch.Tensor:
        """Project packed spatial blocks through the original aligner module.

        Args:
            blocks: Spatial patches in [output_rows, patches_per_block, channels] order.
        """
        merged = blocks.transpose(1, 2).reshape(blocks.shape[0], self.aligner.w1.in_features)
        return self.aligner(merged, input_is_merged=True)

    @staticmethod
    def feature_interval(item: EncoderWorkItem, token_start: int, token_stop: int) -> tuple[int, int]:
        """Count IMAGE rows preceding the local text interval, excluding markers.

        Args:
            item: Image token span and spatial output geometry.
            token_start: First token owned by this decoder rank.
            token_stop: Exclusive end of the decoder token interval.
        """
        height, width = item.metadata["llm_hw"]
        result = []
        for token in (token_start, token_stop):
            offset = min(max(token - item.decoder_token_start - 1, 0), height * (width + 1))
            full_rows, remainder = divmod(offset, width + 1)
            result.append(full_rows * width + min(remainder, width))
        return tuple(result)


def _exchange_encoder_qkv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                          context: EncoderAttentionContext) -> tuple[torch.Tensor, ...]:
    """Exchange three equal-shaped inputs together while retaining contiguous TND views."""
    if context.cp_mesh.size() == 1:
        return query, key, value
    packed = torch.stack((query, key, value), dim=0)
    return ulysses_seq_to_head(packed, seq_dim=1, head_dim=2, cp_mesh=context.cp_mesh).unbind(0)


class _EncoderQKVProjection(torch.autograd.Function):
    """Project one Q/K/V block while retaining the fused FSDP weight owner."""

    @staticmethod
    def _block(weight: QuantizedTensor, index: int, *, rowwise: bool) -> QuantizedTensor:
        """Use the grouped layout to split MX scale pairs at Q/K/V boundaries."""
        grouped = weight.grouped_view(3, rowwise=rowwise)
        direction = "row" if rowwise else "col"
        data = grouped.row_data if rowwise else grouped.col_data
        scale = grouped.row_scale if rowwise else grouped.col_scale
        block_scale = scale[index] if scale.ndim > 1 else scale[index:index + 1]
        return type(weight)(
            grouped.shape[1:], weight.dtype, quantizer=weight.quantizer, requires_grad=weight.requires_grad,
            **{f"{direction}_data": data[index], f"{direction}_scale": block_scale},
        )

    @staticmethod
    def forward(ctx: Any, inputs: torch.Tensor, weight: torch.Tensor,
                strategy: LinearStrategy, index: int) -> torch.Tensor:
        """Select a forward block without retaining its gathered buffers."""
        if not isinstance(weight, QuantizedTensor):
            raise TypeError("QKV weights must be prepared by prepare_quantized_parameters before forward")
        ctx.index, ctx.weight_shape = index, weight.shape
        block = _EncoderQKVProjection._block(weight, index, rowwise=True)
        output = strategy.forward(ctx, inputs, block)
        save_weight_references(ctx, weight)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple:
        """Read refreshed column buffers and accumulate into the fused parameter layout."""
        strategy = ctx.strategy
        grad_quant, activation, weight = strategy.prepare_backward(ctx, gradient)
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            block = _EncoderQKVProjection._block(weight, ctx.index, rowwise=False)
            grad_input = strategy.dgrad(ctx, grad_quant, block)
        if ctx.needs_input_grad[1]:
            selected = strategy.wgrad(ctx, grad_quant, activation)
            grad_weight = selected.new_zeros(ctx.weight_shape)
            grad_weight.view(3, *selected.shape)[ctx.index].copy_(selected)
        grad_quant.update_usage(rowwise=False, colwise=False)
        return grad_input, grad_weight, None, None


class _EncoderQKVLinear(Linear):
    """Keep split projections inside the original FSDP-managed module boundary."""

    def _project_block(self, tensor: torch.Tensor, index: int) -> torch.Tensor:
        """Read one block in checkpoint order (Q, K, V) inside the managed module."""
        width = self.out_features // 3
        rows = slice(index * width, (index + 1) * width)
        bias = None if self.bias is None else self.bias[rows]
        if self.strategy is None:
            return self.project(tensor, self.weight[rows], bias)
        output = _EncoderQKVProjection.apply(tensor, self.weight, self.strategy, index)
        return output if bias is None else output + bias

    def forward(self, tensor: torch.Tensor, *, context: EncoderAttentionContext | None = None,
                heads: int = 0, cosine: torch.Tensor | None = None,
                sine: torch.Tensor | None = None) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Project V/K/Q in order, pairing each input transfer with its inverse.

        Args:
            tensor: Input patch activations.
            context: Active encoder exchange, if any.
            heads: Number of attention heads.
            cosine: Local rotary cosine factors.
            sine: Local rotary sine factors.
        """
        if context is None:
            return super().forward(tensor)
        count, width = tensor.shape[0], self.out_features // 3
        dim = width // heads
        state = UlyssesQKVA2AState(*(UlyssesInputA2AState(context.cp_mesh) for _ in range(3)))
        value = self._project_block(tensor, 2).view(1, count, heads, dim)
        key_input = launch_input_a2a(value, tensor, state.value, overlap_backward=True)
        key = self._project_block(key_input, 1).view(count, heads, dim)
        key = _apply_vision_rotary(key, cosine, sine).unsqueeze(0)
        query_input = launch_input_a2a(key, key_input, state.key, overlap_backward=True)
        query = self._project_block(query_input, 0).view(count, heads, dim)
        query = _apply_vision_rotary(query, cosine, sine).unsqueeze(0)
        return tuple(value.squeeze(0) for value in finish_qkv_inputs(query, state, overlap_backward=True))


class DeepseekV41EncoderParallelAttention(DeepseekV41VisionAttention):
    """Structure-preserving attention with an active segmented Ulysses path."""

    _qkv_cls = _EncoderQKVLinear

    def __init__(self, hidden_size: int, num_attention_heads: int, *, module_fqn: str) -> None:
        """Keep the block path used by runtime coverage and replay checks."""
        super().__init__(hidden_size, num_attention_heads)
        self.module_fqn = module_fqn

    def forward(self, hidden_states: torch.Tensor, cosine: torch.Tensor,
                sine: torch.Tensor) -> torch.Tensor:
        """Use native full attention outside an active encoder execution.

        Args:
            hidden_states: Local image patch states.
            cosine: Rotary cosine coefficients for local patches.
            sine: Rotary sine coefficients for local patches.
        """
        context = current_encoder_attention_context()
        if context is None:
            return super().forward(hidden_states, cosine, sine)
        context.record(self.module_fqn)
        count = hidden_states.shape[0]
        if context.overlap and context.cp_mesh.size() > 1:
            if context.packed_sequence_lengths is None:
                raise ValueError("encoder_parallel.overlap requires packed attention")
            context.validate_runtime_head_counts(
                module_fqn=self.module_fqn, query_heads=self.num_attention_heads,
                key_heads=self.num_attention_heads, value_heads=self.num_attention_heads,
            )
            query, key, value = self.wqkv(
                hidden_states, context=context, heads=self.num_attention_heads, cosine=cosine, sine=sine,
            )
            return self._packed_output(query, key, value, context, count)
        query, key, value = (tensor.view(count, self.num_attention_heads, self.head_dim)
                             for tensor in self.wqkv(hidden_states).chunk(3, dim=-1))
        query = _apply_vision_rotary(query, cosine, sine)
        key = _apply_vision_rotary(key, cosine, sine)
        context.validate_runtime_head_counts(
            module_fqn=self.module_fqn, query_heads=query.shape[1],
            key_heads=key.shape[1], value_heads=value.shape[1],
        )
        if context.packed_sequence_lengths is not None:
            q, k, v = _exchange_encoder_qkv(query, key, value, context)
            return self._packed_output(q, k, v, context, count)
        outputs = []
        for segment in context.segments:
            start = segment.packed_offset
            stop = start + segment.local_padded_length
            q, k, v = _exchange_encoder_qkv(query[start:stop], key[start:stop], value[start:stop], context)
            global_length = segment.local_padded_length * context.cp_mesh.size()
            key_length = global_length if segment.is_dummy else segment.item.sequence_length
            attended = _vision_attention(q, k, v, key_length=key_length)
            outputs.append(ulysses_head_to_seq(attended, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh))
        return self.wo(torch.cat(outputs, dim=0).reshape(count, -1))

    def _packed_output(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                       context: EncoderAttentionContext, count: int) -> torch.Tensor:
        """Run image-isolated attention on completed inputs and return local rows."""
        valid = sum(context.packed_sequence_lengths)
        attended = _vision_packed_attention(query[:valid], key[:valid], value[:valid],
                                            context.packed_sequence_lengths)
        if query.shape[0] != valid:
            attended = functional.pad(attended, (0, 0, 0, 0, 0, query.shape[0] - valid))
        output = ulysses_head_to_seq(attended, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
        return self.wo(output.reshape(count, -1))


def deepseek_v41_vision_attention(
    *, hidden_size: int, num_attention_heads: int, module_fqn: str, context: Mapping[str, Any] | None = None,
) -> DeepseekV41EncoderParallelAttention:
    """Build one ViT attention that also runs locally outside an encoder context."""
    return build_family(
        deepseek_v41_vision_attention, hidden_size=hidden_size, num_attention_heads=num_attention_heads,
        module_fqn=module_fqn, context=context,
    )


register_module_family(ModuleFamily(
    name="deepseek_v41_vision_attention", baseline=deepseek_v41_vision_attention,
    variants={"encoder": f"{__name__}.DeepseekV41EncoderParallelAttention"}, default_variant="encoder",
))


def get_deepseek_v41_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare model-owned visual boundaries and the runtime bridge."""
    return EncoderParallelAdapterSpec(
        isolated_subtrees=("model.vision", "model.aligner"),
        attention_pattern="model.vision.blocks.*.attn",
        replacement_attention_type=DeepseekV41EncoderParallelAttention,
        bind=DeepseekV41VisionBridge,
    )
