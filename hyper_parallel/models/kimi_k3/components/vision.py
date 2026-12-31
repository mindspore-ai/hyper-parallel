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
"""Complete K3 temporal-pooling vision family with separate QKV width and complex axial positions.

Vision equations and state names are adapted from the pinned Moonshot K3 source.
The vision family returns grouped patches for K3 to fuse with text embeddings.
"""
from __future__ import annotations

from collections.abc import Sequence
from copy import copy
import math
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.components.ops import vision_attention
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderSegment
from hyper_parallel.models.kimi_k3.components.vision_attention import kimi_k3_vision_attention
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import replicated_sharding
from hyper_parallel.models.kimi_k3.data.packed_runtime import pooled_image_lengths, validate_patches
from hyper_parallel.models.materialization import register_rebuildable_buffer


def prepare_media_inputs(
    tower: nn.Module, reference: torch.Tensor, pixels: torch.Tensor | None, grid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use one masked patch group for text-only microbatches to keep visual FSDP calls aligned."""
    if (pixels is None) != (grid is None):
        raise ValueError("K3 requires pixel_values and image_grid_thw together")
    if pixels is not None:
        return pixels, grid
    height, width = tower.merge_kernel_size
    dtype = reference.dtype if reference.is_floating_point() else torch.float32
    pixels = reference.new_zeros((height * width, 3, *tower.patch_embed.patch_size), dtype=dtype)
    return pixels, torch.tensor([[1, height, width]], device="cpu")


def project_media(tower: nn.Module, projector: nn.Module, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Return pooled rows in the same media order used by the K3 token indices."""
    return torch.cat(projector(tower(pixels, grid.cpu())), dim=0).contiguous()


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Compute clip-local dense attention using host sequence boundaries."""
    seq_length = q.shape[0]
    attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
    for i in range(1, len(cu_seqlens)):
        attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    attn_weight = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    attn_weight = attn_weight.masked_fill(~attention_mask, torch.finfo(attn_weight.dtype).min)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_output = attn_weight @ v
    attn_output = attn_output.transpose(0, 1)
    attn_output = attn_output.reshape(seq_length, -1)
    return attn_output


def _apply_rope_input_validation(x: torch.Tensor, freqs_cis: torch.Tensor) -> None:
    if (x.ndim != freqs_cis.ndim + 1 or x.shape[:-2] != freqs_cis.shape[:-1]
            or x.shape[-1] != 2 * freqs_cis.shape[-1] or freqs_cis.dtype != torch.complex64):
        raise ValueError("K3 complex rotary frequencies do not match the query/key dimensions")


def get_rope_shape(org: torch.Tensor, interpolation_mode: str, shape: tuple[int, int]) -> torch.Tensor:
    """Interpolate the learned spatial grid without changing its source flattening order."""
    return (
        F.interpolate(org.permute((2, 0, 1)).unsqueeze(0), size=shape, mode=interpolation_mode)
        .squeeze(0)
        .permute((1, 2, 0))
        .flatten(end_dim=1)
    )


def apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Args: (The leading dimensions of all inputs should be the same)
        xq: query, tensor of shape (..., num_heads, head_dim)
        xk: key, tensor of shape (..., num_heads, head_dim)
        freqs_cis: Complex64 frequencies shaped (..., head_dim/2), one per spatial position.
    Returns:
        xq_out, xk_out: tensors of shape (..., num_heads, head_dim)
    """
    _apply_rope_input_validation(xq, freqs_cis)
    _apply_rope_input_validation(xk, freqs_cis)
    freqs_cis = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xq.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return (xq_out.type_as(xq), xk_out.type_as(xk))


def get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    """
    From:
    https://github.com/OpenGVLab/InternVideo/blob/421f6d2361fc8f61a3394244571f2601a4e99e29/InternVideo2/multi_modality/models/backbones/internvideo2/pos_embed.py#L86
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    if embed_dim % 2:
        raise ValueError("Temporal sinusoidal embedding dimension must be even")
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


def get_1d_sincos_pos_embed(embed_dim: int, t_size: int) -> np.ndarray:
    """Return a fixed [frames, channels] grid of temporal embeddings."""
    return get_1d_sincos_pos_embed_from_grid(embed_dim, np.arange(t_size, dtype=np.float32))


class DividedPositionEmbedding(nn.Module):
    """Combine interpolated spatial embeddings with fixed sinusoidal frame positions."""

    def __init__(self, height: int, width: int, num_frames: int, dim: int, interpolation_mode: str = "bicubic") -> None:
        """Allocate learned spatial positions and nonpersistent sinusoidal temporal state."""
        super().__init__()
        self.height = height
        self.width = width
        self.num_frames = num_frames
        self.dim = dim
        self.interpolation_mode = interpolation_mode
        self.weight = nn.Parameter(torch.empty(height, width, dim))
        register_rebuildable_buffer(
            self, "time_weight",
            factory=lambda _: torch.from_numpy(get_1d_sincos_pos_embed(dim, num_frames)).float().unsqueeze(1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize the learned spatial position grid."""
        nn.init.normal_(self.weight)

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor,
                segments: Sequence[EncoderSegment] = ()) -> torch.Tensor:
        """Add interpolated spatial positions and the source temporal offsets for each clip."""
        pos_embs = []
        for t, h, w in grid_thws.tolist():
            if t > self.num_frames:
                raise ValueError("Media clip exceeds the configured temporal position grid")
            if (h, w) == self.weight.shape[:-1]:
                pos_emb_2d = self.weight.flatten(end_dim=1)
            else:
                pos_emb_2d = get_rope_shape(self.weight, interpolation_mode=self.interpolation_mode, shape=(h, w))
            if t == 1:
                pos_emb_3d = pos_emb_2d
            else:
                pos_emb_3d = pos_emb_2d.unsqueeze(0).repeat(t, 1, 1) + self.time_weight[:t].to(pos_emb_2d.dtype)
            pos_embs.append(pos_emb_3d.reshape(-1, pos_emb_3d.shape[-1]))
        if not pos_embs:
            # An empty bucket must still produce a zero gradient for the learned grid.
            return x + self.weight[0, 0] * 0.0
        positions = torch.cat(pos_embs)
        return x + (_local_rows(positions, segments, 0.0) if segments else positions)


def _local_rows(values: torch.Tensor, segments: Sequence[EncoderSegment], fill: float) -> torch.Tensor:
    """Slice full position tables at absolute clip offsets, preserving the padding layout."""
    offset = 0
    local = []
    for segment in segments:
        length = 0 if segment.is_dummy else segment.local_valid_length
        if length:
            start = offset + segment.local_start
            local.append(values[start:start + length])
        if length < segment.local_padded_length:
            shape = (segment.local_padded_length - length, *values.shape[1:])
            local.append(values.new_full(shape, fill))
        if not segment.is_dummy:
            offset += segment.item.sequence_length
    return torch.cat(local, dim=0)


class MoonVision3dPatchEmbed(nn.Module):
    """Project each frame's patches and add spatial and temporal positions."""

    def __init__(
        self,
        out_dim: int,
        in_dim: int = 3,
        patch_size: int | tuple[int, int] = (14, 14),
        pos_emb_height: int = 14,
        pos_emb_width: int = 14,
        pos_emb_time: int = 4,
        pos_emb_type: str = "divided_fixed",
        patch_embed_proj_bias: bool = True,
        pos_emb_interpolation_mode: str = "bicubic",
    ) -> None:
        """Allocate Conv2D patch projection and divided spatial/temporal positions."""
        super().__init__()
        if not isinstance(patch_size, int | Sequence):
            raise ValueError("patch_size must be an integer or a height/width sequence")
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
        if len(patch_size) != 2:
            raise ValueError("patch_size must have exactly two spatial dimensions")
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=patch_size, stride=patch_size, bias=patch_embed_proj_bias)
        if pos_emb_type == "divided_fixed":
            self.pos_emb = DividedPositionEmbedding(
                height=pos_emb_height,
                width=pos_emb_width,
                num_frames=pos_emb_time,
                dim=out_dim,
                interpolation_mode=pos_emb_interpolation_mode,
            )
        else:
            raise NotImplementedError(f"Not support pos_emb_type: {pos_emb_type}")

    def forward(self, x: torch.Tensor, grid_thws: torch.Tensor,
                segments: Sequence[EncoderSegment] = ()) -> torch.Tensor:
        """
        Args:
            x (L, Channels): input tensor
            grid_hws (N, 3): temporal, height and width

        Returns:
            (L, Cout) tensor
        """
        # The compute dtype is available only after the patch embedding's FSDP pre-hook.
        x = self.proj(x.to(self.proj.weight.dtype)).view(x.size(0), -1)
        x = self.pos_emb(x, grid_thws, segments)
        return x


class Rope2DPosEmbRepeated(nn.Module):
    """2D rotary position embedding with multi-resolution support.

    This class is intended to be used in the following way:
    1. Before training, create an instance of Rope2DPosEmb. This instance will hold the precomputed cis.
    2. Before each forward pass, call `get_freqs_cis_by_*` to get the `freqs_cis` tensor for this iteration.
    3. Each attention block applies those frequencies to query and key before attention.
        The rope is shared across all attention layers and all heads.

    Refs:
    - RoFormer: https://arxiv.org/abs/2104.09864
    - VisionLLaMA: https://arxiv.org/abs/2403.00522
    - https://github.com/Meituan-AutoML/VisionLLaMA/blob/main/dit/models.py

    Args:
        dim: Per-head feature width, which must be divisible by four.
        max_height (int): the maximum height of the 2D grid
        max_width (int): the maximum width of the 2D grid
        theta_base (float): the base of the theta
        device (str): the device to store the precomputed cis
    """

    def __init__(self, dim: int, max_height: int, max_width: int, theta_base: float = 10000) -> None:
        """Define fixed complex axial grid bounds and attention-head width."""
        super().__init__()
        self.dim = dim
        if self.dim % 4:
            raise ValueError("Complex axial rotary dimension must be divisible by four")
        self.max_height = max_height
        self.max_width = max_width
        self.theta_base = theta_base

    def extra_repr(self) -> str:
        """Describe the fixed axial rotary grid."""
        return f"dim={self.dim}, max_height={self.max_height}, max_width={self.max_width}, theta_base={self.theta_base}"

    def _precompute_freqs_cis(self, device: torch.device) -> torch.Tensor:
        """Calculate the cis(freqs) for each position in the 2D grid.

        Return: complex tensor of shape (max_height, max_width, dim//2) and value:
            height axis: ret[h, w, 2*i] = cis(h * theta_base**(-4*i/dim))
            weight axis: ret[h, w, 2*i+1] = cis(w * theta_base**(-4*i/dim))   with (i in [0, dim//4))
            note: `cis` is a mathematical notation defined by cis x = cos x + i sin x,
        """
        flat_pos = torch.arange(0, self.max_height * self.max_width).float().to(device)
        x_pos = flat_pos % self.max_width
        y_pos = flat_pos // self.max_width
        dim_range = torch.arange(0, self.dim, 4)[: self.dim // 4].float().to(device)
        freqs = 1.0 / self.theta_base ** (dim_range / self.dim)
        x_freqs = torch.outer(x_pos, freqs).float()
        y_freqs = torch.outer(y_pos, freqs).float()
        x_cis = torch.polar(torch.ones_like(x_freqs), x_freqs)
        y_cis = torch.polar(torch.ones_like(y_freqs), y_freqs)
        freqs_cis = torch.cat([x_cis.unsqueeze(dim=-1), y_cis.unsqueeze(dim=-1)], dim=-1)
        freqs_cis = freqs_cis.reshape(self.max_height, self.max_width, -1)
        return freqs_cis

    def get_freqs_cis(self, grid_thws: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Args:
            grid_thws (torch.Tensor): grid time, height and width

        Returns:
            freqs_cis: tensor of shape (sum(t * height * width), dim//2)
        """
        if not hasattr(self, "freqs_cis"):
            self.register_buffer("freqs_cis", self._precompute_freqs_cis(device), persistent=False)
            register_rebuildable_buffer(
                self, "freqs_cis", factory=lambda ctx: self._precompute_freqs_cis(torch.device("cpu"))
            )
        shapes = grid_thws.tolist()
        if not all(1 <= h <= self.max_height and 1 <= w <= self.max_width for _, h, w in shapes):
            raise ValueError("Media spatial grid exceeds the configured axial rotary bounds")
        if not shapes:
            return self.freqs_cis.new_empty((0, self.dim // 2))
        freqs_cis = torch.cat(
            [self.freqs_cis[:h, :w].reshape(-1, self.dim // 2).repeat(t, 1) for t, h, w in shapes], dim=0
        )
        return freqs_cis


class MLP2(nn.Module):
    """
    Args:
        dims: [in_dim, hidden_dim, out_dim]
        bias: whether to use bias in linear layer.
    """

    def __init__(self, dims: list[int], activation: Callable, bias: bool = True) -> None:
        """Build two vision projections with the source activation and initialization."""
        super().__init__()
        if len(dims) != 3:
            raise ValueError("Vision MLP requires input, intermediate and output dimensions")
        self.fc0 = nn.Linear(dims[0], dims[1], bias=bias)
        self.fc1 = nn.Linear(dims[1], dims[2], bias=bias)
        self.activation = activation
        for m in [self.fc0, self.fc1]:
            nn.init.trunc_normal_(m.weight, std=math.sqrt(2 / m.in_features))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project vision features through the intermediate activation."""
        x = self.fc0(x)
        x = self.activation(x)
        return self.fc1(x)


def _vision_norm(norm_type: str, hidden_dim: int) -> nn.Module:
    """Use MoonViT's normalization modules and their native backward paths."""
    if norm_type == "rmsnorm":
        return nn.RMSNorm(hidden_dim)
    if norm_type == "layernorm":
        return nn.LayerNorm(hidden_dim)
    raise NotImplementedError(f"Not support norm_type: {norm_type}")


class MoonViTEncoderLayer(nn.Module):
    """Apply pre-normalized attention and feed-forward residuals to packed visual tokens."""

    def __init__(
        self,
        num_heads: int,
        hidden_dim: int,
        mlp_dim: int,
        qkv_hidden_size: int | None = None,
        norm_type: str = "layernorm",
        mlp_type: str = "mlp2",
        *,
        layer_idx: int = 0,
        attn_implementation: str = "eager",
        activation: Callable = F.gelu,
        attn_bias: bool = False,
        linear_bias: bool = True,
    ) -> None:
        """Allocate a pre-normalized vision block with independent QKV projection width."""
        super().__init__()
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.qkv_hidden_size = hidden_dim if qkv_hidden_size is None else qkv_hidden_size
        self.hidden_size_per_attention_head = self.qkv_hidden_size // self.num_heads
        if attn_implementation not in ("eager", "sdpa"):
            raise ValueError(f"Unsupported K3 vision attention backend {attn_implementation!r}")
        self.attn_implementation = attn_implementation
        self.norm0 = _vision_norm(norm_type, hidden_dim)
        self.norm1 = _vision_norm(norm_type, hidden_dim)
        if mlp_type == "mlp2":
            self.mlp = MLP2([hidden_dim, mlp_dim, hidden_dim], activation, bias=linear_bias)
        else:
            raise NotImplementedError(f"Not support mlp_type: {mlp_type}")
        self.wqkv = nn.Linear(hidden_dim, self.qkv_hidden_size * 3, bias=attn_bias)
        self.attn = kimi_k3_vision_attention(module_fqn=f"vision_tower.encoder.blocks.{layer_idx}.attn")
        self.wo = nn.Linear(self.qkv_hidden_size, hidden_dim, bias=attn_bias)

    def attention_qkvpacked(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """Apply rotary attention separately to each packed clip."""
        xqkv = self.wqkv(x)
        qkv_shape = xqkv.size()[:-1] + (3, self.num_heads, self.hidden_size_per_attention_head)
        xqkv = xqkv.view(*qkv_shape)
        xq, xk, xv = torch.unbind(xqkv, dim=-3)
        xq, xk = apply_rope(xq, xk, rope_freqs_cis)
        attn_func = eager_attention if self.attn_implementation == "eager" else _clip_attention
        return self.wo(self.attn(xq, xk, xv, cu_seqlens, attn_func))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rope_freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """Apply clip-local attention and MLP residual updates."""
        residual = hidden_states
        hidden_states = self.norm0(hidden_states)
        hidden_states = self.attention_qkvpacked(hidden_states, cu_seqlens, rope_freqs_cis)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class MoonViT3dEncoder(nn.Module):
    """Encode packed frames with shared rotary positions and a final normalization."""

    def __init__(self, hidden_dim: int, num_layers: int, block_cfg: dict) -> None:
        """Construct the shared rotary grid, residual blocks and final normalization."""
        super().__init__()
        qkv_hidden_size = (
            block_cfg["hidden_dim"] if block_cfg.get("qkv_hidden_size") is None else block_cfg["qkv_hidden_size"]
        )
        self.rope_2d = Rope2DPosEmbRepeated(qkv_hidden_size // block_cfg["num_heads"], 512, 512)
        self.blocks = nn.ModuleList(MoonViTEncoderLayer(layer_idx=i, **block_cfg) for i in range(num_layers))
        self.final_layernorm = _vision_norm(block_cfg.get("norm_type", "layernorm"), hidden_dim)

    def forward(self, hidden_states: torch.Tensor, grid_thws: torch.Tensor,
                segments: Sequence[EncoderSegment] = ()) -> torch.Tensor:
        """Run vision blocks with host sequence boundaries and device rotary frequencies."""
        rope_freqs_cis = self.rope_2d.get_freqs_cis(grid_thws=grid_thws, device=hidden_states.device)
        if segments:
            rope_freqs_cis = _local_rows(rope_freqs_cis, segments, 1.0)
        lengths = torch.cat(
            (
                torch.zeros(1, dtype=grid_thws.dtype, device=grid_thws.device),
                grid_thws[:, 0] * grid_thws[:, 1] * grid_thws[:, 2],
            )
        )
        cu_seqlens = lengths.cumsum(dim=0, dtype=torch.int32)
        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis)
        hidden_states = self.final_layernorm(hidden_states)
        return hidden_states


def tpool_patch_merger(
    x: torch.Tensor, grid_thws: torch.Tensor, merge_kernel_size: tuple[int, int] = (2, 2)
) -> list[torch.Tensor]:
    """Average frames and regroup spatial patches in the released feature ordering."""
    d_model = x.size(-1)
    outputs = []
    pre_sum = 0
    for t, h, w in grid_thws.tolist():
        seq = x[pre_sum : pre_sum + t * h * w]
        kernel_height, kernel_width = merge_kernel_size
        new_height, new_width = (h // kernel_height, w // kernel_width)
        reshaped_seq = seq.view(t, new_height, kernel_height, new_width, kernel_width, d_model)
        reshaped_seq = reshaped_seq.permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
        padded_seq = reshaped_seq.view(new_height * new_width, kernel_height * kernel_width, -1)
        outputs.append(padded_seq)
        pre_sum += t * h * w
    return outputs


class TemporalVisionTransformerModule(nn.Module):
    """MoonViT encoder with temporal pooling and native K3 parameter names."""

    def __init__(self, *, config: Any, attention_backend: str = "eager") -> None:
        """Map released vision dimensions without changing the caller's configuration."""
        super().__init__()
        config = copy(getattr(config, "vision_config", config))
        for field in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size"):
            if hasattr(config, "vt_" + field):
                setattr(config, field, getattr(config, "vt_" + field))
        self.config = config
        self.merge_kernel_size = config.merge_kernel_size
        self.patch_size = config.patch_size
        self.merge_type = config.merge_type
        self.patch_embed = MoonVision3dPatchEmbed(
            out_dim=config.hidden_size,
            patch_size=config.patch_size,
            pos_emb_height=config.init_pos_emb_height,
            pos_emb_width=config.init_pos_emb_width,
            pos_emb_time=config.init_pos_emb_time,
            pos_emb_type=config.pos_emb_type,
            patch_embed_proj_bias=getattr(config, "patch_embed_proj_bias", True),
            pos_emb_interpolation_mode=getattr(config, "pos_emb_interpolation_mode", "bilinear"),
        )
        self.encoder = MoonViT3dEncoder(
            hidden_dim=config.hidden_size,
            num_layers=config.num_hidden_layers,
            block_cfg={
                "num_heads": config.num_attention_heads,
                "hidden_dim": config.hidden_size,
                "qkv_hidden_size": getattr(config, "qkv_hidden_size", None),
                "mlp_dim": config.intermediate_size,
                "norm_type": getattr(config, "norm_type", "layernorm"),
                "mlp_type": getattr(config, "mlp_type", "mlp2"),
                "activation": nn.GELU(approximate="tanh"),
                "attn_bias": getattr(config, "attn_bias", True),
                "linear_bias": getattr(config, "linear_bias", True),
                "attn_implementation": attention_backend,
            },
        )
        self.reset_parameters()

    def initialization_rules(self) -> dict[str, init_rules.InitializationRule]:
        """The patch convolution and spatial grid retain their own laws after the text linear policy."""
        std = float(getattr(self.config, "initializer_range", 0.02))
        rules = {
            "patch_embed.proj.weight": init_rules.normal(std=std),
            "patch_embed.pos_emb.weight": init_rules.normal(std=1.0),
        }
        if self.patch_embed.proj.bias is not None:
            rules["patch_embed.proj.bias"] = init_rules.zeros()
        return rules

    def reset_parameters(self) -> None:
        """Initialize all learned vision state, including bare positions and normalization scales.

        The released inference source leaves the learned position grid outside
        its HF initializer. The training family declares its normal(0, 1)
        position policy explicitly so meta allocation never exposes empty storage.
        """
        std = float(getattr(self.config, "initializer_range", 0.02))
        for child in self.modules():
            if isinstance(child, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(child.weight, std=std)
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
            elif isinstance(child, (nn.LayerNorm, nn.RMSNorm, DividedPositionEmbedding)):
                child.reset_parameters()

    def make_transforms(self) -> list:
        """Keep complete source vision keys and logical matrices unchanged."""
        return []

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor,
        *,
        host_grid_thws: torch.Tensor | None = None,
        segments: Sequence[EncoderSegment] = (),
    ) -> list[torch.Tensor] | torch.Tensor:
        """
        Args:
            pixel_values (torch.Tensor): The input pixel values.
            grid_thws: Temporal, height and width. Keep these preprocessing
                metadata on CPU, or supply their CPU counterpart separately.
            host_grid_thws: Optional CPU geometry when the model also needs a
                device copy. No implicit device-to-host copy is performed.
            segments: Optional planned patch shards with clip-relative offsets.

        Returns:
            One grouped patch tensor per clip or local pre-pooling encoder rows for a sharded input.
        """
        grid_thws = grid_thws if host_grid_thws is None else host_grid_thws
        if grid_thws.device.type != "cpu":
            raise ValueError("K3 vision requires CPU grid_thws or precomputed host_grid_thws")
        if segments:
            if sum(segment.local_padded_length for segment in segments) != pixel_values.shape[0]:
                raise ValueError("K3 local pixels do not match planned patch counts")
            hidden = self.patch_embed(pixel_values, grid_thws, segments)
            return self.encoder(hidden, grid_thws, segments)
        validate_patches(pixel_values, grid_thws, self.patch_embed.patch_size)
        pooled_image_lengths(grid_thws, self.merge_kernel_size)
        hidden_states = self.patch_embed(pixel_values, grid_thws)
        hidden_states = self.encoder(hidden_states, grid_thws)
        if self.merge_type == "sd2_tpool":
            hidden_states = tpool_patch_merger(hidden_states, grid_thws, merge_kernel_size=self.merge_kernel_size)
        else:
            raise NotImplementedError(f"Not support {self.merge_type}")
        return hidden_states


def _clip_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Run HP bidirectional attention on valid rows of each clip, preserving frame interactions."""
    if cu_seqlens.device.type != "cpu":
        raise ValueError("K3 SDPA vision requires host attention boundaries from media preprocessing")
    lengths = cu_seqlens.diff().tolist()
    pieces = []
    for clip in zip(query.split(lengths), key.split(lengths), value.split(lengths)):
        # The public operator takes BNSD and returns BSND.
        q, k, v = (tensor.transpose(0, 1).contiguous().unsqueeze(0) for tensor in clip)
        pieces.append(vision_attention(q, k, v).squeeze(0).flatten(1))
    return torch.cat(pieces)


def TemporalVisionTransformer(  # pylint: disable=invalid-name
    *, config: Any, context: Any = None, mesh: Any = None, attention_backend: str | None = None,
) -> nn.Module:
    """Build the vision family, giving an explicit backend precedence over the vision config."""
    if attention_backend is None:
        vision = getattr(config, "vision_config", config)
        # Transformers normalizes attn_implementation to _attn_implementation.
        attention_backend = (
            getattr(vision, "_attn_implementation", None) or getattr(vision, "attn_implementation", None) or "eager"
        )
    return build_family(
        TemporalVisionTransformer, config=config, context=context, mesh=mesh, attention_backend=attention_backend,
    )


register_module_family(
    ModuleFamily(
        name="kimi_k3_temporal_vision",
        baseline=TemporalVisionTransformer,
        variants={"local": "hyper_parallel.models.kimi_k3.components.vision.TemporalVisionTransformerModule"},
        default_variant="local",
        sharding=replicated_sharding,
    )
)
