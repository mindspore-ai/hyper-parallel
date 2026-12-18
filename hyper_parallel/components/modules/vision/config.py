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
"""Configuration dataclasses for pluggable SigLIP2 vision and Perception projector."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from typing import Any


_VALID_POS_INTERP_MODES = frozenset(("bicubic", "bilinear"))
_VALID_ATTENTION_BACKENDS = frozenset(("auto", "npu_flash", "sdpa", "eager"))
_VALID_NORM_TYPES = frozenset(("rms_norm", "layer_norm", "none"))
_VALID_ACTIVATIONS = frozenset(("gelu", "gelu_pytorch_tanh", "silu"))


def _require_positive_int(value: Any, name: str) -> int:
    """Validate that a configuration field is a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_positive_float(value: Any, name: str) -> float:
    """Validate that a configuration field is a finite positive float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return float(value)


def _require_bool(value: Any, name: str) -> bool:
    """Validate that a configuration field is an explicit boolean."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _normalize_pos_grid(value: Any) -> tuple[int, int]:
    """Normalize ``position_embedding_size`` into a validated ``(H_pos, W_pos)`` pair."""
    if isinstance(value, bool):
        raise ValueError(f"position_embedding_size must be a positive int or 2-tuple, got {value!r}")
    if isinstance(value, int):
        size = _require_positive_int(value, "position_embedding_size")
        return (size, size)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        pos_h = _require_positive_int(value[0], "position_embedding_size[0]")
        pos_w = _require_positive_int(value[1], "position_embedding_size[1]")
        return (pos_h, pos_w)
    raise ValueError(
        f"position_embedding_size must be a positive integer or (H_pos, W_pos) pair, got {value!r}"
    )


@dataclass
class PerceptionProjectorConfig:
    """Configuration for the HY4-Flash Perception-style spatial-merge projector.

    Attributes:
        projector_type: Registry key selecting the projector implementation.
        spatial_merge_size: Spatial downsampling kernel and stride ``s`` (default 2).
        mlp_hidden_size: Configurable intermediate hidden dimension ``D``.
        output_hidden_size: Language model hidden dimension ``H_llm``. When omitted,
            the host model populates it from ``text_config.hidden_size``.
        norm_type: Pre-projection normalization (``rms_norm``, ``layer_norm``, or ``none``).
        norm_eps: Normalization epsilon.
        activation: Activation between ``conv1`` and ``conv2``.
        bias: Whether ``conv1`` and ``conv2`` include bias parameters.
        allow_spatial_pad: Allow right/bottom zero padding when ``grid_h`` or ``grid_w``
            is not divisible by ``spatial_merge_size``.
        use_image_newline: Append a learnable ``image_newline`` token at the end of each
            spatially merged row.
        initializer_range: Standard deviation used to initialize projector weights.
    """

    projector_type: str = "perception_conv"
    spatial_merge_size: int = 2
    mlp_hidden_size: int = 3072
    output_hidden_size: int | None = None
    norm_type: str = "rms_norm"
    norm_eps: float = 1.0e-6
    activation: str = "gelu"
    bias: bool = True
    allow_spatial_pad: bool = False
    use_image_newline: bool = True
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.projector_type, str) or not self.projector_type:
            raise ValueError("projector_type must be a non-empty string")
        _require_positive_int(self.spatial_merge_size, "projector.spatial_merge_size")
        _require_positive_int(self.mlp_hidden_size, "projector.mlp_hidden_size")
        if self.output_hidden_size is not None:
            _require_positive_int(self.output_hidden_size, "projector.output_hidden_size")
        if self.norm_type not in _VALID_NORM_TYPES:
            raise ValueError(
                f"projector.norm_type must be one of {sorted(_VALID_NORM_TYPES)}, got {self.norm_type!r}"
            )
        self.norm_eps = _require_positive_float(self.norm_eps, "projector.norm_eps")
        if self.activation not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"projector.activation must be one of {sorted(_VALID_ACTIVATIONS)}, got {self.activation!r}"
            )
        _require_bool(self.bias, "projector.bias")
        _require_bool(self.allow_spatial_pad, "projector.allow_spatial_pad")
        _require_bool(self.use_image_newline, "projector.use_image_newline")
        self.initializer_range = _require_positive_float(self.initializer_range, "projector.initializer_range")

    @classmethod
    def from_any(cls, raw: Any, *, output_hidden_size: int | None = None) -> "PerceptionProjectorConfig":
        """Normalize a mapping, object, or existing config instance."""
        if isinstance(raw, cls):
            data = asdict(raw)
        elif isinstance(raw, Mapping):
            known = {item.name for item in fields(cls)}
            unknown = sorted(set(raw) - known)
            if unknown:
                raise ValueError(f"unknown projector config keys: {unknown}")
            data = dict(raw)
        elif hasattr(raw, "to_dict") and callable(raw.to_dict):
            raw_dict = raw.to_dict()
            known = {item.name for item in fields(cls)}
            data = {key: value for key, value in raw_dict.items() if key in known}
        elif raw is None:
            data = {}
        else:
            raise TypeError(f"unsupported projector config type: {type(raw).__name__}")
        if data.get("output_hidden_size") is None and output_hidden_size is not None:
            data["output_hidden_size"] = output_hidden_size
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class Siglip2VisionConfig:
    """Configuration for a configurable HY4-Flash-style SigLIP2 vision subsystem.

    Attributes:
        vision_arch: Registry key selecting the vision tower implementation.
        hidden_size: Vision Transformer channel width ``C`` (So400m default 1152).
        intermediate_size: Vision MLP hidden width (So400m default 4304).
        num_hidden_layers: Number of Vision Transformer encoder layers (default 27).
        num_attention_heads: Number of self-attention heads (default 16).
        num_channels: Input image channels (default 3).
        patch_size: Square patch edge length ``P`` (configurable, default 16).
        add_patchemb_bias: Whether patch embedding Conv2d includes a bias term.
        position_embedding_size: Learned 2D position table grid size. An integer ``G``
            denotes ``G x G`` (32 for patch16-512, 128 for HY4-Flash 2048); a 2-tuple
            ``(H_pos, W_pos)`` specifies rectangular tables directly.
        pos_interp_mode: 2D interpolation mode for AnyRes dynamic grids.
        pos_interp_antialias: Whether ``F.interpolate`` uses anti-aliasing.
        layer_norm_eps: LayerNorm epsilon.
        hidden_act: Vision MLP activation (default ``gelu_pytorch_tanh``).
        attention_dropout: Attention dropout probability.
        use_post_layernorm: Include SigLIP2 final ``post_layernorm`` after encoder layers.
        attention_backend: ``auto`` (NPU TND on NPU, SDPA elsewhere), ``npu_flash``,
            ``sdpa``, or ``eager``.
        npu_head_dim_align: Optional head-dim alignment multiple for NPU attention
            (1 disables padding; e.g. 16 pads 72 to 80 transparently).
        anyres_max_image_size: Longest-edge pixel limit for AnyRes preprocessing.
        initializer_range: Standard deviation used to initialize vision weights.
        sync_empty_vision_rank: Synchronize empty-image ranks across FSDP/DP when
            encoder-parallel rebalancing is disabled.
        projector: Nested configuration for the bridge projector.
    """

    vision_arch: str = "siglip2"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 16
    add_patchemb_bias: bool = True
    position_embedding_size: int | tuple[int, int] = 32
    pos_interp_mode: str = "bicubic"
    pos_interp_antialias: bool = False
    layer_norm_eps: float = 1.0e-6
    hidden_act: str = "gelu_pytorch_tanh"
    attention_dropout: float = 0.0
    use_post_layernorm: bool = True
    attention_backend: str = "auto"
    npu_head_dim_align: int = 1
    anyres_max_image_size: int = 2048
    initializer_range: float = 0.02
    sync_empty_vision_rank: bool = True
    projector: PerceptionProjectorConfig = field(default_factory=PerceptionProjectorConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.vision_arch, str) or not self.vision_arch:
            raise ValueError("vision_arch must be a non-empty string")
        _require_positive_int(self.hidden_size, "hidden_size")
        _require_positive_int(self.intermediate_size, "intermediate_size")
        _require_positive_int(self.num_hidden_layers, "num_hidden_layers")
        _require_positive_int(self.num_attention_heads, "num_attention_heads")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        _require_positive_int(self.num_channels, "num_channels")
        _require_positive_int(self.patch_size, "patch_size")
        _require_bool(self.add_patchemb_bias, "add_patchemb_bias")
        pos_h, pos_w = _normalize_pos_grid(self.position_embedding_size)
        self.position_embedding_size = pos_h if pos_h == pos_w else (pos_h, pos_w)
        if self.pos_interp_mode not in _VALID_POS_INTERP_MODES:
            raise ValueError(
                f"pos_interp_mode must be one of {sorted(_VALID_POS_INTERP_MODES)}, got {self.pos_interp_mode!r}"
            )
        _require_bool(self.pos_interp_antialias, "pos_interp_antialias")
        self.layer_norm_eps = _require_positive_float(self.layer_norm_eps, "layer_norm_eps")
        if self.hidden_act not in _VALID_ACTIVATIONS:
            raise ValueError(
                f"hidden_act must be one of {sorted(_VALID_ACTIVATIONS)}, got {self.hidden_act!r}"
            )
        if (isinstance(self.attention_dropout, bool)
                or not isinstance(self.attention_dropout, (int, float))
                or not isfinite(self.attention_dropout)
                or not 0.0 <= self.attention_dropout < 1.0):
            raise ValueError(f"attention_dropout must be in [0.0, 1.0), got {self.attention_dropout!r}")
        self.attention_dropout = float(self.attention_dropout)
        _require_bool(self.use_post_layernorm, "use_post_layernorm")
        if self.attention_backend not in _VALID_ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend must be one of {sorted(_VALID_ATTENTION_BACKENDS)}, "
                f"got {self.attention_backend!r}"
            )
        _require_positive_int(self.npu_head_dim_align, "npu_head_dim_align")
        _require_positive_int(self.anyres_max_image_size, "anyres_max_image_size")
        self.initializer_range = _require_positive_float(self.initializer_range, "initializer_range")
        _require_bool(self.sync_empty_vision_rank, "sync_empty_vision_rank")
        if not isinstance(self.projector, PerceptionProjectorConfig):
            self.projector = PerceptionProjectorConfig.from_any(self.projector)

    @property
    def pos_grid_hw(self) -> tuple[int, int]:
        """Return normalized ``(H_pos, W_pos)`` position-table dimensions."""
        return _normalize_pos_grid(self.position_embedding_size)

    @property
    def num_positions(self) -> int:
        """Return the number of learned rows in ``position_embedding``."""
        pos_h, pos_w = self.pos_grid_hw
        return pos_h * pos_w

    @property
    def head_dim(self) -> int:
        """Return per-head attention dimension."""
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_any(cls, raw: Any, *, llm_hidden_size: int | None = None) -> "Siglip2VisionConfig":
        """Normalize a mapping, HF PretrainedConfig-like object, or existing instance."""
        if isinstance(raw, cls):
            data = raw.to_dict()
        elif isinstance(raw, Mapping):
            data = dict(raw)
        elif hasattr(raw, "to_dict") and callable(raw.to_dict):
            data = dict(raw.to_dict())
        else:
            raise TypeError(f"unsupported vision_config type: {type(raw).__name__}")

        # Validate optional HF-style image_size if supplied alongside position_embedding_size.
        image_size = data.pop("image_size", None)
        # Drop HF PretrainedConfig metadata keys when coming from AutoConfig objects.
        for hf_meta_key in ("model_type", "transformers_version", "_name_or_path", "torch_dtype", "dtype"):
            data.pop(hf_meta_key, None)

        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown Siglip2VisionConfig keys: {unknown}")

        if image_size is not None:
            patch_size = _require_positive_int(data.get("patch_size", cls.patch_size), "patch_size")
            if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
                raise ValueError(f"image_size must be a positive integer, got {image_size!r}")
            if image_size % patch_size != 0:
                raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")
            derived_grid = image_size // patch_size
            if "position_embedding_size" in data:
                pos_h, pos_w = _normalize_pos_grid(data["position_embedding_size"])
                if (pos_h, pos_w) != (derived_grid, derived_grid):
                    raise ValueError(
                        f"conflicting image_size={image_size} (grid {derived_grid}x{derived_grid}) and "
                        f"position_embedding_size={data['position_embedding_size']!r}"
                    )
            else:
                data["position_embedding_size"] = derived_grid

        raw_projector = data.pop("projector", None)
        projector = PerceptionProjectorConfig.from_any(raw_projector, output_hidden_size=llm_hidden_size)
        return cls(**data, projector=projector)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        result = asdict(self)
        if isinstance(self.position_embedding_size, tuple):
            result["position_embedding_size"] = list(self.position_embedding_size)
        return result


__all__ = [
    "PerceptionProjectorConfig",
    "Siglip2VisionConfig",
]
