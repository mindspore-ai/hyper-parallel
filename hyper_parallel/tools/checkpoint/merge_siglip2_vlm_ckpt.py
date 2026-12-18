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
"""Streaming single-checkpoint merger for LLM + HF SigLIP2 + Perception projector."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import shutil
import struct
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from hyper_parallel.components.modules.vision.config import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
)
from hyper_parallel.components.modules.vision.projector import PerceptionConvProjector
from hyper_parallel.components.modules.vision.siglip2_encoder import Siglip2VisionTransformer

logger = logging.getLogger(__name__)


_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    dtype: name for name, dtype in _SAFETENSORS_DTYPE_TO_TORCH.items()
}
_TARGET_DTYPES: dict[str, torch.dtype | None] = {
    "auto": None,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}
_TOKENIZER_ASSET_EXTS = frozenset((".json", ".model", ".txt", ".tiktoken", ".py"))
_SKIP_ASSET_FILES = frozenset((
    "config.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "merge_manifest.json",
))


def parse_size_bytes(size_spec: str | int) -> int:
    """Parse a human-readable byte limit such as ``'5GB'`` or ``'512MB'``."""
    if isinstance(size_spec, int):
        if size_spec <= 0:
            raise ValueError(f"max_shard_size must be positive, got {size_spec}")
        return size_spec
    text = size_spec.strip().upper()
    multipliers = (
        ("TB", 1024 ** 4),
        ("GB", 1024 ** 3),
        ("MB", 1024 ** 2),
        ("KB", 1024),
        ("B", 1),
    )
    for suffix, factor in multipliers:
        if text.endswith(suffix):
            value = float(text[:-len(suffix)].strip())
            if value <= 0:
                raise ValueError(f"max_shard_size must be positive, got {size_spec!r}")
            return int(value * factor)
    value = int(text)
    if value <= 0:
        raise ValueError(f"max_shard_size must be positive, got {size_spec!r}")
    return value


def _try_import_safetensors() -> tuple[Any, Any] | tuple[None, None]:
    """Import ``safetensors`` lazily when available."""
    try:
        # Optional dependency; fallback wire reader/writer preserves standard safetensors format.
        from safetensors import safe_open  # pylint: disable=C0415
        from safetensors.torch import save_file  # pylint: disable=C0415

        return safe_open, save_file
    except ImportError:
        return None, None


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read the JSON header of one ``.safetensors`` shard without loading tensor bytes."""
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"corrupted safetensors file (truncated header length): {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"corrupted safetensors file (truncated header): {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return 8 + header_len, header


def iter_safetensors_dir(checkpoint_dir: Path) -> Iterator[tuple[str, Tensor]]:
    """Stream ``(tensor_name, cpu_tensor)`` pairs shard-by-shard from a safetensors directory."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        shard_to_keys: dict[str, list[str]] = {}
        for key, shard_name in weight_map.items():
            shard_to_keys.setdefault(shard_name, []).append(key)
        shard_entries = [(checkpoint_dir / name, sorted(keys)) for name, keys in sorted(shard_to_keys.items())]
    else:
        single = checkpoint_dir / "model.safetensors"
        if single.exists():
            shard_files = [single]
        else:
            shard_files = sorted(checkpoint_dir.glob("*.safetensors"))
        if not shard_files:
            raise FileNotFoundError(f"no .safetensors files found under {checkpoint_dir}")
        shard_entries = [(path, None) for path in shard_files]

    safe_open, _ = _try_import_safetensors()
    for shard_path, expected_keys in shard_entries:
        if safe_open is not None:
            with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
                keys = expected_keys if expected_keys is not None else sorted(reader.keys())
                for key in keys:
                    yield key, reader.get_tensor(key)
        else:
            data_offset, header = read_safetensors_header(shard_path)
            keys = (
                expected_keys
                if expected_keys is not None
                else sorted(key for key in header if key != "__metadata__")
            )
            with shard_path.open("rb") as handle:
                for key in keys:
                    meta = header[key]
                    dtype = _SAFETENSORS_DTYPE_TO_TORCH[meta["dtype"]]
                    shape = tuple(meta["shape"])
                    start, end = meta["data_offsets"]
                    handle.seek(data_offset + start)
                    raw = bytearray(handle.read(end - start))
                    if len(raw) != end - start:
                        raise ValueError(f"truncated tensor payload for {key!r} in {shard_path}")
                    tensor = torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(shape).clone()
                    yield key, tensor


def write_safetensors_file(tensors: dict[str, Tensor], path: Path) -> None:
    """Write a dictionary of CPU tensors into standard ``.safetensors`` format."""
    _, save_file = _try_import_safetensors()
    cpu_tensors = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
    if save_file is not None:
        save_file(cpu_tensors, str(path), metadata={"format": "pt"})
        return

    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(cpu_tensors):
        tensor = cpu_tensors[key]
        dtype_name = _TORCH_TO_SAFETENSORS_DTYPE.get(tensor.dtype)
        if dtype_name is None:
            raise ValueError(f"unsupported tensor dtype for safetensors export: {tensor.dtype}")
        raw_bytes = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        end = offset + len(raw_bytes)
        header[key] = {
            "dtype": dtype_name,
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for chunk in chunks:
            handle.write(chunk)


class _StreamingShardWriter:
    """Buffer tensors up to ``max_shard_bytes`` and flush numbered safetensors shards."""

    def __init__(self, output_dir: Path, max_shard_bytes: int) -> None:
        self.output_dir = output_dir
        self.max_shard_bytes = max_shard_bytes
        self._buffer: dict[str, Tensor] = {}
        self._buffer_bytes = 0
        self._temp_shards: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0
        self.written_shapes: dict[str, list[int]] = {}

    def add(self, key: str, tensor: Tensor) -> None:
        """Add one tensor, flushing the current shard when ``max_shard_bytes`` is exceeded."""
        if key in self.written_shapes:
            raise ValueError(f"duplicate output checkpoint key: {key!r}")
        tensor_bytes = tensor.numel() * tensor.element_size()
        if self._buffer and self._buffer_bytes + tensor_bytes > self.max_shard_bytes:
            self._flush()
        self._buffer[key] = tensor
        self._buffer_bytes += tensor_bytes
        self.total_bytes += tensor_bytes
        self.written_shapes[key] = list(tensor.shape)

    def _flush(self) -> None:
        if not self._buffer:
            return
        idx = len(self._temp_shards) + 1
        tmp_path = self.output_dir / f".tmp_shard_{idx:05d}.safetensors"
        write_safetensors_file(self._buffer, tmp_path)
        self._temp_shards.append((tmp_path, list(self._buffer.keys())))
        self._buffer.clear()
        self._buffer_bytes = 0

    def finalize(self) -> dict[str, str]:
        """Flush remaining tensors, assign final HF shard filenames, and write index JSON."""
        self._flush()
        num_shards = len(self._temp_shards)
        if num_shards == 0:
            raise ValueError("no tensors were written to the merged checkpoint")

        weight_map: dict[str, str] = {}
        if num_shards == 1:
            tmp_path, keys = self._temp_shards[0]
            final_name = "model.safetensors"
            tmp_path.rename(self.output_dir / final_name)
            for key in keys:
                weight_map[key] = final_name
        else:
            for shard_idx, (tmp_path, keys) in enumerate(self._temp_shards, start=1):
                final_name = f"model-{shard_idx:05d}-of-{num_shards:05d}.safetensors"
                tmp_path.rename(self.output_dir / final_name)
                for key in keys:
                    weight_map[key] = final_name
            index_payload = {
                "metadata": {"total_size": self.total_bytes},
                "weight_map": weight_map,
            }
            (self.output_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return weight_map


def _parse_pos_grid_arg(raw: str | int | tuple[int, int]) -> int | tuple[int, int]:
    """Parse CLI ``--position-embedding-size`` supporting ``32`` or ``32,32``."""
    if isinstance(raw, int):
        return raw
    if isinstance(raw, tuple):
        return raw
    text = str(raw).strip()
    if "," in text:
        parts = [int(item.strip()) for item in text.split(",")]
        if len(parts) != 2:
            raise ValueError(f"position_embedding_size must be 'G' or 'H,W', got {raw!r}")
        return (parts[0], parts[1])
    return int(text)


def _interpolate_position_table(
    source_weight: Tensor,
    target_grid_hw: tuple[int, int],
    *,
    mode: str = "bicubic",
) -> Tensor:
    """Offline 2D interpolation of a square HF SigLIP2 position table in FP32."""
    num_pos, hidden_size = source_weight.shape
    src_side = math.isqrt(num_pos)
    if src_side * src_side != num_pos:
        raise ValueError(
            f"cannot infer square 2D grid from source position_embedding rows={num_pos}"
        )
    pos_2d = source_weight.float().reshape(1, src_side, src_side, hidden_size).permute(0, 3, 1, 2)
    resized = F.interpolate(pos_2d, size=target_grid_hw, mode=mode, align_corners=False)
    target_h, target_w = target_grid_hw
    return resized.permute(0, 2, 3, 1).reshape(target_h * target_w, hidden_size).to(dtype=source_weight.dtype)


@dataclass
class MergeCheckpointOptions:
    """Options controlling single-checkpoint merging of LLM + HF SigLIP2 + Projector."""

    target_arch: str
    llm_ckpt: Path
    vision_ckpt: Path
    output_dir: Path
    patch_size: int = 16
    position_embedding_size: int | tuple[int, int] = 32
    spatial_merge_size: int = 2
    projector_hidden_size: int = 3072
    use_image_newline: bool = True
    pos_embed_policy: str = "strict"
    patch_embed_policy: str = "strict"
    init_projector: str = "random"
    projector_ckpt: Path | None = None
    image_token_id: int | None = None
    dtype: str = "auto"
    max_shard_size: str | int = "5GB"
    seed: int = 42
    vision_prefix: str = "model.visual"


def _resolve_llm_hidden_size(llm_config: dict[str, Any], target_arch: str) -> int:
    """Resolve ``H_llm`` from the source LLM ``config.json``."""
    if target_arch == "glm5_next":
        text_cfg = llm_config.get("text_config", llm_config)
        hidden = text_cfg.get("hidden_size")
    else:
        text_cfg = llm_config.get("text_config", llm_config)
        hidden = text_cfg.get("hidden_size")
    if not isinstance(hidden, int) or hidden <= 0:
        raise ValueError(f"cannot determine text hidden_size from LLM config for target_arch={target_arch!r}")
    return hidden


def _resolve_vision_config(
    vision_ckpt: Path,
    options: MergeCheckpointOptions,
    llm_hidden_size: int,
) -> Siglip2VisionConfig:
    """Build target :class:`Siglip2VisionConfig` from source SigLIP2 config and user overrides."""
    vis_cfg_path = vision_ckpt / "config.json"
    src_raw = json.loads(vis_cfg_path.read_text(encoding="utf-8")) if vis_cfg_path.exists() else {}
    src_vis = src_raw.get("vision_config", src_raw)

    proj_cfg = PerceptionProjectorConfig(
        spatial_merge_size=options.spatial_merge_size,
        mlp_hidden_size=options.projector_hidden_size,
        output_hidden_size=llm_hidden_size,
        use_image_newline=options.use_image_newline,
    )
    return Siglip2VisionConfig(
        vision_arch="siglip2",
        hidden_size=int(src_vis.get("hidden_size", 1152)),
        intermediate_size=int(src_vis.get("intermediate_size", 4304)),
        num_hidden_layers=int(src_vis.get("num_hidden_layers", 27)),
        num_attention_heads=int(src_vis.get("num_attention_heads", 16)),
        num_channels=int(src_vis.get("num_channels", 3)),
        patch_size=options.patch_size,
        position_embedding_size=options.position_embedding_size,
        layer_norm_eps=float(src_vis.get("layer_norm_eps", 1.0e-6)),
        hidden_act=str(src_vis.get("hidden_act", "gelu_pytorch_tanh")),
        projector=proj_cfg,
    )


def _map_llm_key(key: str, target_arch: str, vision_prefix: str) -> str | None:
    """Map one source LLM key to merged VLM FQN, or return ``None`` to drop it."""
    if target_arch == "glm5_next":
        if key == vision_prefix or key.startswith(f"{vision_prefix}."):
            return None
        return key
    if target_arch == "place_holder":
        if key == vision_prefix or key.startswith(f"{vision_prefix}."):
            return None
        if key.startswith("model.language_model."):
            return key
        if key.startswith("model."):
            return f"model.language_model.{key[len('model.'):]}"
        return key
    raise ValueError(f"unsupported target_arch: {target_arch!r}")


def _strip_siglip2_source_key(key: str) -> str | None:
    """Strip HF SigLIP2 prefix and return ``None`` for intentionally dropped non-tower keys."""
    if key.startswith("text_model.") or key in ("logit_scale", "logit_bias"):
        return None
    if key.startswith("vision_model."):
        sub = key[len("vision_model."):]
    else:
        sub = key
    if sub.startswith("head."):
        return None
    if sub.startswith(("embeddings.", "encoder.", "post_layernorm.")):
        return sub
    raise ValueError(
        f"unrecognized key in HF SigLIP2 vision checkpoint: {key!r}; refusing to drop silently"
    )


def _cast_floating(tensor: Tensor, target_dtype: torch.dtype | None) -> Tensor:
    """Cast floating-point tensors when an explicit target dtype was requested."""
    if target_dtype is not None and tensor.is_floating_point():
        return tensor.to(dtype=target_dtype)
    return tensor


def _build_merged_config(
    llm_config: dict[str, Any],
    vision_config: Siglip2VisionConfig,
    options: MergeCheckpointOptions,
) -> dict[str, Any]:
    """Assemble the merged Hugging Face ``config.json`` payload."""
    if options.target_arch == "glm5_next":
        merged = dict(llm_config)
        merged["vision_config"] = vision_config.to_dict()
        if options.image_token_id is not None:
            merged["image_token_id"] = int(options.image_token_id)
        return merged

    if options.target_arch == "place_holder":
        text_config = dict(llm_config.get("text_config", llm_config))
        image_token_id = (
            int(options.image_token_id)
            if options.image_token_id is not None
            else int(llm_config.get("image_token_id", 131071))
        )
        return {
            "architectures": ["PlaceHolderForConditionalGeneration"],
            "model_type": "place_holder",
            "text_config": text_config,
            "vision_config": vision_config.to_dict(),
            "image_token_id": image_token_id,
            "tie_word_embeddings": bool(text_config.get("tie_word_embeddings", False)),
            "torch_dtype": options.dtype if options.dtype != "auto" else text_config.get("torch_dtype", "bfloat16"),
        }
    raise ValueError(f"unsupported target_arch: {options.target_arch!r}")


def _copy_tokenizer_assets(llm_ckpt: Path, output_dir: Path) -> list[str]:
    """Copy tokenizer and auxiliary config files from ``llm_ckpt`` without overwriting merged files."""
    copied: list[str] = []
    for entry in sorted(llm_ckpt.iterdir()):
        if not entry.is_file():
            continue
        if entry.name in _SKIP_ASSET_FILES or entry.suffix == ".safetensors" or entry.suffix == ".bin":
            continue
        if entry.suffix in _TOKENIZER_ASSET_EXTS:
            shutil.copy2(entry, output_dir / entry.name)
            copied.append(entry.name)
    return copied


def merge_siglip2_vlm_checkpoint(options: MergeCheckpointOptions) -> dict[str, Any]:
    """Merge an LLM checkpoint, HF SigLIP2 weights, and Perception projector into one checkpoint.

    Args:
        options: Merge configuration and policy flags.

    Returns:
        Audit manifest dictionary written to ``output_dir/merge_manifest.json``.

    Raises:
        ValueError: If policies, shapes, or expected vision key bijection checks fail.
    """
    if options.target_arch not in ("place_holder", "glm5_next"):
        raise ValueError(f"target_arch must be 'place_holder' or 'glm5_next', got {options.target_arch!r}")
    if options.pos_embed_policy not in ("strict", "interpolate", "random"):
        raise ValueError(f"invalid pos_embed_policy: {options.pos_embed_policy!r}")
    if options.patch_embed_policy not in ("strict", "random"):
        raise ValueError(f"invalid patch_embed_policy: {options.patch_embed_policy!r}")
    if options.init_projector not in ("random", "from-file"):
        raise ValueError(f"invalid init_projector: {options.init_projector!r}")
    if options.dtype not in _TARGET_DTYPES:
        raise ValueError(f"invalid dtype: {options.dtype!r}")

    target_dtype = _TARGET_DTYPES[options.dtype]
    max_shard_bytes = parse_size_bytes(options.max_shard_size)
    options.output_dir.mkdir(parents=True, exist_ok=True)

    llm_config_path = options.llm_ckpt / "config.json"
    if not llm_config_path.exists():
        raise FileNotFoundError(f"LLM config.json not found at {llm_config_path}")
    llm_config = json.loads(llm_config_path.read_text(encoding="utf-8"))
    llm_hidden_size = _resolve_llm_hidden_size(llm_config, options.target_arch)
    vision_config = _resolve_vision_config(options.vision_ckpt, options, llm_hidden_size)

    # Derive exact target shapes for the vision tower and projector on meta device (zero memory).
    with torch.device("meta"):
        meta_tower = Siglip2VisionTransformer(vision_config)
        meta_projector = PerceptionConvProjector(vision_config.hidden_size, vision_config.projector)
    expected_tower_shapes = {name: tuple(param.shape) for name, param in meta_tower.named_parameters()}
    expected_projector_shapes = {name: tuple(param.shape) for name, param in meta_projector.named_parameters()}

    writer = _StreamingShardWriter(options.output_dir, max_shard_bytes)
    inferred_dtype: torch.dtype | None = target_dtype

    llm_copied: list[str] = []
    llm_dropped: list[str] = []
    for key, tensor in iter_safetensors_dir(options.llm_ckpt):
        mapped = _map_llm_key(key, options.target_arch, options.vision_prefix)
        if mapped is None:
            llm_dropped.append(key)
            continue
        if inferred_dtype is None and tensor.is_floating_point():
            inferred_dtype = tensor.dtype
        writer.add(mapped, _cast_floating(tensor, target_dtype))
        llm_copied.append(mapped)

    tower_prefix = f"{options.vision_prefix}.vision_tower"
    projector_prefix = f"{options.vision_prefix}.projector"

    vision_copied: list[str] = []
    vision_interpolated: list[str] = []
    vision_randomized: list[str] = []
    vision_dropped: list[str] = []
    seen_tower_keys: set[str] = set()

    torch.manual_seed(options.seed)
    for key, tensor in iter_safetensors_dir(options.vision_ckpt):
        sub_key = _strip_siglip2_source_key(key)
        if sub_key is None:
            vision_dropped.append(key)
            continue
        if sub_key not in expected_tower_shapes:
            raise ValueError(
                f"HF SigLIP2 key {key!r} (mapped subkey {sub_key!r}) is not part of "
                f"target Siglip2VisionTransformer"
            )
        if sub_key in seen_tower_keys:
            raise ValueError(f"duplicate vision key in source checkpoint: {key!r}")
        seen_tower_keys.add(sub_key)

        expected_shape = expected_tower_shapes[sub_key]
        out_fqn = f"{tower_prefix}.{sub_key}"
        if sub_key == "embeddings.position_embedding.weight":
            if tuple(tensor.shape) == expected_shape:
                out_tensor = _cast_floating(tensor, inferred_dtype)
                vision_copied.append(out_fqn)
            elif options.pos_embed_policy == "strict":
                raise ValueError(
                    f"position_embedding shape mismatch under strict policy: "
                    f"source={tuple(tensor.shape)}, expected={expected_shape}"
                )
            elif options.pos_embed_policy == "interpolate":
                if tensor.shape[1] != expected_shape[1]:
                    raise ValueError(
                        f"cannot interpolate position_embedding across different hidden_size: "
                        f"source={tuple(tensor.shape)}, expected={expected_shape}"
                    )
                interp = _interpolate_position_table(tensor, vision_config.pos_grid_hw)
                out_tensor = _cast_floating(interp, inferred_dtype)
                vision_interpolated.append(out_fqn)
            else:
                rand_t = torch.empty(expected_shape, dtype=inferred_dtype or torch.float32)
                torch.nn.init.normal_(rand_t, mean=0.0, std=vision_config.initializer_range)
                out_tensor = rand_t
                vision_randomized.append(out_fqn)
            writer.add(out_fqn, out_tensor)
            continue

        if sub_key in ("embeddings.patch_embedding.weight", "embeddings.patch_embedding.bias"):
            if tuple(tensor.shape) == expected_shape:
                out_tensor = _cast_floating(tensor, inferred_dtype)
                vision_copied.append(out_fqn)
            elif options.patch_embed_policy == "strict":
                raise ValueError(
                    f"{sub_key} shape mismatch under strict policy: "
                    f"source={tuple(tensor.shape)}, expected={expected_shape}"
                )
            else:
                rand_t = torch.empty(expected_shape, dtype=inferred_dtype or torch.float32)
                if sub_key.endswith(".bias"):
                    torch.nn.init.zeros_(rand_t)
                else:
                    torch.nn.init.normal_(rand_t, mean=0.0, std=vision_config.initializer_range)
                out_tensor = rand_t
                vision_randomized.append(out_fqn)
            writer.add(out_fqn, out_tensor)
            continue

        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"vision tensor {key!r} shape mismatch: source={tuple(tensor.shape)}, expected={expected_shape}"
            )
        writer.add(out_fqn, _cast_floating(tensor, inferred_dtype))
        vision_copied.append(out_fqn)

    missing_tower = sorted(set(expected_tower_shapes) - seen_tower_keys)
    if missing_tower:
        raise ValueError(
            f"HF SigLIP2 checkpoint is missing {len(missing_tower)} required vision tensor(s): "
            f"{missing_tower[:10]}"
        )

    projector_written: list[str] = []
    if options.init_projector == "random":
        torch.manual_seed(options.seed)
        projector = PerceptionConvProjector(vision_config.hidden_size, vision_config.projector)
        for sub_key, param in projector.named_parameters():
            out_fqn = f"{projector_prefix}.{sub_key}"
            writer.add(out_fqn, _cast_floating(param.detach(), inferred_dtype))
            projector_written.append(out_fqn)
    else:
        if options.projector_ckpt is None:
            raise ValueError("--projector-ckpt is required when --init-projector=from-file")
        seen_proj: set[str] = set()
        for key, tensor in iter_safetensors_dir(options.projector_ckpt):
            sub_key = key[len(f"{projector_prefix}."):] if key.startswith(f"{projector_prefix}.") else key
            if sub_key not in expected_projector_shapes:
                raise ValueError(f"unexpected projector checkpoint key: {key!r}")
            if tuple(tensor.shape) != expected_projector_shapes[sub_key]:
                raise ValueError(
                    f"projector key {key!r} shape mismatch: "
                    f"source={tuple(tensor.shape)}, expected={expected_projector_shapes[sub_key]}"
                )
            seen_proj.add(sub_key)
            out_fqn = f"{projector_prefix}.{sub_key}"
            writer.add(out_fqn, _cast_floating(tensor, inferred_dtype))
            projector_written.append(out_fqn)
        missing_proj = sorted(set(expected_projector_shapes) - seen_proj)
        if missing_proj:
            raise ValueError(f"projector checkpoint is missing keys: {missing_proj}")

    weight_map = writer.finalize()
    merged_config = _build_merged_config(llm_config, vision_config, options)
    (options.output_dir / "config.json").write_text(
        json.dumps(merged_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    copied_assets = _copy_tokenizer_assets(options.llm_ckpt, options.output_dir)

    manifest = {
        "target_arch": options.target_arch,
        "llm_ckpt": str(options.llm_ckpt),
        "vision_ckpt": str(options.vision_ckpt),
        "output_dir": str(options.output_dir),
        "vision_config": vision_config.to_dict(),
        "pos_embed_policy": options.pos_embed_policy,
        "patch_embed_policy": options.patch_embed_policy,
        "init_projector": options.init_projector,
        "seed": options.seed,
        "dtype": str(inferred_dtype),
        "total_tensors": len(weight_map),
        "total_bytes": writer.total_bytes,
        "counts": {
            "llm_copied": len(llm_copied),
            "llm_dropped": len(llm_dropped),
            "vision_copied": len(vision_copied),
            "vision_interpolated": len(vision_interpolated),
            "vision_randomized": len(vision_randomized),
            "vision_dropped": len(vision_dropped),
            "projector_written": len(projector_written),
        },
        "llm_dropped_keys": sorted(llm_dropped),
        "vision_dropped_keys": sorted(vision_dropped),
        "vision_interpolated_keys": sorted(vision_interpolated),
        "vision_randomized_keys": sorted(vision_randomized),
        "projector_keys": sorted(projector_written),
        "copied_assets": copied_assets,
    }
    (options.output_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Merged checkpoint written to %s (total=%d tensors: llm=%d, vision=%d, projector=%d)",
        options.output_dir,
        len(weight_map),
        len(llm_copied),
        len(seen_tower_keys),
        len(projector_written),
    )
    return manifest


def _parse_bool_flag(raw: str) -> bool:
    """Parse CLI boolean strings cleanly."""
    lowered = raw.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected boolean string, got {raw!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``merge_siglip2_vlm_ckpt``."""
    parser = argparse.ArgumentParser(
        description="Merge LLM weights, HF SigLIP2 vision weights, and Perception projector into one checkpoint."
    )
    parser.add_argument("--target-arch", required=True, choices=("place_holder", "glm5_next"))
    parser.add_argument("--llm-ckpt", required=True, type=Path)
    parser.add_argument("--vision-ckpt", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--position-embedding-size", default="32")
    parser.add_argument("--spatial-merge-size", type=int, default=2)
    parser.add_argument("--projector-hidden-size", type=int, default=3072)
    parser.add_argument("--use-image-newline", type=_parse_bool_flag, default=True)
    parser.add_argument("--pos-embed-policy", choices=("strict", "interpolate", "random"), default="strict")
    parser.add_argument("--patch-embed-policy", choices=("strict", "random"), default="strict")
    parser.add_argument("--init-projector", choices=("random", "from-file"), default="random")
    parser.add_argument("--projector-ckpt", type=Path, default=None)
    parser.add_argument("--image-token-id", type=int, default=None)
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    options = MergeCheckpointOptions(
        target_arch=args.target_arch,
        llm_ckpt=args.llm_ckpt,
        vision_ckpt=args.vision_ckpt,
        output_dir=args.output_dir,
        patch_size=args.patch_size,
        position_embedding_size=_parse_pos_grid_arg(args.position_embedding_size),
        spatial_merge_size=args.spatial_merge_size,
        projector_hidden_size=args.projector_hidden_size,
        use_image_newline=args.use_image_newline,
        pos_embed_policy=args.pos_embed_policy,
        patch_embed_policy=args.patch_embed_policy,
        init_projector=args.init_projector,
        projector_ckpt=args.projector_ckpt,
        image_token_id=args.image_token_id,
        dtype=args.dtype,
        max_shard_size=args.max_shard_size,
        seed=args.seed,
    )
    merge_siglip2_vlm_checkpoint(options)


if __name__ == "__main__":
    main()
