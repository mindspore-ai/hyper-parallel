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
"""Meta-materialization initialization and Wan-to-MoT weight loading for GWP."""

from __future__ import annotations

from contextlib import ExitStack
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

try:
    from hyper_parallel import DTensor, distribute_tensor
except ImportError:  # pragma: no cover
    DTensor = ()  # type: ignore[assignment]
    distribute_tensor = None  # type: ignore[assignment]


def _is_dtensor(value: Any) -> bool:
    return isinstance(value, DTensor)


def full_parameter(value: torch.Tensor) -> torch.Tensor:
    """Return a full tensor for parameters that may be DTensor-sharded."""
    return value.full_tensor() if _is_dtensor(value) else value


@torch.no_grad()
def copy_parameter_(target: torch.Tensor, value: torch.Tensor) -> None:
    """Copy ``value`` into a full, sharded, or local parameter/buffer."""
    value = value.to(device=target.device, dtype=target.dtype)
    if _is_dtensor(target):
        # distribute_tensor moves the source onto the mesh device while slicing.
        sharded = distribute_tensor(value, target.device_mesh, target.placements)
        target.to_local().copy_(sharded.to_local())
        return
    target.copy_(value)


def _local(param: torch.Tensor) -> torch.Tensor:
    return param.to_local() if _is_dtensor(param) else param


def _init_normal_(param: torch.Tensor, mean: float, std: float) -> None:
    with torch.no_grad():
        nn.init.normal_(_local(param), mean=mean, std=std)


def _init_uniform_(param: torch.Tensor, a: float, b: float) -> None:
    with torch.no_grad():
        nn.init.uniform_(_local(param), a=a, b=b)


def _init_zeros_(param: torch.Tensor) -> None:
    with torch.no_grad():
        nn.init.zeros_(_local(param))


def _init_ones_(param: torch.Tensor) -> None:
    with torch.no_grad():
        nn.init.ones_(_local(param))


@torch.no_grad()
def initialize_random_parameters(transformer: nn.Module) -> None:
    """Replay the native constructor's random initialization on materialized shards."""
    for module in transformer.modules():
        for param in module.parameters(recurse=False):
            if param.is_meta:
                raise ValueError("GWP parameters must be materialized before initialize_weights()")
        reset = getattr(module, "reset_parameters", None)
        if callable(reset):
            reset()
            continue
        direct = list(module.named_parameters(recurse=False))
        if not direct:
            continue
        for name, param in direct:
            if name in ("scale_shift_table", "action_scale_shift_table"):
                _init_normal_(param, 0.0, float(param.shape[-1]) ** -0.5)
            elif type(module).__name__ == "EmbodimentSpecificLinear" or name in ("weight", "bias") and hasattr(module, "num_categories"):
                weight = getattr(module, "weight", None)
                input_dim = int(weight.shape[1]) if weight is not None else int(param.shape[-1])
                bound = 1.0 / math.sqrt(input_dim)
                _init_uniform_(param, -bound, bound)
            elif name == "pos_embed":
                _init_zeros_(param)
            elif isinstance(module, torch.nn.RMSNorm):
                _init_ones_(param)
            else:
                raise ValueError(f"No GWP initializer for {type(module).__name__}.{name}")

    # Rebuild the non-persistent rotary buffers (lost during meta construction).
    from world_action_model.models.transformer_wa_casual import (  # pylint: disable=import-outside-toplevel
        WanRotaryPosEmbed,
        WanRotaryPosEmbed1D,
    )
    rope = transformer.rope
    fresh = WanRotaryPosEmbed(int(rope.attention_head_dim), tuple(rope.patch_size), int(rope.max_seq_len))
    copy_parameter_(rope.freqs_cos, fresh.freqs_cos)
    copy_parameter_(rope.freqs_sin, fresh.freqs_sin)
    action_rope = transformer.action_rope
    fresh_action = WanRotaryPosEmbed1D(int(action_rope.attention_head_dim), int(action_rope.max_seq_len))
    copy_parameter_(action_rope.freqs_cos, fresh_action.freqs_cos)
    copy_parameter_(action_rope.freqs_sin, fresh_action.freqs_sin)


def _source_files(path: str | Path) -> list[Path]:
    source = Path(path).expanduser()
    if source.is_dir():
        files = sorted(
            item for item in source.iterdir()
            if item.suffix in (".safetensors", ".bin")
        )
    elif source.is_file():
        files = [source]
    else:
        files = []
    if not files:
        raise FileNotFoundError(f"No Wan/GWP pretrained weight files found at {source}")
    return files


def _copy_sliced(target: torch.Tensor, source: torch.Tensor, *, allow_skip: bool = False) -> bool:
    """Copy source into target with leading slices, mirroring native _copy_param_sliced."""
    dst_shape = tuple(target.shape)
    src_shape = tuple(source.shape)
    if src_shape != dst_shape:
        if len(src_shape) != len(dst_shape) or any(s < d for s, d in zip(src_shape, dst_shape)):
            if allow_skip:
                return False
            raise ValueError(f"Cannot slice-load: src shape {src_shape} -> dst shape {dst_shape}")
        slices = tuple(slice(0, d) for d in dst_shape)
        source = source[slices]
    copy_parameter_(target, source)
    return True


@torch.no_grad()
def load_wan_weights(
    transformer: nn.Module,
    pretrained_path: str | Path,
    *,
    strict_load: bool = False,
    skip_action_expert: bool = False,
) -> dict[str, int]:
    """Load Wan dense weights into the MoT transformer on the live parameter layout."""
    targets = dict(transformer.named_parameters())
    files = _source_files(pretrained_path)
    loaded = skipped = unexpected = 0
    strict_loaded = 0

    bin_tensors: dict[str, torch.Tensor] = {}
    with ExitStack() as stack:
        key_to_handle: dict[str, Any] = {}
        for path in files:
            if path.suffix == ".safetensors":
                from safetensors import safe_open  # pylint: disable=import-outside-toplevel
                handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                for key in handle.keys():
                    key_to_handle[key] = handle
            else:
                checkpoint = torch.load(str(path), map_location="cpu")
                if isinstance(checkpoint, dict) and "model" in checkpoint:
                    checkpoint = checkpoint["model"]
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                    checkpoint = checkpoint["state_dict"]
                bin_tensors.update(checkpoint)

        def get_source(key: str) -> torch.Tensor | None:
            if key in key_to_handle:
                return key_to_handle[key].get_tensor(key)
            return bin_tensors.get(key)

        if strict_load:
            for name, target in targets.items():
                source = get_source(name)
                if source is None:
                    continue
                if tuple(source.shape) != tuple(target.shape):
                    skipped += 1
                    continue
                copy_parameter_(target, source)
                strict_loaded += 1
            return {"loaded": strict_loaded, "skipped": skipped, "unexpected": unexpected}

        shared_prefixes = (
            "rope.",
            "patch_embedding.",
            "condition_embedder.",
            "norm_out.",
            "proj_out.",
            "scale_shift_table",
        )
        num_blocks = len(transformer.blocks)
        for name, target in targets.items():
            source_key: str | None = None
            allow_skip = False
            if name.startswith("blocks."):
                parts = name.split(".")
                if len(parts) >= 4 and parts[1].isdigit():
                    block_idx = int(parts[1])
                    if 0 <= block_idx < num_blocks:
                        expert = parts[2]
                        suffix = ".".join(parts[3:])
                        if expert == "visual_expert":
                            source_key = f"blocks.{block_idx}.{suffix}"
                        elif expert == "action_expert":
                            if skip_action_expert:
                                skipped += 1
                                continue
                            source_key = f"blocks.{block_idx}.{suffix}"
                            allow_skip = True
            elif name.startswith("action_condition_embedder."):
                source_key = "condition_embedder." + name[len("action_condition_embedder."):]
                allow_skip = True
            elif name == "action_scale_shift_table":
                source_key = "scale_shift_table"
                allow_skip = True
            elif name.startswith("state_encoder."):
                suffix = name[len("state_encoder."):]
                for prefix in ("state_encoder", "action_encoder"):
                    candidate = f"{prefix}.{suffix}"
                    if get_source(candidate) is not None:
                        source_key = candidate
                        break
                allow_skip = True
            elif name.startswith("action_encoder.") or name.startswith("action_decoder."):
                if skip_action_expert:
                    skipped += 1
                    continue
                source_key = name
                allow_skip = True
            elif name in key_to_handle or name in bin_tensors:
                if any(name == p.rstrip(".") or name.startswith(p) for p in shared_prefixes):
                    source_key = name
            if source_key is None:
                continue
            source = get_source(source_key)
            if source is None:
                if allow_skip:
                    skipped += 1
                else:
                    unexpected += 1
                continue
            if _copy_sliced(target, source, allow_skip=allow_skip):
                loaded += 1
            else:
                skipped += 1

    stats = {"loaded": loaded, "skipped": skipped, "unexpected": unexpected}
    import logging  # pylint: disable=import-outside-toplevel
    logging.getLogger(__name__).info("GWP Wan preload: %s (files=%s)", stats, [p.name for p in files])
    return stats
