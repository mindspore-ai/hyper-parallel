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
"""Rebuild MiniCPM-o 4.5 derived positional/rotary buffers after materialization.

HyperParallel constructs meta models inside ``init_empty_weights`` and later
calls ``to_empty()``, which erases every non-persistent buffer that the
upstream model derives inside ``__init__``. MiniCPM-o 4.5 has two such
families: the Qwen3 text decoder's rotary ``inv_freq`` buffers and the
vision resampler's 2D sincos ``pos_embed`` cache. Both are deterministic
functions of the model config, so we register rebuild recipes that reproduce
the exact upstream CPU construction values (float32).
"""

import numpy as np
import torch

from hyper_parallel.models.materialization import register_rebuildable_buffer

_ROTARY_CLASS = "Qwen3RotaryEmbedding"
_RESAMPLER_CLASS = "Resampler"


def _rotary_inv_freq(module: torch.nn.Module) -> torch.Tensor:
    """Recompute the default-rope inverse frequencies using the module config."""
    config = getattr(module, "config", None)
    if config is None:
        raise ValueError(f"{_ROTARY_CLASS} is missing its config")
    rope_type = getattr(module, "rope_type", "default")
    if rope_type == "default":
        compute = getattr(module, "compute_default_rope_parameters", None)
        if callable(compute):
            inv_freq, _ = compute(config)
            return inv_freq.detach().float().clone()
        rope_init_fn = getattr(module, "rope_init_fn", None)
        if callable(rope_init_fn):
            for args in ((config, torch.device("cpu")), (config,)):
                try:
                    inv_freq, _ = rope_init_fn(*args)
                    break
                except TypeError:
                    continue
            else:
                raise ValueError("Qwen3RoPE init function could not be evaluated on CPU")
            return inv_freq.detach().float().clone()
    rope_parameters = getattr(config, "rope_parameters", None) or {}
    theta = rope_parameters.get("rope_theta", getattr(config, "rope_theta", 10000.0))
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim)
    return 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def _sincos_2d(embed_dim: int, grid_shape: tuple[int, int]) -> torch.Tensor:
    """Recompute ``Resampler.pos_embed`` with the upstream numpy formula."""
    height, width = int(grid_shape[0]), int(grid_shape[1])
    grid_h = np.arange(height, dtype=np.float32)
    grid_w = np.arange(width, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)

    def _encode(dim: int, pos: np.ndarray) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float32)
        omega /= dim / 2.0
        omega = 1.0 / 10000**omega
        out = np.einsum("hw,d->hwd", pos, omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=-1)

    half = embed_dim // 2
    emb = np.concatenate([_encode(half, grid[0]), _encode(half, grid[1])], axis=-1)
    return torch.from_numpy(emb).float()


def register_minicpm_o_buffer_materialization(model: torch.nn.Module) -> None:
    """Attach rebuild recipes for the Qwen3 rotary and resampler buffers."""
    for module in model.modules():
        class_name = type(module).__name__
        if class_name == _ROTARY_CLASS:
            inv_freq = _rotary_inv_freq(module)
            for name in ("inv_freq", "original_inv_freq"):
                if name in module._buffers and module._buffers[name] is not None:  # pylint: disable=protected-access
                    register_rebuildable_buffer(module, name, value=inv_freq.clone())
        elif class_name == _RESAMPLER_CLASS and "pos_embed" in module._buffers:  # pylint: disable=protected-access
            pos_embed = module._buffers["pos_embed"]  # pylint: disable=protected-access
            if pos_embed is None:
                continue
            value = _sincos_2d(int(module.embed_dim), tuple(pos_embed.shape[:2]))
            register_rebuildable_buffer(module, "pos_embed", value=value)


__all__ = ["register_minicpm_o_buffer_materialization"]
