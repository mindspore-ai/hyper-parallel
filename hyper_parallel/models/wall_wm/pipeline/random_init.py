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
"""Construct the authoritative Wan2.2 graph without downloading weights."""

from __future__ import annotations

import logging
from functools import partial
from collections.abc import Mapping

import torch

from hyper_parallel.models.wall_wm.modeling.wan_dit import WanModel
from hyper_parallel.models.wall_wm.modeling.wan_text_encoder import WanTextEncoder
from hyper_parallel.models.wall_wm.modeling.wan_vae import WanVideoVAE38
from hyper_parallel.models.wall_wm.pipeline.model_manager import ModelManager


def random_wan22_models(*, device: str | torch.device, torch_dtype: torch.dtype,
                        skip_text_encoder: bool = False, config: Mapping | None = None) -> ModelManager:
    """Build native modules; optional shape overrides support focused tests.

    Args:
        device: Construction device, normally CPU or meta for inventory.
        torch_dtype: Parameter initialization dtype.
        skip_text_encoder: Whether a supplied feature cache replaces UMT5.
        config: Optional dit/text_encoder/vae constructor overrides.

    Returns:
        The native manager containing the complete constructed modules.
    """
    config = dict(config or {})
    unknown = set(config) - {"dit", "text_encoder", "vae"}
    if unknown or any(not isinstance(value, Mapping) for value in config.values()):
        raise ValueError("random_init_config accepts dit/text_encoder/vae mappings only")
    dit_config = {
        "has_image_input": False, "patch_size": (1, 2, 2), "in_dim": 48,
        "dim": 3072, "ffn_dim": 14336, "freq_dim": 256, "text_dim": 4096,
        "out_dim": 48, "num_heads": 24, "num_layers": 30, "eps": 1e-6,
        "seperated_timestep": True, "require_clip_embedding": False,
        "require_vae_embedding": False, "fuse_vae_embedding_in_latents": True,
    }
    dit_config.update(config.get("dit", {}))
    if dit_config["dim"] % dit_config["num_heads"]:
        raise ValueError("DiT hidden size must be divisible by its attention heads")
    manager = ModelManager(device=device, torch_dtype=torch_dtype)
    constructors = [
        ("wan_video_dit", partial(WanModel, **dit_config)),
        ("wan_video_vae", partial(WanVideoVAE38, **config.get("vae", {}))),
    ]
    if not skip_text_encoder:
        constructors.append(("wan_video_text_encoder", partial(WanTextEncoder, **config.get("text_encoder", {}))))
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch_dtype)
        for name, constructor in constructors:
            logging.info("Randomly initializing %s without weight files", name)
            model = constructor()
            if any(parameter.is_meta for parameter in model.parameters()):
                # Keep config-derived buffers real while parameters remain empty.
                model = model.to(dtype=torch_dtype)
            else:
                model = model.to(device=device, dtype=torch_dtype)
            manager.model.append(model)
            manager.model_name.append(name)
            manager.model_path.append("random-init/Wan2.2-TI2V-5B")
    finally:
        torch.set_default_dtype(original_dtype)
    return manager
