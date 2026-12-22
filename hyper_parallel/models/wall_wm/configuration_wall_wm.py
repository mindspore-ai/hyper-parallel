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
"""Serializable WALL-WM construction settings, independent of the old trainer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers import PretrainedConfig
import yaml

_DEFAULTS = {
    "model_paths": None,
    "model_id_with_origin_paths": None,
    "trainable_models": None,
    "random_init": False,
    "tokenizer_path": None,
    "enable_action": False,
    "action_dim": 14,
    "action_transformer_dim": None,
    "action_loss_weight": 1.0,
    "video_loss_weight": 1.0,
    "video_loss_weight_start_step": 15000,
    "ignore_video_loss": False,
    "action_video_block_mapping": None,
    "constraint_loss_weight": 0.0,
    "dct_loss_weight": 0.0,
    "separate_flow_matching": False,
    "action_batch_size": 4,
    "action_pred_type": 'v_pred',
    "second_head_loss_weight": 0.0,
    "timestep_sample_mode": 'uniform',
    "action_beta_alpha": 1.0,
    "action_beta_beta": 3.0,
    "enable_action_training_weight": False,
    "sync_action_denoising": False,
    "skip_vae_decode": False,
    "scheduler_shift": 5.0,
    "share_state_action_encoder": True,
    "local_alignment_pe": False,
    "state_attn": False,
    "action_as_condition": False,
    "action_tokenizer_ckpt_path": None,
    "action_timestep_mapping": None,
    "video_early_stop_for_action": True,
    "video_train_anchors": None,
    "video_train_anchor_inference_steps": 50,
    "video_train_window": 20,
    "vga_post_training": False,
    "vga_post_action_updates_per_video": 1,
    "detach_video_features": True,
    "fixed_resolution": True,
    "height": 208,
    "width": 224,
    "num_views": 3,
    "multi_views": True,
    "extra_inputs": None,
    "view_as_tokens": False,
    "view_attn_block_interval": 1,
    "view_keep_all_prob": 1.0,
    "use_sightcone_matching": False,
    "cross_view_masking_prob": 0.0,
    "cross_view_masking_condition_prob": 0.0,
    "cross_view_masking_max_len": 5,
    "mask_region_loss_weight": 1.0,
    "physical_view_ids": None,
    "only_train_view_attention": False,
    "init_action_from_dit": False,
    "init_cross_attn_q_from_dit": False,
    "zero_init_cross_attn_o": False,
    "zero_init_action_output": False,
    "max_timestep_boundary": 1.0,
    "min_timestep_boundary": 0.0,
    "prompt_template": None,
    "prompt_priority_order": None,
    "text_feature_cache_path": None,
    "lora_base_model": None,
    "lora_target_modules": 'q,k,v,o,ffn.0,ffn.2',
    "lora_rank": 32,
    "lora_checkpoint": None,
}
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class WallWMConfig(PretrainedConfig):
    """Describe the authoritative graph and model-owned PEFT options.

    ``model_kwargs.gradient_checkpointing_stride`` checkpoints every Nth video
    block when native checkpointing is enabled; its default is 1. The optional
    ``skip_text_encoder_backward_prefetch`` excludes only the frozen UMT5 encoder
    from backward prefetch lists and defaults to False. The optional
    ``retain_denoiser_parameters_for_backward`` keeps denoiser weights gathered
    until backward consumes them, while leaving frozen conditioning towers sharded.

    Args:
        model_kwargs: Original WALL-WM model section, including LoRA settings.
        data_kwargs: Forward preprocessing settings owned by the original data section.
        initialization_dtype: Construction dtype before framework mixed precision.
        compute_dtype: Runtime tensor dtype used by the native pipeline.
        initialization_device: Ordinary construction device. The framework's meta
            context defers parameter allocation independently for distributed builds.
        **kwargs: Standard config serialization metadata.
    """

    model_type = "wall_wm"

    def __init__(self, model_kwargs: dict | None = None, data_kwargs: dict | None = None,
                 initialization_dtype: str = "float32", compute_dtype: str = "bfloat16",
                 initialization_device: str = "cpu", **kwargs: Any) -> None:
        """Validate portable graph settings and retain the original model section."""
        super().__init__(**kwargs)
        if initialization_dtype not in _DTYPES or compute_dtype not in _DTYPES:
            raise ValueError("WALL-WM dtypes must be float32, bfloat16, or float16")
        if initialization_device != "cpu":
            raise ValueError("Use CPU for ordinary construction; distributed builds select meta through the framework")
        self.architectures = ["WallWMForActionTraining"]
        self.model_kwargs = deepcopy(model_kwargs or {})
        self.data_kwargs = deepcopy(data_kwargs or {})
        stride = self.model_kwargs.get("gradient_checkpointing_stride", 1)
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
            raise ValueError("gradient_checkpointing_stride must be a positive integer")
        skip_prefetch = self.model_kwargs.get("skip_text_encoder_backward_prefetch", False)
        if not isinstance(skip_prefetch, bool):
            raise ValueError("skip_text_encoder_backward_prefetch must be a bool")
        retention = self.model_kwargs.get("retain_denoiser_parameters_for_backward", False)
        if not isinstance(retention, bool):
            raise ValueError("retain_denoiser_parameters_for_backward must be a bool")
        self.initialization_dtype = initialization_dtype
        self.compute_dtype = compute_dtype
        self.initialization_device = initialization_device
        if self.model_kwargs.get("use_qwen25") or self.model_kwargs.get("use_qwen35"):
            raise ValueError("This integration supports the authoritative UMT5 training path")

    def native_model_config(self) -> SimpleNamespace:
        """Resolve native defaults without importing the original trainer registry."""
        values = deepcopy(_DEFAULTS)
        values.update(self.model_kwargs)
        values["initialization_dtype"] = _DTYPES[self.initialization_dtype]
        values["initialization_device"] = self.initialization_device
        return SimpleNamespace(**values)

    @classmethod
    def from_training_config(cls, path: str, **overrides: Any) -> "WallWMConfig":
        """Read the original model/data YAML and apply explicit model overrides.

        Args:
            path: Local WALL-WM training YAML.
            **overrides: Explicit config values; model_kwargs merges with the YAML model section.

        Returns:
            The portable config containing no trainer or distributed objects.
        """
        with Path(path).open(encoding="utf-8") as handle:
            settings = yaml.safe_load(handle)
        if not isinstance(settings, dict) or not isinstance(settings.get("model"), dict):
            raise ValueError("WALL-WM training YAML must contain a model mapping")
        model = dict(settings["model"])
        model.update(overrides.pop("model_kwargs", {}) or {})
        data = dict(settings.get("data", {}))
        data.update(overrides.pop("data_kwargs", {}) or {})
        return cls(model_kwargs=model, data_kwargs=data, **overrides)
