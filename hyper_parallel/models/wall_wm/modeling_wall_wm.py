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
"""Canonical WALL-WM model retaining the upstream PEFT injection path."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers.utils import ModelOutput

from hyper_parallel.models.wall_wm.configuration_wall_wm import WallWMConfig, _DTYPES
from hyper_parallel.models.wall_wm.modeling.modeling_wan_act import WanTrainingModule
from hyper_parallel.models.wall_wm.utils.io import load_state_dict


@dataclass
class WallWMOutput(ModelOutput):
    """Keep the differentiable objective separate from log-only sub-losses."""

    loss: torch.Tensor | None = None
    total_loss: torch.Tensor | None = None
    action_loss: torch.Tensor | None = None
    video_loss: torch.Tensor | None = None
    extra_metrics: dict[str, torch.Tensor] | None = None


class WallWMForActionTraining(WanTrainingModule):
    """Construct the complete upstream video/action graph before framework wrapping.

    Args:
        config: Portable graph and original PEFT settings.
    """

    def __init__(self, config: WallWMConfig) -> None:
        """Initialize the original network, coupled copies, PEFT and training schedules."""
        if not isinstance(config, WallWMConfig):
            raise TypeError("WallWMForActionTraining requires WallWMConfig")
        native = config.native_model_config()
        if native.text_feature_cache_path and not Path(native.text_feature_cache_path).is_file():
            raise FileNotFoundError(f"Missing local text feature cache: {native.text_feature_cache_path}")
        if native.random_init and not native.text_feature_cache_path:
            if not native.tokenizer_path or not Path(native.tokenizer_path).is_dir():
                raise FileNotFoundError(
                    "random_init requires an existing local tokenizer_path; no downloads are performed"
                )
        data = config.data_kwargs
        distribution = SimpleNamespace(
            use_gradient_checkpointing=bool(data.get("use_gradient_checkpointing", False)),
            use_gradient_checkpointing_offload=False,
        )
        super().__init__(
            native, distributed_config=distribution,
            image_history_length=int(data.get("image_history_length", 1)),
            obs_history_stride=int(data.get("obs_history_stride", 0)),
            event_level=bool(data.get("event_level", False)),
        )
        # The upstream trainer initializes both training schedules after model construction.
        self.pipe.scheduler.set_timesteps(1000, training=True)
        if self.pipe.separate_flow_matching:
            self.pipe.action_scheduler.set_timesteps(1000, training=True)
        self.config = config
        self._hp_forward_signature = inspect.signature(self.forward)
        self._synchronize_pipeline_runtime()

    def _synchronize_pipeline_runtime(self) -> None:
        parameter = next(self.pipe.dit.parameters())
        self.pipe.device = parameter.device
        self.pipe.torch_dtype = _DTYPES[self.config.compute_dtype]

    def to(self, *args: Any, **kwargs: Any) -> "WallWMForActionTraining":
        """Move model storage while preserving the separately configured runtime dtype."""
        super().to(*args, **kwargs)
        self._synchronize_pipeline_runtime()
        return self

    def initialize_weights(self) -> None:
        """Retain host-initialized cross-tower copies and original PEFT A/B values."""
        if any(parameter.is_meta for parameter in self.parameters()):
            raise ValueError("WALL-WM coupled initialization requires init_device='cpu'")

    def forward(self, data: dict | None = None, global_step: int = 0,
                inputs: dict | None = None) -> WallWMOutput:
        """Run native flow matching without detaching video features for action loss.

        Args:
            data: Native xDataset batch for preprocessing.
            global_step: Completed optimizer updates, including gradient accumulation.
            inputs: Optional already preprocessed native pipeline inputs.

        Returns:
            Original total loss and detached diagnostics.
        """
        self._synchronize_pipeline_runtime()
        values = super().forward(data=data, batch_idx=global_step, inputs=inputs)
        total = values["total_loss"]
        if not isinstance(total, torch.Tensor):
            raise ValueError("WALL-WM total_loss must be a differentiable tensor")
        metrics = {name: value.detach() for name, value in values.items()
                   if name != "total_loss" and isinstance(value, torch.Tensor)}
        return WallWMOutput(loss=total, total_loss=total,
                            action_loss=values.get("action_loss"), video_loss=values.get("video_loss"),
                            extra_metrics=metrics)

    def load_upstream_checkpoint(self, path: str) -> None:
        """Strictly load a complete original checkpoint after native PEFT injection.

        Args:
            path: Original model.safetensors or its checkpoint directory.
        """
        source = Path(path)
        if source.is_dir():
            source = source / "model.safetensors"
        self.load_state_dict(load_state_dict(str(source)), strict=True)
