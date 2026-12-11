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
"""Construction and runtime-input provider for native WALL-WM plus upstream PEFT."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyper_parallel.models.wall_wm.configuration_wall_wm import WallWMConfig
from hyper_parallel.models.wall_wm.modeling_wall_wm import WallWMForActionTraining


class WallWMModelProvider:
    """Build the authoritative graph without enabling Hyper-native LoRA."""

    @staticmethod
    def prepare(distributed_setup: Any, *, peft_config: Any = None, **kwargs: Any) -> None:
        """Reject double LoRA injection and parallel axes not validated by this adapter."""
        del kwargs
        if peft_config is not None:
            raise ValueError("WALL-WM owns original PEFT injection; set the Trainer's peft field to null")
        mesh = getattr(distributed_setup, "mesh_context", None)
        if mesh is not None:
            unsupported = {axis: getattr(mesh, axis + "_size", 1) for axis in ("tp", "cp", "pp", "ep")
                           if getattr(mesh, axis + "_size", 1) != 1}
            if unsupported:
                raise ValueError(f"WALL-WM currently validates DP/FSDP/HSDP only: {unsupported}")

    @staticmethod
    def build_from_config(config: WallWMConfig | Mapping, **kwargs: Any) -> WallWMForActionTraining:
        """Construct all towers and inject original PEFT before parallel planning."""
        del kwargs
        if isinstance(config, Mapping):
            options = dict(config)
            path = options.pop("train_config_path", None)
            config = (WallWMConfig.from_training_config(path, **options)
                      if path is not None else WallWMConfig(**options))
        if config.initialization_device != "cpu":
            raise ValueError("WALL-WM training requires CPU initialization to preserve coupled copies and LoRA zeros")
        return WallWMForActionTraining(config)

    build_model = build_from_config

    @staticmethod
    def prepare_training_inputs(micro_batch: dict, *, global_step: int) -> dict:
        """Pass the optimizer-update clock to native flow-matching schedules."""
        return {**micro_batch, "global_step": global_step}
