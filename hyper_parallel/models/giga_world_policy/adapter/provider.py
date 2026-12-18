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
"""Construction and runtime-input provider for GigaWorld-Policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyper_parallel.models.giga_world_policy.configuration_giga_world_policy import GigaWorldPolicyConfig
from hyper_parallel.models.giga_world_policy.modeling_giga_world_policy import GigaWorldPolicyForActionTraining


class GigaWorldPolicyModelProvider:
    """Build the authoritative GWP MoT graph for HyperParallel training."""

    @staticmethod
    def prepare(distributed_setup: Any, *, peft_config: Any = None, **kwargs: Any) -> None:
        """Reject unsupported PEFT and parallel axes."""
        del kwargs
        if peft_config is not None:
            raise ValueError("GigaWorld-Policy currently supports only the full-parameter path; set peft to null")
        mesh = getattr(distributed_setup, "mesh_context", None)
        if mesh is not None:
            unsupported = {axis: getattr(mesh, axis + "_size", 1) for axis in ("tp", "cp", "pp", "ep")
                           if getattr(mesh, axis + "_size", 1) != 1}
            if unsupported:
                raise ValueError(f"GigaWorld-Policy currently validates DP/FSDP/HSDP only: {unsupported}")

    @staticmethod
    def build_from_config(config: GigaWorldPolicyConfig | Mapping, **kwargs: Any) -> GigaWorldPolicyForActionTraining:
        """Construct the GWP wrapper; pretrained weights load in initialize_weights()."""
        del kwargs
        if isinstance(config, Mapping):
            options = dict(config)
            path = options.pop("train_config_path", None)
            config = (GigaWorldPolicyConfig.from_training_config(path, **options)
                      if path is not None else GigaWorldPolicyConfig(**options))
        return GigaWorldPolicyForActionTraining(config)

    build_model = build_from_config

    @staticmethod
    def prepare_training_inputs(micro_batch: dict, *, global_step: int) -> dict:
        """Pass the optimizer-update clock to the wrapper forward."""
        return {**micro_batch, "global_step": global_step}
