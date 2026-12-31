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
"""Model-independent lifecycle context for externally managed parameters."""
# pylint: disable=unsupported-binary-operation

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class ExternalBuildContext:
    """Information available after source-layout planning and before FSDP."""

    mesh_context: Any
    source_shard_info: Any
    init_device: torch.device | None
    model_init_dtype: torch.dtype | None
    validate_placement: bool


@dataclass(frozen=True)
class ExternalLoadContext:
    """Information needed to initialize one rank's external parameters."""

    load_base_model: bool
    pretrained_path: str | None
    weights_mapping: Any


@dataclass(frozen=True)
class ExternalMaterializationResult:
    """Exact target and source key sets consumed by external loading."""

    target_fqns: frozenset[str]
    source_keys: frozenset[str]


@dataclass(frozen=True)
class CheckpointTensorShard:
    """Describe live local storage for checking a logical checkpoint tensor.

    External-state providers may expose ``checkpoint_tensor_shards()`` returning
    these descriptors by model FQN. ``logical_shape`` excludes storage padding.
    """

    tensor: torch.Tensor
    global_shape: tuple[int, ...]
    offsets: tuple[int, ...]
    logical_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class GradientPreparation:
    """Combined gradient norm and clipping result."""

    global_norm: torch.Tensor
    clip_coefficient: torch.Tensor
    post_clip_norm: torch.Tensor


@dataclass(frozen=True)
class CheckpointRuntime:
    """Checkpoint location, topology and requested save or restore scope.

    ``step_dir`` is the concrete checkpoint directory for all dense and external
    state. Restore callers must resolve root directories and latest pointers
    before constructing this runtime.
    """

    step_dir: str
    mesh_context: Any
    include_optimizer: bool
    include_train_state: bool
    global_step: int | None = None
    persisted_optimizer_keys: frozenset[str] = frozenset()


def validate_host_joint_fsdp(strategy: Any) -> None:
    """Check the dense FSDP schedule independently of the Host table and dtype casts.

    The joint graph reduces every microbatch, shards managed parameters by
    mesh and keeps their storage on the accelerator. Only the external rows
    are staged from CPU. Eager FSDP owns the other schedules.
    """
    if getattr(strategy, "enable_offload", False):
        raise ValueError("Host joint graph does not support fsdp_config.enable_offload=true "
                         "(dense weight and gradient CPU offload)")
    if not getattr(strategy, "requires_grad_sync", True):
        raise ValueError("Host joint graph does not support fsdp_config.requires_grad_sync=false "
                         "(deferred gradient sync)")
    if getattr(strategy, "replicate_params", None):
        raise ValueError("Host joint graph does not support nonempty fsdp_config.replicate_params")


def get_model_external_state(model: nn.Module) -> Any:
    """Return the optional model-owned external state object.

    Args:
        model: Model being built or inspected.
    """
    return getattr(model, "_hp_external_state", None)
