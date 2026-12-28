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

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


_DEFER_HOST_INIT = ContextVar("defer_host_init", default=False)


@contextmanager
def host_resume_scope(enabled: bool) -> Iterator[None]:
    """Pass trainer restore intent through model factories without global configuration."""
    token = _DEFER_HOST_INIT.set(enabled)
    try:
        yield
    finally:
        _DEFER_HOST_INIT.reset(token)


def defer_host_init() -> bool:
    """Return whether strict DCP loading will supply Host rows before training."""
    return _DEFER_HOST_INIT.get()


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
    deferred_init: bool = False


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


def get_model_external_state(model: nn.Module) -> Any:
    """Return the optional model-owned external state object.

    Args:
        model: Model being built or inspected.
    """
    return getattr(model, "_hp_external_state", None)
