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
"""Unified dry-run patch entry points separating trainer and model patches."""

from hyper_parallel.tools.dryrun.patches.models import (
    install_moe_replay,
    install_tp_cross_entropy_replay,
)
from hyper_parallel.tools.dryrun.patches.registry import (
    install_registered_model_patches,
    is_patches_installed,
    mark_patches_installed,
    register_model_patch,
)
from hyper_parallel.tools.dryrun.patches.trainer import (
    FakeHostScalarShim,
    fsdp_device_context,
    install_distributed_patches,
    install_model_build_patches,
    install_optimizer_patches,
    install_trainer_patches,
    is_model_materialization_deferred,
    model_build_context,
    token_count_scalar_context,
)


def install_dryrun_patches() -> None:
    """Install all trainer-pipeline patches and registered model patches."""
    if is_patches_installed():
        return
    install_trainer_patches()
    install_registered_model_patches()
    mark_patches_installed()


__all__ = [
    "FakeHostScalarShim",
    "fsdp_device_context",
    "install_distributed_patches",
    "install_dryrun_patches",
    "install_model_build_patches",
    "install_moe_replay",
    "install_optimizer_patches",
    "install_registered_model_patches",
    "install_tp_cross_entropy_replay",
    "install_trainer_patches",
    "is_model_materialization_deferred",
    "is_patches_installed",
    "model_build_context",
    "register_model_patch",
    "token_count_scalar_context",
]
