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
"""Trainer-pipeline patches for dry-run (model build, distributed, optimizer, scalars)."""

from hyper_parallel.tools.dryrun.patches.trainer.distributed import (
    fsdp_device_context,
    install_distributed_patches,
)
from hyper_parallel.tools.dryrun.patches.trainer.host_scalar import (
    FakeHostScalarShim,
    token_count_scalar_context,
)
from hyper_parallel.tools.dryrun.patches.trainer.model_builder import (
    install_model_build_patches,
    is_model_materialization_deferred,
    model_build_context,
)
from hyper_parallel.tools.dryrun.patches.trainer.optimizer import (
    install_fake_subgroup_patch,
    install_muon_metadata_patch,
    install_optimizer_patches,
)


def install_trainer_patches() -> None:
    """Install all process-local trainer-pipeline patches for dry-run."""
    install_model_build_patches()
    install_distributed_patches()
    install_optimizer_patches()


__all__ = [
    "FakeHostScalarShim",
    "fsdp_device_context",
    "install_distributed_patches",
    "install_fake_subgroup_patch",
    "install_model_build_patches",
    "install_muon_metadata_patch",
    "install_optimizer_patches",
    "install_trainer_patches",
    "is_model_materialization_deferred",
    "model_build_context",
    "token_count_scalar_context",
]
