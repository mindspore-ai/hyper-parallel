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
"""Shared parameter-only sharding for module families."""

from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


def replicated_parameter_sharding(
    *, module: nn.Module, module_fqn: str, member: Any, context: FamilyShardingContext,
) -> ModuleShardingSpec:
    """Replicate all parameters and leave activation layout to callers."""
    del module_fqn, member
    replicated = {axis: Replicate() for axis in context.mesh_dim_names}
    return ModuleShardingSpec(
        params={name: dict(replicated) for name, _ in module.named_parameters()},
        in_src={}, in_dst={}, is_boundary=False,
    )
