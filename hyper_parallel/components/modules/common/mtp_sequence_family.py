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
"""Register fixed-length MTP input preparation with the model parallel planner."""

from typing import Any

from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from .mtp_sequence import MTPSequenceModule


def _sequence_layout(**_kwargs: Any) -> ModuleShardingSpec:
    """The model supplies CP-local token IDs replicated across TP ranks."""
    return ModuleShardingSpec(params={}, in_src={}, in_dst={}, is_boundary=False)


def mtp_sequence(*, context: Any = None, mesh: Any = None) -> MTPSequenceModule:
    """Build a sequence aligner for an existing mesh or later model preparation."""
    return build_family(mtp_sequence, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="mtp_sequence", baseline=mtp_sequence, default_variant="local",
    variants={"local": f"{MTPSequenceModule.__module__}.MTPSequenceModule"}, sharding=_sequence_layout,
))
