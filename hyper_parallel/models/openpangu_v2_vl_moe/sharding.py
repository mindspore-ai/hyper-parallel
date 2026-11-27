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
"""Model-owned replicated layouts for residual-stream and text projections."""

from fnmatch import fnmatchcase

from torch import nn

from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


_REPLICATED_BOUNDARIES = (
    ("*.layers.*.attn_mhc_pre_module", "x", ("hidden_states", "h_post", "h_res", "residual")),
    ("*.layers.*.mlp_mhc_pre_module", "x", ("hidden_states", "h_post", "h_res", "residual")),
    ("*.layers.*.merge_mhc_module", "x", ("hidden_states",)),
    ("*.layers.*.eh_proj", "input", ("output",)),
    ("*.layers.*.mlp.linear_fc2", "input", ("output",)),
)


def build_model_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Declare layouts that generic naming rules cannot turn into boundaries.

    Args:
        model: Constructed text or multimodal model before parameter sharding.
        context: Logical topology supplied by the planner.

    Returns:
        Complete replicated layouts, including optional gamma and projection biases.
    """
    del context
    layouts = {}
    for fqn, module in model.named_modules():
        for pattern, input_name, output_names in _REPLICATED_BOUNDARIES:
            if not fnmatchcase(fqn, pattern):
                continue
            inputs = {input_name: {"tp": Replicate()}}
            outputs = {name: {"tp": Replicate()} for name in output_names}
            layouts[fqn] = ModuleShardingSpec(
                params={name: {"tp": Replicate()} for name, _ in module.named_parameters()},
                in_src=inputs,
                in_dst=inputs,
                out_src=outputs,
                out_dst=outputs,
            )
            break
    return layouts
