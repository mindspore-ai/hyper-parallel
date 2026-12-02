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
"""Qwen3 parameter roles introduced by the fused SwiGLU replacement."""

from typing import Any


def build_parameter_sharding_rules() -> list[tuple[str, Any]]:
    """Return tensor-parallel roles for Qwen3 replacement parameters.

    The attention family owns the Q/K/V projection transforms. The fused
    SwiGLU replacement introduces ``linear_fc1`` and ``linear_fc2`` names,
    which need explicit gate/up and row-wise TP roles.
    """
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        ("linear_fc1.weight", ParamRole.FUSED_GATE_UP),
        ("linear_fc2.weight", ParamRole.ROWWISE),
    ]
