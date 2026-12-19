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
"""Declare Qwen3.5 Gated DeltaNet parameter sharding roles."""

from collections.abc import Mapping
from typing import Any


def build_parameter_sharding_rules() -> list[tuple[list[str] | str, Any]]:
    """Return GDN parameter roles not covered by generic naming rules."""
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        ("in_proj_qkv", ParamRole.FUSED_QKV),
        (["in_proj_z", "in_proj_b", "in_proj_a", "conv1d"], ParamRole.COLWISE),
        (["A_log", "dt_bias"], ParamRole.COLWISE),
        ("out_proj", ParamRole.ROWWISE),
    ]


def validate_parallelism(config: Any, context: Mapping[str, Any] | None) -> None:
    """Check the native decoder's grouped projections before allocating layers.

    Args:
        config: Dense text configuration.
        context: Logical degrees chosen by the model builder.
    """
    if not context:
        return
    tp = context.get("tp_size", 1)
    if context.get("ep_size", 1) != 1:
        raise ValueError("Qwen3.5 Dense has no experts to partition, use ep_size=1")
    if len(config.layer_types) != config.num_hidden_layers:
        raise ValueError("Qwen3.5 requires one layer type per decoder layer")
    # Each attention family validates its own TP and CP head grouping.
    if config.intermediate_size % tp:
        raise ValueError("intermediate_size must be divisible by TP")


__all__ = ["build_parameter_sharding_rules", "validate_parallelism"]
