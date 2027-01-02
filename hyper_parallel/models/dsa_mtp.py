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
"""Construct a prediction stack with its own DSA schedule, independent of the trunk."""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import fields, is_dataclass
from types import SimpleNamespace
from typing import Any

from torch import nn

from hyper_parallel.components.modules.common.mtp import MultiTokenPrediction, build_mtp


def build_dsa_mtp(
    config: Any, *, layer_factory: Callable[[int, Any], nn.Module],
) -> MultiTokenPrediction | None:
    """Translate model options into independent MTP and attention contracts.

    Args:
        config: Model configuration including prediction depth and optional sharing policies.
        layer_factory: Receives a physical step and a stack-local attention config.
            Use the original model config for the remaining decoder components.
    """
    depth = getattr(config, "mtp_num_layers", None)
    if depth is None:
        depth = getattr(config, "num_nextn_predict_layers", None)
    if depth is None:
        return None
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
        raise ValueError("mtp_num_layers must be a nonnegative integer")
    if depth == 0:
        return None

    tied = getattr(config, "mtp_share_parameters", False)
    roles = getattr(config, "mtp_dsa_indexer_types", None)
    legacy = getattr(config, "index_share_for_mtp_iteration", False)
    if not isinstance(legacy, bool):
        raise ValueError("index_share_for_mtp_iteration must be a boolean")
    legacy = legacy and roles is None
    share_kv = getattr(config, "mtp_share_kv_cache", legacy)
    if not isinstance(share_kv, bool):
        raise ValueError("mtp_share_kv_cache must be a boolean")
    if roles is None:
        roles = ("full",) + ("shared",) * (depth - 1) if legacy else ("full",) * depth
    if not isinstance(roles, (tuple, list)) or len(roles) != depth:
        raise ValueError("mtp_dsa_indexer_types must have one entry per logical step")
    roles = tuple(str(role).strip().lower() for role in roles)
    if roles[0] != "full" or set(roles) - {"full", "shared"}:
        raise ValueError("mtp_dsa_indexer_types must start with 'full' and contain only 'full'/'shared'")
    if share_kv and not legacy and (not tied or "shared" not in roles):
        raise ValueError("mtp_share_kv_cache requires mtp_share_parameters and a Shared step")

    # DSA numbers layers within this stack. The model retains its original trunk
    # depth and decides how the decoder maps prediction steps to checkpoint keys.
    if is_dataclass(config):
        attention = SimpleNamespace(**{field.name: getattr(config, field.name) for field in fields(config)})
    else:
        attention = copy(config)
    attention.num_hidden_layers = depth
    attention.dsa_indexer_types = roles
    attention.dsa_index_share_kv = share_kv
    attention.dsa_index_share_sparse_only = legacy
    if legacy:
        attention.dsa_index_share_loss = "leader"
    starts = tuple(i for i, role in enumerate(roles) if role == "full") if "shared" in roles else ()
    return build_mtp(
        depth, layer_factory=lambda step: layer_factory(step, attention),
        mtp_share_parameters=tied, state_starts=starts,
    )
