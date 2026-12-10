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
"""Bridge PyTorch's grouped and FQN-flattened optimizer checkpoint formats at load time."""

from typing import Any

import torch

from hyper_parallel.core.distributed_checkpoint.utils import set_element


def parameter_field(path: str, fqns: set[str]) -> tuple[str, str]:
    """Split an optimizer key at its registered parameter name."""
    parent, _, field = path.rpartition(".")
    while parent and parent not in fqns:
        parent, _, name = parent.rpartition(".")
        field = f"{name}.{field}"
    return parent, field


def nested_moments(flat_state: dict[str, Any], fqns: set[str]) -> dict[str, Any]:
    """Keep local moment tensors under their owning PyTorch parameter FQNs."""
    moments = {}
    for key, value in flat_state.items():
        if key.startswith("state."):
            fqn, field = parameter_field(key.removeprefix("state."), fqns)
            if fqn:
                set_element(moments, (fqn, *field.split(".")), value)
    return moments


def _same_options(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.dtype == right.dtype and left.device == right.device and torch.equal(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_options(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(_same_options(a, b) for a, b in zip(left, right))
    return left == right


def _indexed_group_options(saved_groups: list[dict], members: set[str]) -> tuple[dict, dict]:
    by_fqn, names = {}, {}
    for group in saved_groups:
        if "params" not in group:
            raise ValueError("Checkpoint optimizer group is missing its parameter FQNs")
        options = {key: value for key, value in group.items() if key not in ("params", "param_names")}
        params = group["params"]
        labels = group.get("param_names")
        if labels is not None and len(labels) != len(params):
            raise ValueError("Checkpoint optimizer param_names and params must have the same length")
        for index, fqn in enumerate(params):
            if fqn in members:
                if fqn in by_fqn:
                    raise ValueError(f"Optimizer parameter {fqn!r} belongs to multiple checkpoint groups")
                by_fqn[fqn] = options
                if labels is not None:
                    names[fqn] = labels[index]
    return by_fqn, names


def _flat_group_options(saved: dict, members: set[str]) -> tuple[dict, dict]:
    by_fqn, names = {}, {}
    for key, value in saved.items():
        if not key.startswith("param_groups."):
            continue
        fqn, field = parameter_field(key.removeprefix("param_groups."), members)
        if not fqn:
            continue
        options = by_fqn.setdefault(fqn, {})
        if field != "param_names":
            options[field] = value
        elif fqn in value:
            names[fqn] = fqn
        elif len(value) == 1:
            names[fqn] = value[0]
        else:
            raise ValueError(f"Cannot map flattened optimizer param_names to parameter {fqn!r}")
    return by_fqn, names


def project_optimizer_groups(saved: dict[str, Any], local_groups: list[dict]) -> dict[str, Any]:
    """Project persisted hyperparameters onto the optimizer's current FQN groups.

    Args:
        saved: The optimizer payload in the checkpoint's original PyTorch format.
        local_groups: Current groups with the registered model parameter FQNs.

    Returns:
        An unflattened PyTorch optimizer state for the current local groups.

    Raises:
        ValueError: Membership is missing or ambiguous or a target group would combine different options.
    """
    members = {fqn for group in local_groups for fqn in group["params"]}
    if "param_groups" in saved:
        by_fqn, names = _indexed_group_options(saved["param_groups"], members)
        moments = saved["state"]
    else:
        by_fqn, names = _flat_group_options(saved, members)
        moments = nested_moments(saved, members)
    groups = []
    empty_groups = [group for group in saved.get("param_groups", ()) if not group["params"]]
    local_empty = sum(not group["params"] for group in local_groups)
    if local_empty and (local_empty != 1 or len(empty_groups) != 1):
        raise ValueError("Cannot identify an empty local optimizer group uniquely in the checkpoint")
    for group in local_groups:
        params = group["params"]
        if not params:
            continue
        required = group.keys() - {"params", "param_names"}
        for fqn in params:
            if fqn not in by_fqn or required - by_fqn[fqn].keys():
                raise ValueError(f"Checkpoint lacks required optimizer group fields for parameter {fqn!r}")
            if by_fqn[params[0]] is not by_fqn[fqn] and not _same_options(by_fqn[params[0]], by_fqn[fqn]):
                raise ValueError(f"Incompatible checkpoint optimizer groups for {params[0]!r} and {fqn!r}")
        restored = {**by_fqn[params[0]], "params": params}
        if "param_names" in group or any(fqn in names for fqn in params):
            if not all(fqn in names for fqn in params):
                raise ValueError("Checkpoint optimizer param_names are incomplete for the local parameter group")
            restored["param_names"] = [names[fqn] for fqn in params]
        groups.append(restored)
    if local_empty:
        # PyTorch maps nonempty groups by FQN and maps the unique empty group last.
        groups.append(empty_groups[0])
    return {"state": moments, "param_groups": groups}
