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
"""Plan whole-parameter initialization before writing materialized model state."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from math import prod, sqrt

import torch
from torch import nn

from hyper_parallel.components.checkpoint.load_groups import join_fqn, local_target_tensor
from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.components.modules.initialization import InitializationRule
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import infer_slice_area_by_layout
from hyper_parallel.models.external_state import get_model_external_state


@dataclass(frozen=True)
class InitializationPolicy:
    """Opt in to a complete initialization policy in the final logical namespace.

    Attributes:
        weight_std: Optional standard deviation for linear and embedding weights.
            Linear biases default to zero. Convolutions retain fan-in scaling.
        source_rules: Semantics extracted from the original model before replacement.
        overrides: Explicit model exceptions, including rules for bare parameters
            and persistent buffers. These take precedence over source rules.
    """

    weight_std: float | None = None
    source_rules: Mapping[str, InitializationRule] = field(default_factory=dict)
    overrides: Mapping[str, InitializationRule] = field(default_factory=dict)


@dataclass(frozen=True)
class InitializationDecision:
    """One decision per logical tensor, without retaining live parameter references."""

    names: tuple[str, ...]
    source: str
    rule: InitializationRule | None = None


def _persistent_state(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    yield from model.named_parameters(remove_duplicate=False)
    for prefix, owner in model.named_modules(remove_duplicate=False):
        for name, value in owner.named_buffers(recurse=False, remove_duplicate=False):
            if name not in owner._non_persistent_buffers_set:  # pylint: disable=protected-access
                yield join_fqn(prefix, name), value


def _leaf_rules(module: nn.Module, std: float | None) -> dict[str, InitializationRule]:
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        return {name: init_rules.ones() if name == "weight" else init_rules.zeros()
                for name in ("weight", "bias") if getattr(module, name, None) is not None}
    if isinstance(module, nn.Embedding) and std is not None:
        return {"weight": init_rules.normal(std=std)}
    if isinstance(module, nn.Linear) and std is not None:
        rules = {"weight": init_rules.normal(std=std)}
        if module.bias is not None:
            rules["bias"] = init_rules.zeros()
        return rules
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        bound = 1 / sqrt(prod(module.weight.shape[1:]))
        rule = init_rules.uniform(a=-bound, b=bound)
        return {"weight": rule, "bias": rule} if module.bias is not None else {"weight": rule}
    return {}


def _component_rules(module: nn.Module) -> Mapping[str, InitializationRule]:
    info = get_family_build_info(module)
    if info is not None and info.resolved.family.initialization is not None:
        return info.resolved.family.initialization(module)
    provider = getattr(module, "initialization_rules", None)
    return provider() if provider is not None else {}


def prepare_initialization(model: nn.Module, policy: InitializationPolicy) -> None:
    """Resolve declarations after replacement, before pipeline partitioning and FSDP.

    Args:
        model: Final family members with their logical names and global shapes.
        policy: Source policy for this build. Only rule metadata survives sharding.
    """
    if not isinstance(policy, InitializationPolicy):
        raise TypeError("An initialization provider must return InitializationPolicy")
    leaves, padding_rows, components = {}, {}, {}
    for prefix, module in model.named_modules(remove_duplicate=False):
        # Preserve the global index before sharding can rewrite the embedding's local padding_idx.
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            padding_rows[join_fqn(prefix, "weight")] = module.padding_idx
        for name, rule in _leaf_rules(module, policy.weight_std).items():
            leaves[join_fqn(prefix, name)] = rule
        for name, rule in _component_rules(module).items():
            path = join_fqn(prefix, name)
            if path in components and components[path] != rule:
                raise ValueError(f"Conflicting component initialization rules for {path}")
            components[path] = rule

    targets = {name for name, _ in _persistent_state(model)}
    candidates = {}
    levels = (("leaf", leaves), ("component", components),
              ("source", policy.source_rules), ("model", policy.overrides))
    for priority, (origin, declarations) in enumerate(levels):
        for path, rule in declarations.items():
            if path not in targets:
                raise ValueError(f"Unknown {origin} initialization target {path}")
            if not isinstance(rule, InitializationRule):
                raise TypeError(f"Invalid {origin} initialization rule for {path}")
            candidates[path] = (priority, origin, rule)
    model._hp_initialization_rules = candidates, padding_rows  # pylint: disable=protected-access


def uses_initialization_plan(model: nn.Module) -> bool:
    """Return whether this model explicitly chose the planned path."""
    return "_hp_initialization_rules" in vars(model)


def _select_rule(names, candidates) -> InitializationDecision:
    choices = [candidates[name] for name in names if name in candidates]
    if not choices:
        raise ValueError(f"No initialization rule for {names}")
    priority = max(level for level, _, _ in choices)
    selected = [(source, rule) for level, source, rule in choices if level == priority]
    source, rule = selected[0]
    if any(other != rule for _, other in selected):
        raise ValueError(f"Conflicting {source} initialization rules for aliases {names}")
    return InitializationDecision(names, source, rule)


def _validate_target(tensor: torch.Tensor, decision: InitializationDecision, padding_rows: dict) -> int | None:
    """Check the current layout and translate a global padding row to a local one."""
    name, rule = decision.names[0], decision.rule
    if isinstance(tensor, DTensor):
        layout = tensor.layout
        if layout is None or layout.is_partial() or layout.ragged_shard is not None:
            raise ValueError(f"Expected a rectangular non-partial DTensor for {name}")
        if isinstance(rule, init_rules.Custom) and not rule.supports_dtensor:
            raise ValueError(f"Custom initializer for {name} requires explicit DTensor support")
    if isinstance(rule, (init_rules.Normal, init_rules.Uniform)) and not tensor.is_floating_point():
        raise ValueError(f"Random initialization requires a floating-point tensor for {name}")
    rows = {padding_rows[key] for key in decision.names if key in padding_rows}
    if not rows:
        return None
    if len(rows) > 1:
        raise ValueError(f"Conflicting embedding padding rows for aliases {decision.names}")
    row = rows.pop()
    if not isinstance(row, int) or tensor.ndim != 2 or not 0 <= row < tensor.shape[0]:
        raise ValueError(f"Invalid embedding padding row for {name}")
    if not isinstance(tensor, DTensor):
        return row
    rank = layout.rank_list.index(layout.mesh.rank)
    start, end = infer_slice_area_by_layout(layout, rank, tensor.shape)[0]
    if end - start != tensor.to_local().shape[0]:
        raise ValueError(f"Inconsistent local embedding rows for {name}")
    return row - start if start <= row < end else None


def _apply_custom(tensor: torch.Tensor, rule: init_rules.Custom, name: str) -> None:
    """Guard the local storage bound by the plan, including flat parameter slices."""
    local = local_target_tensor(tensor)
    before = (local.data_ptr(), local.shape, local.stride(), local.dtype, local.device)
    # An initializer that only rebinds its Python argument silently leaves empty storage untouched.
    version = None if local.is_inference() else local._version  # pylint: disable=protected-access
    result = rule.fn(tensor)
    if result is not None and result is not tensor:
        raise ValueError(f"Custom initializer for {name} must return the original tensor or None")
    local = local_target_tensor(tensor)
    if before != (local.data_ptr(), local.shape, local.stride(), local.dtype, local.device):
        raise ValueError(f"Custom initializer for {name} changed target storage or layout")
    if version is not None and local.numel() and version == local._version:  # pylint: disable=protected-access
        raise ValueError(f"Custom initializer for {name} must write in place")


def _apply_rule(tensor: torch.Tensor, decision: InitializationDecision, padding_row: int | None) -> None:
    # Keep random draws on the DTensor dispatcher so it can account for global offsets.
    rule = decision.rule
    if isinstance(rule, init_rules.Constant):
        tensor.fill_(rule.value)
    elif isinstance(rule, init_rules.Normal):
        tensor.normal_(mean=rule.mean, std=rule.std)
    elif isinstance(rule, init_rules.Uniform):
        tensor.uniform_(rule.low, rule.high)
        if rule.take_log:
            local_target_tensor(tensor).log_()
    else:
        _apply_custom(tensor, rule, decision.names[0])
    if padding_row is not None:
        local_target_tensor(tensor)[padding_row].zero_()


def _bound_targets(model: nn.Module):
    """Group tied names, accepting disjoint flat slices but rejecting ambiguous views."""
    groups, spans = {}, []
    for name, tensor in _persistent_state(model):
        if id(tensor) not in groups:
            local = local_target_tensor(tensor)
            if local.is_meta or not local.is_contiguous():
                raise ValueError(f"Expected contiguous materialized storage for {name}")
            if local.numel():
                start = local.data_ptr()
                spans.append((str(local.device), start, start + local.numel() * local.element_size(), name))
            groups[id(tensor)] = (tensor, [])
        groups[id(tensor)][1].append(name)
    spans.sort()
    for previous, current in zip(spans, spans[1:]):
        if previous[0] == current[0] and previous[2] > current[1]:
            raise ValueError(f"Overlapping initialization targets {previous[3]} and {current[3]}")
    return groups.values()


@torch.no_grad()
def initialize_planned_state(model: nn.Module, *, missing: Mapping[str, str] | None = None) -> None:
    """Validate all local decisions before executing, rebinding after every materialization.

    Args:
        model: Model with prepared logical rules and final local parameter storage.
        missing: Exact missing-key actions for a checkpoint import. With no checkpoint
            all fresh, non-external state requires a rule.
    """
    candidates, padding_rows = vars(model)["_hp_initialization_rules"]
    external = get_model_external_state(model)
    protected = {id(p) for p in external.parameters.values()} if external is not None else set()
    plan = []
    for tensor, aliases in _bound_targets(model):
        names = tuple(aliases)
        padding_row = None
        if id(tensor) in protected:
            decision = InitializationDecision(names, "external")
        elif missing is not None and any(name not in missing for name in names):
            decision = InitializationDecision(names, "checkpoint")
        elif missing is not None and all(missing[name] == "preserve" for name in names):
            decision = InitializationDecision(names, "preserve")
        else:
            if missing is not None and any(missing[name] != "initialize" for name in names):
                raise ValueError(f"Conflicting missing-key actions for {names}")
            decision = _select_rule(names, candidates)
            padding_row = _validate_target(tensor, decision, padding_rows)
        plan.append((tensor, decision, padding_row))

    for tensor, decision, padding_row in plan:
        if decision.rule is not None:
            _apply_rule(tensor, decision, padding_row)
    model._hp_initialization_report = tuple(item for _, item, _ in plan)  # pylint: disable=protected-access
