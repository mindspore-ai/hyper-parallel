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
"""Pre-sharding parameter freezing by FQN glob or adapter-declared modality groups."""

from __future__ import annotations

import fnmatch
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from torch import nn

from hyper_parallel.models.registry import resolve_model_adapter

logger = logging.getLogger(__name__)


def _matches_exact_or_child(name: str, prefixes: Sequence[str]) -> bool:
    """Return True when ``name`` equals a prefix or lies strictly beneath it."""
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes)


def _apply_glob_freezing(model: nn.Module, patterns: list[str]) -> None:
    """Freeze modules matching any ``fnmatch`` glob pattern."""
    if not patterns:
        return
    matched: list[str] = []
    frozen_tensors = 0
    frozen_numel = 0
    for name, module in model.named_modules():
        if not name or not any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            continue
        matched.append(name)
        for parameter in module.parameters(recurse=True):
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen_tensors += 1
                frozen_numel += parameter.numel()
    if not matched:
        raise ValueError(
            f"freeze_config={patterns!r} matched no parameter in the model; the names are "
            "matched with fnmatch against each module's fully qualified name "
            "(e.g. 'model.vision_tower*')"
        )
    logger.info(
        "Froze %d parameter tensors (%.1fM elements) under %d module(s) matching %s",
        frozen_tensors,
        frozen_numel / 1e6,
        len(matched),
        patterns,
    )


def _apply_group_freezing(
    model: nn.Module,
    freeze_map: Mapping[str, Any],
    *,
    freeze_groups_override: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Freeze logical modality groups declared by ``ModelAdapterSpec.freeze_groups``."""
    if not freeze_map:
        return
    for key, value in freeze_map.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"freeze_config group names must be non-empty strings, got {key!r}")
        if not isinstance(value, bool):
            raise TypeError(
                f"freeze_config[{key!r}] must be a bool, got {type(value).__name__}"
            )

    if freeze_groups_override is not None:
        declared_groups = freeze_groups_override
    else:
        adapter_spec = resolve_model_adapter(model)
        provider = getattr(adapter_spec, "freeze_groups", None)
        if provider is None:
            raise ValueError(
                "boolean mapping freeze_config requires ModelAdapterSpec.freeze_groups on the model adapter"
            )
        if not callable(provider):
            raise TypeError("ModelAdapterSpec.freeze_groups must be callable")
        declared_groups = provider(model)

    if not isinstance(declared_groups, Mapping):
        raise TypeError("ModelAdapterSpec.freeze_groups must return a mapping of group names to module prefixes")

    unknown = sorted(set(freeze_map) - set(declared_groups))
    if unknown:
        raise ValueError(
            f"unknown freeze_config group(s) {unknown}; available groups={sorted(declared_groups)}"
        )

    module_by_fqn = dict(model.named_modules())
    frozen_groups: list[str] = []
    trainable_groups: list[str] = []
    for group_name, should_freeze in freeze_map.items():
        prefixes = tuple(declared_groups[group_name])
        if not prefixes:
            raise ValueError(f"freeze group {group_name!r} resolved to no modules in the model")
        missing = [prefix for prefix in prefixes if prefix not in module_by_fqn]
        if missing:
            raise ValueError(
                f"freeze group {group_name!r} declared unknown module prefix(es): {missing}"
            )
        if not should_freeze:
            trainable_groups.append(group_name)
            continue
        frozen_groups.append(group_name)
        group_tensors = 0
        group_numel = 0
        for name, module in model.named_modules():
            if not name or not _matches_exact_or_child(name, prefixes):
                continue
            for parameter in module.parameters(recurse=False):
                if parameter.requires_grad:
                    parameter.requires_grad = False
                    group_tensors += 1
                    group_numel += parameter.numel()
        logger.info(
            "Froze modality group %r (%d tensors, %.2fM params) under prefixes %s",
            group_name,
            group_tensors,
            group_numel / 1e6,
            list(prefixes),
        )

    all_params = list(model.parameters())
    if all_params and not any(param.requires_grad for param in all_params):
        raise ValueError(
            f"freeze_config={dict(freeze_map)!r} froze every parameter in the model; "
            "at least one modality group must remain trainable"
        )
    trainable_numel = sum(param.numel() for param in all_params if param.requires_grad)
    logger.info(
        "Modality freeze summary: frozen_groups=%s trainable_groups=%s trainable_params=%.2fM",
        frozen_groups,
        trainable_groups,
        trainable_numel / 1e6,
    )


def apply_parameter_freezing(
    model: nn.Module,
    freeze_config: Any,
    *,
    freeze_groups_override: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Freeze model parameters via FQN globs or logical modality boolean mappings.

    Runs after module replacement and before sharding/FSDP derivation so frozen
    parameters stay excluded from FSDP gradient reduction and optimizer state.

    Args:
        model: Constructed model tree.
        freeze_config: Either a single ``fnmatch`` glob string, a sequence of glob
            strings, or a ``Mapping[str, bool]`` keyed by logical groups from
            ``ModelAdapterSpec.freeze_groups`` (e.g.
            ``{"vision": True, "projector": False, "language": True}``).
        freeze_groups_override: Optional explicit group-to-prefix mapping used by
            direct callers or unit tests without adapter registration.

    Raises:
        TypeError: If ``freeze_config`` has an unsupported type or non-bool group flags.
        ValueError: If a pattern matches nothing, a group name is unknown, or every
            parameter in the model ends up frozen.
    """
    if freeze_config is None:
        return
    if isinstance(freeze_config, Mapping):
        _apply_group_freezing(model, freeze_config, freeze_groups_override=freeze_groups_override)
        return
    if isinstance(freeze_config, str):
        _apply_glob_freezing(model, [freeze_config])
        return
    if isinstance(freeze_config, Sequence) and not isinstance(freeze_config, bytes):
        patterns = list(freeze_config)
        if not all(isinstance(item, str) for item in patterns):
            raise TypeError("freeze_config sequence entries must be glob strings")
        _apply_glob_freezing(model, patterns)
        return
    raise TypeError(
        "freeze_config must be a glob string, a sequence of glob strings, or a bool mapping; "
        f"got {type(freeze_config).__name__}"
    )


__all__ = ["apply_parameter_freezing"]
