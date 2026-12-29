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
"""Resolve the worker's CPU and host allocation policies before either is used."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import lru_cache
from typing import NamedTuple


CPU_MODES = ("exclusive", "node", "socket", "core-complex", "manual")
_CPU_OPTIONS = {f"cpu:{mode}": mode for mode in CPU_MODES}
REPAIR_MODES = ("repair", "repair_active", "repair_numa", "repair_l3")


class AffinityConfig(NamedTuple):
    """Independent policies requested by a worker, prior to topology checks."""

    cpu_mode: str | None
    memory_local: bool


@lru_cache(maxsize=16)
def _parse_features(value: str) -> AffinityConfig:
    """Cache by raw value so early allocations and external PID checks stay independent."""
    if not value.strip():
        return AffinityConfig(None, False)
    features = {item.strip() for item in value.split(",")}
    if "cpu" in features:
        features.remove("cpu")
        features.add("cpu:exclusive")
    cpus = features & _CPU_OPTIONS.keys()
    invalid = features - {"memory"} - cpus
    if invalid:
        raise ValueError(f"Invalid HP_AFFINITY_CONF entries {sorted(invalid)!r}. "
                         f"Choose cpu or cpu:<{', '.join(CPU_MODES)}>, optionally combined with memory.")
    if len(cpus) > 1:
        raise ValueError("Conflicting HP_AFFINITY_CONF scopes: choose one CPU policy")
    cpu = _CPU_OPTIONS[cpus.pop()] if cpus else None
    return AffinityConfig(cpu, "memory" in features)


@lru_cache(maxsize=2)
def _warn_removed_mode(mode: str) -> None:
    logging.getLogger(__name__).warning(
        "CPU placement mode %s has been removed. Skipping CPU binding. "
        "Use CPU_AFFINITY_CONF=1 with HP_AFFINITY_CONF=cpu for native affinity repair.", mode
    )


def affinity_from_env(env: Mapping[str, str]) -> AffinityConfig:
    """Resolve both policies, falling back to legacy switches only when the new key is absent."""
    value = env.get("HP_AFFINITY_CONF")
    if value is not None:
        return _parse_features(value)
    mode = env.get("HP_CPU_AFFINITY", env.get("HP_CPU_PLACEMENT"))
    if mode in ("auto", "a5"):
        _warn_removed_mode(mode)
    return AffinityConfig(mode if mode in REPAIR_MODES else None, env.get("HP_MEMORY_AFFINITY") == "local")
