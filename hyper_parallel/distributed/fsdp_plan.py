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
"""FSDP unit declarations and fixed-offset prefetch scheduling."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class FSDPUnitSpec:
    """One forward call boundary. Empty targets disable a link, None infers it."""

    fqn: str
    role: str
    scope: str = ""
    forward_prefetch: tuple[str, ...] | None = None
    backward_prefetch: tuple[str, ...] | None = None
    comm_fusion: bool = False


def _layer_key(unit):
    """Identify a layer even when checkpoint wrappers add path components."""
    clean = unit.fqn.replace("._checkpoint_wrapped_module", "")
    return unit.scope, clean[len(unit.scope) + 1:].split(".", 1)[0]


def _base_width(units: Sequence[FSDPUnitSpec]) -> int:
    """Use the widest ordinary layer, excluding optional Engram and PLE calls."""
    widths = Counter(
        _layer_key(unit) for unit in units
        if unit.fqn.startswith(unit.scope + ".") and unit.role not in ("engram", "engram_embed", "engram_wkv")
    )
    return max(widths.values(), default=1)


def _queue_links(units, offset, direction):
    """Seed the queue once, then issue at most one new request per call."""
    names = [unit.fqn for unit in units]
    links = {}
    for index, unit in enumerate(units):
        targets = getattr(unit, direction)
        if not offset:
            targets = ()
        elif targets is None:
            target = index + offset
            if index == 0 and unit.role in ("embedding", "head"):
                targets = tuple(names[1:target + 1])
            else:
                targets = tuple(names[target:target + 1])
        links[unit.fqn] = targets
    return links


def prefetch_links(
    plan: Sequence[FSDPUnitSpec], forward_depth: int, backward_depth: int,
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Walk each execution stack in both directions with a fixed wrapper offset."""
    queues = defaultdict(list)
    for unit in plan:
        queues[unit.scope].append(unit)
    links = {}
    for units in queues.values():
        width = _base_width(units)
        forward = _queue_links(units, width * forward_depth, "forward_prefetch")
        backward = _queue_links(units[::-1], width * backward_depth, "backward_prefetch")
        links.update({name: (targets, backward[name]) for name, targets in forward.items()})
    return links
