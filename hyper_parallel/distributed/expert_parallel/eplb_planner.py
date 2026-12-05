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
"""Deterministic, fixed-slot expert relocation following MindFormers' greedy placement."""

from numbers import Integral

import numpy as np


def validate_relocation_options(initial_iteration: int, frequency: int) -> None:
    """Validate the first optimizer step and the relocation cadence.

    Args:
        initial_iteration: First completed optimizer step eligible for relocation.
        frequency: Number of optimizer steps between relocation attempts.
    """
    for name, value in (("expert_relocation_initial_iteration", initial_iteration),
                        ("expert_relocation_freq", frequency)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def expert_relocation_greedy(load: np.ndarray, ep_size: int) -> np.ndarray:
    """Assign each logical expert once to the least-loaded rank with an available home slot.

    Args:
        load: Nonnegative finite load vector in logical expert order.
        ep_size: Number of ranks; must divide the expert count.

    Returns:
        Logical expert IDs in new physical-slot order. Expert and rank order
        resolve ties; each rank retains exactly E/EP slots.
    """
    load = np.asarray(load, dtype=np.float64)
    if (load.ndim != 1 or not load.size or not np.isfinite(load).all() or np.any(load < 0)):
        raise ValueError("expert load must be a nonempty, nonnegative finite vector")
    if isinstance(ep_size, bool) or not isinstance(ep_size, Integral) or ep_size <= 0 or load.size % ep_size:
        raise ValueError("EP size must be positive and divide the expert count")
    local = load.size // ep_size
    rank_load = np.zeros(ep_size, dtype=np.float64)
    assigned = [[] for _ in range(ep_size)]
    for expert in np.argsort(-load, kind="stable"):
        available = [rank for rank in range(ep_size) if len(assigned[rank]) < local]
        destination = min(available, key=lambda rank: rank_load[rank])
        assigned[destination].append(int(expert))
        rank_load[destination] += load[expert]
    return np.array([expert for rank in assigned for expert in sorted(rank)], dtype=np.int64)
