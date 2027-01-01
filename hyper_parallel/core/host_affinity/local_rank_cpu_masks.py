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
"""Exchange immutable CPU snapshots among siblings in a torchrun attempt."""

import itertools
import json
import os
import time
from pathlib import Path

_GENERATIONS = itertools.count()


def peer_masks(env, mask, phase: str) -> list[frozenset[int]] | None:
    """Use torchrun's per-attempt local log directory before any distributed collective.

    Launchers without that layout use the planner's static device partition.
    A missing participant in a recognized launch must not cause a partial guess.
    """
    size = int(env.get("LOCAL_WORLD_SIZE", "1"))
    rank = int(env.get("LOCAL_RANK", "0"))
    error_file = env.get("TORCHELASTIC_ERROR_FILE")
    if not error_file or size <= 1:
        return None
    directory = Path(error_file).parent
    if directory.name != str(rank) or not directory.parent.name.startswith("attempt_"):
        return None
    if not 0 <= rank < size <= 1024:
        raise ValueError("Invalid local worker layout")
    name = f"hp-cpu-{phase}-{next(_GENERATIONS)}.json"
    path = directory / name
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump([os.getpid(), sorted(mask)], stream)
    temp.replace(path)
    result = []
    deadline = time.monotonic() + 30
    for index in range(size):
        peer = directory.parent / str(index) / name
        while not peer.is_file():
            if time.monotonic() >= deadline:
                raise ValueError(f"Timed out waiting for CPU snapshot from local rank {index}")
            time.sleep(0.02)
        pid, cpus = json.loads(peer.read_text(encoding="utf-8"))
        if not isinstance(pid, int) or not Path(f"/proc/{pid}").exists() or not cpus:
            raise ValueError(f"Missing CPU budget for local rank {index}")
        result.append(frozenset(cpus))
    return result
