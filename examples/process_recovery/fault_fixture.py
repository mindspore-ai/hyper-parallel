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
"""One deliberately impossible allocation, scoped to this B77 rank only."""
import errno
import mmap
import os
from pathlib import Path
import resource

import torch

from fault_policy import publish


def inject(rank: int, step: int, loss: float) -> float:
    """Exercise real allocator errors without consuming the host's available RAM."""
    target = int(os.getenv("HP_FAULT_RANK", "0"))
    trigger = int(os.getenv("HP_FAULT_STEP", "2"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if not 0 <= target < world or trigger < 1:
        raise ValueError("Invalid injection rank or step")
    if rank != target or step != trigger:
        return loss
    root = Path(os.environ["RUN"])
    mode = (root / "scenario").read_text(encoding="utf-8").strip()
    if mode not in ("nan", "host_oom", "npu_oom"):
        return loss
    publish(root / "injection.json", dict(pid=os.getpid(), rank=rank, step=step, scenario=mode, loss=float(loss)))
    if mode == "nan":
        return float("nan")
    if mode == "host_oom":
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        current = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        limit = current + 256 * 1024 ** 2
        if soft != resource.RLIM_INFINITY:
            limit = min(limit, soft)
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
            with mmap.mmap(-1, 1024 ** 3) as mapping:
                mapping.tell()
        except OSError as exc:
            if exc.errno != errno.ENOMEM:
                raise
            raise MemoryError(f"Host mmap 1 GiB failed at RLIMIT_AS={limit}, VmSize={current}: {exc}") from exc
        finally:
            resource.setrlimit(resource.RLIMIT_AS, (soft, hard))
    else:
        size = torch.npu.get_device_properties(torch.npu.current_device()).total_memory
        torch.empty(size + 1024 ** 3, dtype=torch.uint8, device="npu")
    raise AssertionError("Allocation unexpectedly succeeded")
