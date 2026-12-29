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
"""Identify and sample Linux threads in a single training worker."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    """Thread identity, including kernel start time to detect TID reuse."""

    pid: int
    tid: int
    start: int
    name: str

    @property
    def path(self) -> Path:
        """Return the task path under the owning process."""
        return Path(f"/proc/{self.pid}/task/{self.tid}")

    @classmethod
    def read(cls, pid: int, tid: int) -> "Task":
        """Read comm and field 22 even when comm contains parentheses."""
        stat = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
        comm, fields = stat.rsplit(")", 1)
        return cls(pid, tid, int(fields.split()[19]), comm.split("(", 1)[1])

    def sample(self) -> tuple[int, int]:
        """Return cumulative execution and run queue wait times in nanoseconds."""
        run, wait, *_ = (self.path / "schedstat").read_text().split()
        return int(run), int(wait)


def is_collector(name: str) -> bool:
    """Identify profiler threads that must retain their own affinity."""
    return name.startswith("MSVP_") or name in ("prof_sample", "DynMonitorProc")


def worker_tasks(pid: int) -> set[Task]:
    """Read live threads, tolerating exits during enumeration."""
    tasks = set()
    for tid in os.listdir(f"/proc/{pid}/task"):
        try:
            tasks.add(Task.read(pid, int(tid)))
        except (ProcessLookupError, FileNotFoundError):
            continue
    return tasks
