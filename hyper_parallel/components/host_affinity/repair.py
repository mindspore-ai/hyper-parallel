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
"""Keep worker threads inside a rank, NUMA node or shared L3 domain."""

import logging
import os
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from weakref import WeakValueDictionary

from .config import affinity_from_env
from .tasks import Task, is_collector, worker_tasks
from .topology import discover_nodes, ranked_l3_domains

_LOG = logging.getLogger(__name__)
_GONE = (FileNotFoundError, ProcessLookupError)
_MIN_CPU_PERCENT = 1
# A pool initializer can run after the main and ACL masks have diverged.
_LOCAL_L3 = WeakValueDictionary()
# Pool initializers may run concurrently, including without a Trainer.
_L3_LOCK = threading.RLock()
_POOL_MASKS: dict[tuple[int, int], set[int]] = {}


class NativeCpuAffinityRepair:
    """Audit one training worker after TorchNPU establishes the initial binding."""

    def __init__(self, pid: int, *, active_only: bool = False, numa: bool = False, l3: bool = False) -> None:
        if pid <= 0 or Path(f"/proc/{pid}").stat().st_uid != os.geteuid():
            raise ValueError("Expected a worker PID owned by the current user")
        self.pid = pid
        self._main = Task.read(pid, pid)
        self.domain: frozenset[int] = frozenset()
        self._changed: dict[int, tuple[Task, set[int], set[int]]] = {}
        if numa and l3:
            raise ValueError("Choose only one of NUMA or L3 repair")
        self._l3 = l3
        self._groups: tuple[frozenset[int], ...] = ()
        self._slices: tuple[frozenset[int], ...] = ()
        self._native: frozenset[int] = frozenset()
        self._numa = numa or l3
        self._active_only = active_only or self._numa
        self._samples: dict[Task, tuple[int, int]] = {}
        self._tick = 0
        self._closed = False

    @staticmethod
    def supported(conf: str) -> bool:
        """Only coarse binding gives the main thread the entire rank mask."""
        return conf.partition(",")[0] == "1"

    def inspect_domain(self) -> frozenset[int]:
        """Preview the preferred domain for the native rank without changing state."""
        return self.domain or self._domains_for(self._native_mask())[0]

    def inspect_ranges(self) -> tuple[frozenset[int], ...]:
        """Preview all rank slices used for balancing, or the single preferred domain."""
        if self.domain:
            return self._slices or (self.domain,)
        native = self._native_mask()
        groups = self._domains_for(native)
        return self._rank_slices(groups, native) or groups[:1]

    @staticmethod
    def _rank_slices(groups: tuple[frozenset[int], ...], native: frozenset[int]) -> tuple[frozenset[int], ...]:
        slices = tuple(group & native for group in groups if not group.isdisjoint(native))
        return slices if len(slices) > 1 else ()

    def _native_mask(self) -> frozenset[int]:
        main = frozenset(os.sched_getaffinity(self.pid))
        if len(main) == os.cpu_count():
            return frozenset()
        for task in worker_tasks(self.pid):
            if task.name.startswith("acl_thread"):
                try:
                    if os.sched_getaffinity(task.tid) == main:
                        return main
                except _GONE:
                    continue
        return frozenset()

    def _domains_for(self, main: frozenset[int]) -> tuple[frozenset[int], ...]:
        if not main or not self._numa:
            return (main,)
        try:
            nodes = discover_nodes()
        except (OSError, ValueError) as error:
            if self._tick <= 1:
                _LOG.warning("Cannot determine local NUMA node: %s", error)
            return (frozenset(),)
        node = next((cpus for cpus in nodes.values() if main <= cpus), frozenset())
        if not node or not self._l3:
            return (node,)
        try:
            return ranked_l3_domains(node, main)
        except (OSError, ValueError) as error:
            _LOG.warning("Falling back to NUMA repair for PID %d: %s", self.pid, error)
            return (node,)

    def _initialize(self) -> None:
        self._native = self._native_mask()
        self._groups = self._domains_for(self._native)
        self.domain = self._groups[0]
        self._slices = self._rank_slices(self._groups, self._native)

    def _account(self, mask: set[int], loads: Counter) -> None:
        for part in self._slices:
            if mask <= part:
                loads[part] += 1
                break

    def _loads(self, pending: set[int] | None = None) -> Counter:
        """Count live assignments, excluding exited threads and superseded masks."""
        loads = Counter()
        if not self._slices:
            return loads
        assigned = {tid: mask for tid, (_, _, mask) in self._changed.items()}
        if self.pid == os.getpid():
            for (pid, tid), mask in _POOL_MASKS.items():
                if pid == self.pid:
                    assigned.setdefault(tid, mask)
        for tid, mask in assigned.items():
            try:
                if os.sched_getaffinity(tid) == mask:
                    self._account(mask, loads)
                    # Already inside a single L3 group. Avoid a second affinity syscall.
                    if pending is not None:
                        pending.discard(tid)
                    continue
            except _GONE:
                pass
            _POOL_MASKS.pop((self.pid, tid), None)
        return loads

    def _target(self, current: set[int], loads: Counter) -> set[int]:
        """Distribute flexible threads across the rank's L3 slices without widening masks."""
        if len(self._groups) == 1:
            return current.intersection(self.domain)
        if any(current <= group for group in self._groups):
            return current
        candidates = [part for part in self._slices if not current.isdisjoint(part)]
        if candidates:
            # Prefer unused capacity, then retain more CPUs. Native ordering breaks ties.
            part = min(candidates, key=lambda item: (loads[item] / len(item), -len(current & item)))
            return current.intersection(part)
        return max((current.intersection(group) for group in self._groups), key=len)

    def _active(self, task: Task, samples: dict[Task, tuple[int, int]]) -> bool:
        """Measure CPU use over consecutive observations, regardless of thread name."""
        try:
            run, _ = task.sample()
        except (OSError, ValueError):
            # Missing schedstat must not disable the entire worker's protection.
            if self._numa or not task.path.exists():
                return False
            _LOG.warning("CPU time unavailable for TID %d, applying mask-only repair", task.tid)
            return True
        now = time.monotonic_ns()
        samples[task] = (now, run)
        previous = self._samples.get(task)
        if previous is None:
            return False
        elapsed = now - previous[0]
        return elapsed > 0 and 100 * (run - previous[1]) >= _MIN_CPU_PERCENT * elapsed

    def _repair(self, tid: int, samples: dict[Task, tuple[int, int]], loads: Counter) -> bool:
        current = os.sched_getaffinity(tid)
        saved = self._changed.get(tid)
        if saved and current != saved[2]:
            # A later binding supersedes the one owned by this controller.
            del self._changed[tid]
        if current <= self.domain:
            return False
        target = self._target(current, loads)
        if not target or target == current:
            return False
        # Only candidates for a write need /proc identity checks on the steady-state path.
        task = Task.read(self.pid, tid)
        if is_collector(task.name) or (self._active_only and not self._active(task, samples)):
            return False
        if os.sched_getaffinity(tid) != current or Task.read(self.pid, tid) != task:
            return False
        os.sched_setaffinity(tid, target)
        self._changed[tid] = (task, current, target)
        if os.sched_getaffinity(tid) != target:
            raise RuntimeError(f"Native affinity repair readback failed for TID {tid}")
        self._account(target, loads)
        return True

    def step(self) -> None:
        """Check for escaped and newly created threads. Stop on an unexpected OS error."""
        if self._closed:
            return
        try:
            with _L3_LOCK if self._l3 and self.pid == os.getpid() else nullcontext():
                self._audit()
        except _GONE:
            self.close()
            raise
        except (OSError, RuntimeError, ValueError, IndexError) as error:
            _LOG.warning("Disabling CPU affinity repair for PID %d: %s", self.pid, error)
            self.close()

    def _audit(self) -> None:
        start = time.monotonic_ns()
        if Task.read(self.pid, self.pid).start != self._main.start:
            raise ProcessLookupError(f"Training worker {self.pid} exited or changed identity")
        self._tick += 1
        if not self.domain:
            self._initialize()
            if not self.domain:
                if self._tick in (1, 3):
                    _LOG.warning("Waiting for a verified CPU affinity domain for PID %d", self.pid)
                return
            if self._l3 and self.pid == os.getpid():
                _LOCAL_L3[self.pid] = self
            _LOG.info("CPU repair pid=%d native=%s preferred=%s rank_slices=%s", self.pid,
                      sorted(self._native), sorted(self.domain), [sorted(part) for part in self._slices])
        tids = {int(tid) for tid in os.listdir(f"/proc/{self.pid}/task")}
        for tid in self._changed.keys() - tids:
            del self._changed[tid]
        samples = {}
        moved = 0
        loads = self._loads(tids)
        pending = sorted(tids, key=lambda tid: (tid != self.pid, tid)) if self._slices else tids
        for tid in pending:
            try:
                moved += self._repair(tid, samples, loads)
            except _GONE:
                continue
        self._samples = samples
        if moved or self._tick in (1, 3, 12):
            _LOG.info("CPU affinity repair pid=%d tick=%d moved=%d cost_ns=%d",
                      self.pid, self._tick, moved, time.monotonic_ns() - start)

    def close(self) -> None:
        """Restore only live threads that still have the mask we applied."""
        self._closed = True
        if _LOCAL_L3.get(self.pid) is self:
            del _LOCAL_L3[self.pid]
        for task, before, applied in self._changed.values():
            try:
                if Task.read(task.pid, task.tid) == task and os.sched_getaffinity(task.tid) == applied:
                    os.sched_setaffinity(task.tid, before)
            except _GONE:
                continue
            except OSError:
                _LOG.exception("Could not restore native affinity for TID %d", task.tid)
        self._changed.clear()
        self._samples.clear()


def bind_worker_thread() -> bool:
    """Narrow this user worker thread to the configured CPU domain on entry.

    Call after device initialization, including as a thread pool initializer.
    The mask persists for this thread. Existing narrower or disjoint masks
    and the process leader are left untouched.

    Returns:
        True if the mask is within one verified repair domain.
    """
    pid = os.getpid()
    if threading.get_native_id() == pid or not NativeCpuAffinityRepair.supported(os.getenv("CPU_AFFINITY_CONF", "")):
        return False
    try:
        mode = affinity_from_env(os.environ).cpu_mode
        with _L3_LOCK if mode == "repair_l3" else nullcontext():
            controller = _LOCAL_L3.get(pid) if mode == "repair_l3" else None
            if controller is None:
                controller = NativeCpuAffinityRepair(pid, numa=mode == "repair_numa", l3=mode == "repair_l3")
                controller._initialize()
            current = os.sched_getaffinity(0)
            target = controller._target(current, controller._loads())
            if not target:
                return False
            if target != current:
                os.sched_setaffinity(0, target)
                if controller._slices:
                    _POOL_MASKS[pid, threading.get_native_id()] = target
            return os.sched_getaffinity(0) == target
    except OSError as error:
        _LOG.warning("Skipping worker thread binding: %s", error)
        return False
