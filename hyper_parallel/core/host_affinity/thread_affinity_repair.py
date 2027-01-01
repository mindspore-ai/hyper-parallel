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

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from weakref import WeakValueDictionary

from .host_affinity_configuration import CPU_MODES, affinity_from_env
from .manual_cpu_affinity import ManualConfig, Rule, builtin
from .local_rank_cpu_masks import peer_masks
from .rank_cpu_affinity_planner import AffinityPlan, rank_partition
from .linux_worker_threads import Task, is_collector, worker_tasks
from .cpu_numa_topology import discover_nodes, parse_cpus, ranked_l3_domains

_LOG = logging.getLogger(__name__)
_GONE = (FileNotFoundError, ProcessLookupError)
_MIN_CPU_PERCENT = 1
# A pool initializer can run after the main and ACL masks have diverged.
_LOCAL_REPAIR = WeakValueDictionary()
# Pool initializers may run concurrently, including without a Trainer.
_L3_LOCK = threading.RLock()
_POOL_MASKS: dict[tuple[int, int], set[int]] = {}


class NativeCpuAffinityRepair:
    """Repair a worker using either a planned CPU budget or observed TorchNPU affinity."""

    def __init__(self, pid: int, *, active_only: bool = False, numa: bool = False, l3: bool = False) -> None:
        """Track one worker and preserve its existing thread masks for cleanup."""
        if pid <= 0 or Path(f"/proc/{pid}").stat().st_uid != os.geteuid():
            raise ValueError("Expected a worker PID owned by the current user")
        self.pid = pid
        self._main = Task.read(pid, pid)
        self.plan: AffinityPlan | None = None
        self._initial: dict[int, tuple[Task, set[int], set[int]]] = {}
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
        self._rank = int(os.environ.get("LOCAL_RANK", "0")) if pid == os.getpid() else 0
        self._manual: ManualConfig | None = None
        self._rules: dict[str, Rule] = {}
        self._registered: dict[Task, str] = {}
        self._conflicts: set[Task] = set()
        self._superseded: set[Task] = set()
        self._role_loads = Counter()
        self._capacities = {}
        self._budget: frozenset[int] | None = None

    def configure_manual(self, config: ManualConfig, budget: frozenset[int]) -> None:
        """Resolve all relative rules before writing the first CPU mask."""
        self._rank = config.rank
        self._rules = config.resolve(config.rank, budget)
        self._manual = config
        self._l3 = any(rule.spread for rule in self._rules.values())
        self._active_only = False
        _LOG.info("Manual CPU rank=%d budget=%s roles=%s", config.rank, sorted(budget), self._rules)

    @staticmethod
    def _manual_budget(manual, native, masks):
        """Validate every supplied rank against the corresponding native CPU range."""
        for index, mask in enumerate(masks or [native]):
            rank = index if masks else manual.rank
            subset = manual.budgets.get(rank, mask)
            if not subset <= mask:
                raise ValueError(f"Rank {rank} exceeds its native CPU budget")
            manual.resolve(rank, subset)
        if masks and not manual.budgets:
            used = set()
            for mask in masks:
                if mask & used:
                    raise ValueError("Overlapping native masks require explicit rank_cpus")
                used.update(mask)
        return manual.budgets.get(manual.rank, native)

    def start_native(self, manual: ManualConfig | None = None) -> None:
        """Preflight sibling masks once, after the first TorchNPU step.

        Args:
            manual: Optional rank table or role rules.
        """
        if self.pid != os.getpid() or self._closed or self.pid in _LOCAL_REPAIR:
            raise ValueError("Native setup requires a fresh local worker")
        original = self._native_mask()
        native = original
        reserved = os.getenv("HP_CPU_AFFINITY_RESERVED")
        if reserved:
            native = native - parse_cpus(reserved)
        masks = peer_masks(os.environ, native, "native")
        config = affinity_from_env(os.environ)
        if not native:
            if manual or config.cpu_mode in CPU_MODES:
                raise ValueError("No verified TorchNPU rank CPU budget")
            return
        if manual:
            budget = self._manual_budget(manual, native, masks)
            self.configure_manual(manual, budget)
        else:
            budget = rank_partition(masks, self._rank)[0] if masks else native
        if config.cpu_mode in CPU_MODES:
            self._active_only = False
        self._budget = budget
        self._initialize()
        if not self.domain:
            raise ValueError("Rank CPUs must belong to one NUMA node")
        if original != budget:
            self._bind_worker()
        else:
            _LOCAL_REPAIR[self.pid] = self
        _LOG.info("Verified native rank=%d CPUs=%s groups=%s", self._rank, sorted(budget), self._groups)

    def apply_plan(self, plan: AffinityPlan) -> None:
        """Bind the main thread before device setup. Later audits reuse the full rank budget.

        Args:
            plan: Verified CPU assignment for this worker.
        """
        if self.pid != os.getpid() or self.domain or self._closed or self.pid in _LOCAL_REPAIR:
            raise ValueError("Initial CPU assignment requires a fresh local worker")
        self.plan = plan
        self._active_only = False
        self._native = plan.cpus
        self._groups = plan.groups if self._l3 else (plan.cpus,)
        if self._manual and self._l3 and len(self._groups) == 1:
            try:
                self._groups = ranked_l3_domains(plan.cpus, plan.cpus)
            except (OSError, ValueError) as error:
                _LOG.warning("Using the rank pool for manual L3 rules: %s", error)
        self._slices = self._groups if len(self._groups) > 1 else ()
        self.domain = self._groups[0]
        self._bind_worker()
        _LOG.info("HP initial CPU affinity rank=%d device=%d node=%d cpus=%s groups=%s changed=%d",
                  plan.rank, plan.device, plan.node, sorted(plan.cpus),
                  [sorted(group) for group in self._groups], len(self._initial))

    def _bind_worker(self):
        try:
            self._bind_initial(self._main)
            for task in worker_tasks(self.pid):
                if task.tid != self.pid and not is_collector(task.name):
                    try:
                        self._bind_initial(task)
                    except _GONE:
                        continue
            _LOCAL_REPAIR[self.pid] = self
        except BaseException:
            self.close()
            raise

    def _bind_initial(self, task: Task) -> None:
        current = os.sched_getaffinity(task.tid)
        target = current.intersection(self._native)
        if task.tid == self.pid and target != self._native:
            raise ValueError("Worker CPU budget changed before initialization")
        if not target or target == current:
            return
        if Task.read(self.pid, task.tid) != task or current != os.sched_getaffinity(task.tid):
            if task.tid == self.pid:
                raise ValueError("Main thread changed during CPU initialization")
            return
        os.sched_setaffinity(task.tid, target)
        self._initial[task.tid] = (task, current, target)
        if os.sched_getaffinity(task.tid) != target:
            raise RuntimeError(f"Initial affinity readback failed for TID {task.tid}")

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
        if not node:
            return (frozenset(),)
        if not self._l3:
            return (main,)
        try:
            groups = ranked_l3_domains(node, main)
            return tuple(group & main for group in groups if group & main)
        except (OSError, ValueError) as error:
            _LOG.warning("Falling back to NUMA repair for PID %d: %s", self.pid, error)
            return (main,)

    def _initialize(self) -> None:
        self._native = self._budget or self._native_mask()
        if self.pid == os.getpid() and not self._budget:
            reserved = os.getenv("HP_CPU_AFFINITY_RESERVED")
            if reserved:
                self._native -= parse_cpus(reserved)
        self._groups = self._domains_for(self._native)
        self.domain = self._groups[0]
        self._slices = self._rank_slices(self._groups, self._native)

    def _account(self, mask: set[int], loads: Counter) -> None:
        for part in self._slices:
            if mask <= part:
                loads[part] += 1
                break

    def _refresh_roles(self) -> None:
        """Drop stale registrations before accounting for per-role capacity."""
        self._role_loads.clear()
        for task, role in list(self._registered.items()):
            try:
                if Task.read(self.pid, task.tid) == task and task.tid in self._changed:
                    mask = os.sched_getaffinity(task.tid)
                    if mask == self._changed[task.tid][2]:
                        for part in self._slices:
                            if mask <= part:
                                self._role_loads[role, part] += 1
                        continue
            except _GONE:
                pass
            del self._registered[task]

    def _loads(self, pending: set[int] | None = None) -> Counter:
        """Count live assignments, excluding exited threads and superseded masks."""
        loads = Counter()
        self._refresh_roles()
        if not self._slices:
            return loads
        assigned = {}
        for tid, (task, _, mask) in list(self._changed.items()):
            try:
                if Task.read(self.pid, tid) == task:
                    assigned[tid] = mask
                    continue
            except _GONE:
                pass
            del self._changed[tid]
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

    def _capacity(self, mask: frozenset[int]) -> int:
        """Count physical cores, not SMT siblings, once per candidate pool."""
        if mask not in self._capacities:
            seen = set()
            cores = 0
            for cpu in mask:
                if cpu in seen:
                    continue
                path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                if path.exists():
                    seen.update(parse_cpus(path.read_text(encoding="utf-8").strip()))
                cores += 1
            self._capacities[mask] = cores
        return self._capacities[mask]

    def _spread(self, allowed, role, loads):
        candidates = [part for part in self._groups if part & allowed]
        if not candidates:
            return set()

        def _score(part):
            available = self._capacity(part & allowed)
            return (self._role_loads[role, part] / available,
                    loads[part] / self._capacity(part), -available, min(part))

        part = min(candidates, key=_score)
        return set(part & allowed)

    def _manual_target(self, task, current, loads):
        registered = self._registered.get(task)
        role = builtin(task, self._rank)
        if registered or task in self._superseded:
            return current & self._native, None
        key = role or "name:" + task.name
        if key not in self._rules:
            if role or task.name.startswith("pt_autograd_"):
                return current & self._native, None
            key = "default"
        rule = self._rules.get(key)
        if rule is None:
            return current & self._native, None
        allowed = rule.cpus if role else current & rule.cpus
        if not allowed and task not in self._conflicts:
            self._conflicts.add(task)
            _LOG.warning("Preserving disjoint CPU mask for TID %d rule=%s", task.tid, key)
        if rule.spread:
            return self._spread(allowed, key, loads), key
        return set(allowed), None

    def _registration(self, role: str) -> tuple[Task, str, Rule | None]:
        if not isinstance(role, str) or not role or ":" in role or any(c.isspace() for c in role):
            raise ValueError("Expected a nonempty user thread role")
        task = Task.read(self.pid, threading.get_native_id())
        if builtin(task, self._rank) or is_collector(task.name):
            raise ValueError("Cannot register a managed runtime thread")
        key = "role:" + role
        rule = self._rules.get(key)
        if self._manual and rule is None:
            raise ValueError(f"No CPU rule for {key}")
        return task, key, rule

    def register(self, role: str) -> bool:
        """Explicit registration permits reselecting CPUs within the verified rank budget.

        Args:
            role: User role name without the YAML prefix.
        """
        task, key, rule = self._registration(role)
        loads = self._loads()
        if self._registered.get(task, "").startswith("role:"):
            if self._registered[task] != key:
                raise ValueError("Changing the role of a live thread is unsupported")
            return True
        allowed = rule.cpus if rule else self._native
        spread = rule.spread if rule else self._l3
        target = self._spread(allowed, key, loads) if spread else set(allowed)
        before = os.sched_getaffinity(0)
        if before != target:
            os.sched_setaffinity(0, target)
            if os.sched_getaffinity(0) != target:
                os.sched_setaffinity(0, before)
                raise RuntimeError("Registered thread affinity readback failed")
        saved = self._changed.get(task.tid)
        if saved and saved[0] == task and saved[2] == before:
            before = saved[1]
        self._changed[task.tid] = (task, before, target)
        self._registered[task] = key
        self._superseded.discard(task)
        return True

    def _target(self, current: set[int], loads: Counter) -> set[int]:
        """Distribute flexible threads across the rank's L3 slices without widening masks."""
        if len(self._groups) == 1:
            return current.intersection(self.domain)
        if any(current <= group for group in self._groups):
            return current
        candidates = [part for part in self._slices if not current.isdisjoint(part)]
        if candidates:
            # Prefer unused capacity, then retain more CPUs. Native ordering breaks ties.
            part = min(candidates, key=lambda item: (loads[item] / self._capacity(item), -len(current & item)))
            return current.intersection(part)
        return set()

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

    def _check_owner(self, tid: int, current: set[int]) -> None:
        saved = self._changed.get(tid)
        if saved and current != saved[2]:
            # A later binding supersedes both phases of this session.
            if self._manual:
                self._superseded.add(saved[0])
                _LOG.warning("Keeping only rank range repair after external rebinding of manual TID %d", tid)
            del self._changed[tid]
            self._initial.pop(tid, None)
        elif not saved and tid in self._initial and current != self._initial[tid][2]:
            del self._initial[tid]

    def _apply_target(self, task: Task, current: set[int], target: set[int], role: str | None, loads: Counter) -> bool:
        tid = task.tid
        os.sched_setaffinity(tid, target)
        self._changed[tid] = (task, current, target)
        if os.sched_getaffinity(tid) != target:
            raise RuntimeError(f"Native affinity repair readback failed for TID {tid}")
        self._account(target, loads)
        if role:
            self._registered[task] = role
            for part in self._slices:
                if target <= part:
                    self._role_loads[role, part] += 1
        return True

    def _repair(self, tid: int, samples: dict[Task, tuple[int, int]], loads: Counter) -> bool:
        current = os.sched_getaffinity(tid)
        self._check_owner(tid, current)
        role = None
        if self._manual:
            task = Task.read(self.pid, tid)
            if is_collector(task.name):
                return False
            target, role = self._manual_target(task, current, loads)
        else:
            if current <= self.domain:
                return False
            target = self._target(current, loads)
            if not target or target == current:
                return False
            task = Task.read(self.pid, tid)
        if not target or target == current:
            return False
        if is_collector(task.name) or (self._active_only and not self._active(task, samples)):
            return False
        if os.sched_getaffinity(tid) != current or Task.read(self.pid, tid) != task:
            return False
        return self._apply_target(task, current, target, role, loads)

    def step(self) -> None:
        """Check for escaped and newly created threads. Stop on an unexpected OS error."""
        if self._closed:
            return
        try:
            with _L3_LOCK if self.pid == os.getpid() else nullcontext():
                self._audit()
        except _GONE:
            self.close()
            raise
        except (OSError, RuntimeError, ValueError, IndexError) as error:
            _LOG.warning("Disabling CPU affinity repair for PID %d: %s", self.pid, error)
            self.close()
            if self._manual:
                raise

    def _ready(self) -> bool:
        if not self.domain:
            self._initialize()
            if not self.domain:
                if self._tick in (1, 3):
                    _LOG.warning("Waiting for a verified CPU affinity domain for PID %d", self.pid)
                return False
            if self._numa and self.pid == os.getpid():
                _LOCAL_REPAIR[self.pid] = self
            _LOG.info("CPU repair pid=%d native=%s preferred=%s rank_slices=%s", self.pid,
                      sorted(self._native), sorted(self.domain), [sorted(part) for part in self._slices])
        return True

    def _priority(self, tid: int) -> tuple[int, int]:
        if tid == self.pid:
            return 0, tid
        try:
            if Task.read(self.pid, tid).name == "release_thread":
                return 1, tid
        except _GONE:
            pass
        return 2, tid

    def _audit(self) -> None:
        start = time.monotonic_ns()
        if Task.read(self.pid, self.pid).start != self._main.start:
            raise ProcessLookupError(f"Training worker {self.pid} exited or changed identity")
        self._tick += 1
        if not self._ready():
            return
        tids = {int(tid) for tid in os.listdir(f"/proc/{self.pid}/task")}
        for tid in self._changed.keys() - tids:
            del self._changed[tid]
        samples = {}
        moved = 0
        loads = self._loads(tids)
        pending = sorted(tids, key=self._priority) if self._slices else tids
        for tid in pending:
            try:
                moved += self._repair(tid, samples, loads)
            except _GONE:
                continue
        self._superseded = {task for task in self._superseded if task.tid in tids}
        self._conflicts = {task for task in self._conflicts if task.tid in tids}
        self._samples = samples
        if moved or self._tick in (1, 3, 12):
            _LOG.info("CPU affinity repair pid=%d tick=%d moved=%d cost_ns=%d",
                      self.pid, self._tick, moved, time.monotonic_ns() - start)

    def close(self) -> None:
        """Restore only live threads that still have the mask we applied."""
        with _L3_LOCK:
            self._closed = True
            if _LOCAL_REPAIR.get(self.pid) is self:
                del _LOCAL_REPAIR[self.pid]
            # Undo runtime corrections before restoring the pre-initialization affinity.
            self._restore(self._changed)
            self._restore(self._initial)
            self._samples.clear()
            self._registered.clear()
            self._conflicts.clear()
            self._superseded.clear()

    @staticmethod
    def _restore(records: dict[int, tuple[Task, set[int], set[int]]]) -> None:
        for task, before, applied in records.values():
            try:
                if Task.read(task.pid, task.tid) == task and os.sched_getaffinity(task.tid) == applied:
                    os.sched_setaffinity(task.tid, before)
            except _GONE:
                continue
            except OSError:
                _LOG.exception("Could not restore native affinity for TID %d", task.tid)
        records.clear()


def local_plan() -> AffinityPlan | None:
    """Expose the verified device mapping to host allocation in this process."""
    session = _LOCAL_REPAIR.get(os.getpid())
    return session.plan if session else None


def _standalone_controller(pid: int, mode: str | None) -> NativeCpuAffinityRepair | None:
    """Only legacy native repair can infer its range outside a Trainer session."""
    if mode in CPU_MODES or not NativeCpuAffinityRepair.supported(os.getenv("CPU_AFFINITY_CONF", "")):
        return None
    controller = NativeCpuAffinityRepair(pid, numa=mode == "repair_numa", l3=mode == "repair_l3")
    controller._initialize()
    return controller


def _bind_manual_worker(controller: NativeCpuAffinityRepair) -> bool:
    """Keep unregistered workers within their inherited mask."""
    task = Task.read(controller.pid, threading.get_native_id())
    current = os.sched_getaffinity(0)
    target, _ = controller._manual_target(task, current, controller._loads())
    target &= current
    if not target or is_collector(task.name):
        return False
    if target != current:
        os.sched_setaffinity(0, target)
    return os.sched_getaffinity(0) == target


def bind_worker_thread(*, role: str | None = None) -> bool:
    """Narrow this user worker thread to the configured CPU domain on entry.

    Call after device initialization, including as a thread pool initializer.
    With role, explicitly authorize reselecting CPUs within the verified rank
    budget, even when this worker inherited a single CPU from its parent.
    Without role, only narrow the caller's current mask.
    The mask persists for this thread. The process leader is left untouched.
    Registration requires a live Trainer session. Unknown manual roles and
    invalid roles raise ValueError. A missing rank budget raises RuntimeError.

    Returns:
        True if the mask is within one verified repair domain.
    """
    pid = os.getpid()
    if threading.get_native_id() == pid:
        return False
    try:
        mode = affinity_from_env(os.environ).cpu_mode
        with _L3_LOCK:
            controller = _LOCAL_REPAIR.get(pid)
            if role is not None:
                if controller is None or not controller.domain:
                    raise RuntimeError("Thread registration requires an initialized Trainer CPU budget")
                return controller.register(role)
            if controller is not None and controller._manual:
                return _bind_manual_worker(controller)
            if controller is None:
                controller = _standalone_controller(pid, mode)
                if controller is None:
                    return False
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
        if role is not None:
            raise
        _LOG.warning("Skipping worker thread binding: %s", error)
        return False
