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
"""Execution identity and retained plans shared by all MoonEP backends."""

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional
import weakref

import torch

from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import bind_execution, is_replay_demand


@dataclass(frozen=True)
class ExecutionKey:
    """Identify one original invocation and its replay at a parameter version."""

    layer: int
    invocation: int
    version: int


class MoonEPExecutionLifecycle(ABC):
    """Own invocation identity and ordered preparation shared by every backend."""

    def __init__(self, executors: list) -> None:
        """Bind expert owners and initialize their shared retained-execution state.

        Args:
            executors: Expert backends in the model's registered execution order.
        """
        if not executors:
            raise ValueError("MoonEP requires a nonempty expert executor list")
        self.executors = executors
        self.version = self.sequence = 0
        self.executions: dict[ExecutionKey, tuple[Any, Any]] = {}
        self.trace: list[ExecutionKey] = []
        self.weight_leases: dict[ExecutionKey, Any] = {}
        self.replay_released: set[ExecutionKey] = set()
        self.forward_inputs: dict[int, tuple[ExecutionKey, tuple]] = {}
        self.fsdp_layers: set[int] = set()
        self.fsdp_backward_prefetch_enabled = False
        self.fsdp_prefetch_candidates: dict[ExecutionKey, tuple[Any, Any]] = {}
        self.backward_weight_ready: Optional[tuple[ExecutionKey, Any]] = None
        self.statistics = Counter()
        for layer, executor in enumerate(executors):
            executor.runtime, executor.layer = self, layer

    @abstractmethod
    def prepare_expert_weights(self, key: ExecutionKey, *, ready_events: tuple = ()) -> Any:
        """Materialize a lease through the concrete backend's storage protocol.

        Args:
            key: Invocation whose plan is already retained by this runtime.
            ready_events: Home restoration and previous EP fences for the producer stream.

        Returns:
            The backend's weight lease, reusable by its strict consumer.
        """
        raise NotImplementedError

    @abstractmethod
    def prepare_forward_execution(
        self, executor: Any, key: ExecutionKey, hidden: Any, ids: Any, scores: Any, *, expert_weights: Any = None
    ) -> None:
        """Prepare an original plan through the concrete Context execution service."""
        raise NotImplementedError

    @staticmethod
    def _record_weight_dependency(device: torch.device) -> Any:
        """Capture existing device work without synchronizing the host."""
        if device.type == "cpu":
            return None
        backend = torch.get_device_module(device)
        event = backend.Event()
        event.record(backend.current_stream(device))
        return event

    def record_fsdp_prefetch(self, key: ExecutionKey, owner: Any, device: torch.device) -> None:
        """Remember a submitted target without reading its sharded parameters."""
        if key not in self.weight_leases:
            stream = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
            self.fsdp_prefetch_candidates[key] = weakref.ref(owner), stream

    def prepare_restored_weights(self, key: ExecutionKey) -> bool:
        """Build the lease on an actual demand or explicitly consumed backward prefetch."""
        self.fsdp_prefetch_candidates.pop(key, None)
        if key in self.weight_leases:
            return False
        if key.version != self.version or key not in self.executions or key not in self.trace:
            raise RuntimeError("restored MoonEP weights require a live execution at the current version")
        if self.trace[-1] != key and not is_replay_demand(key):
            return False
        executor, _ = self.executions[key]
        home_ready = self._record_weight_dependency(executor.read_weights()[0].device)
        exit_event = self.backward_weight_ready
        events = (home_ready,) if exit_event is None or exit_event[0] != key else (home_ready, exit_event[1])
        events = tuple(event for event in events if event is not None)
        with torch.profiler.record_function(f"moonep::fsdp_ep_prepare::layer={key.layer}::key={key}"):
            if events:
                self.prepare_expert_weights(key, ready_events=events)
            else:
                self.prepare_expert_weights(key)
        return True

    def prepare_next_weights_after_backward(self, key: ExecutionKey, device: torch.device) -> None:
        """Consume only the submitted home prefetch of the next true backward."""
        if not self.fsdp_layers:
            return
        if key in self.executions or key in self.trace:
            raise RuntimeError("MoonEP replica prefetch must follow completion of the current EP backward")
        if not self.trace:
            self.fsdp_prefetch_candidates.clear()
            self.backward_weight_ready = None
            return
        with torch.profiler.record_function(f"moonep::ep_backward_exit::layer={key.layer}::key={key}"):
            successor = self.trace[-1]
            self.backward_weight_ready = successor, self._record_weight_dependency(device)
            candidate = self.fsdp_prefetch_candidates.pop(successor, None)
            if candidate is None or successor in self.weight_leases:
                return
            owner = candidate[0]()
            current = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
            if owner is None or candidate[1] != current or successor.version != self.version:
                return
            try:
                with torch.profiler.record_function(f"moonep::early_home_wait::layer={successor.layer}::key={successor}"):
                    owner.unshard()
            except BaseException:
                self.fsdp_prefetch_candidates.clear()
                raise
            if successor in self.weight_leases:
                self.statistics["fsdp_ep_prefetches"] += 1

    def create_execution_key(self, executor: Any) -> ExecutionKey:
        """Allocate an original invocation; checkpoint replay reuses this key.

        Args:
            executor: Registered expert owner about to execute its original forward.

        Returns:
            A key retained in original forward order until its backward completes.
        """
        self.sequence += 1
        key = ExecutionKey(executor.layer, self.sequence, self.version)
        self.trace.append(key)
        return key

    def complete_expert_execution(self, key: ExecutionKey) -> tuple[Any, Any]:
        """Remove one completed plan in reverse original-forward order.

        Args:
            key: Invocation whose backend has already joined its outstanding work.

        Returns:
            The retired executor and plan for backend-specific metadata cleanup.
        """
        if not self.trace or self.trace[-1] != key:
            raise RuntimeError("MoonEP backward completion must follow reverse original-forward order")
        self.replay_released.discard(key)
        self.fsdp_prefetch_candidates.pop(key, None)
        self.trace.pop()
        return self.executions.pop(key)

    def resolve_forward_execution_key(
        self, executor: Any, hidden: Any, ids: Any, scores: Any, expert_weights: Any = None
    ) -> ExecutionKey:
        """Consume the FSDP hook's invocation, or prepare an explicit standalone call.

        Args:
            executor: Expert backend at its module's actual computation boundary.
            hidden: Source token activations.
            ids: Top-K expert IDs.
            scores: Differentiable Top-K routing weights.
            expert_weights: Optional current home views supplied by a standalone adapter.

        Returns:
            The already-prepared invocation key. FSDP execution never falls back
            to replica materialization from the consumer.
        """
        pending = self.forward_inputs.pop(executor.layer, None)
        if pending is not None:
            return pending[0]
        if executor.layer in self.fsdp_layers:
            raise RuntimeError("FSDP MoonEP inputs must pass through the expert module's preparation hook")
        key = bind_execution(executor, lambda: self.create_execution_key(executor))
        self.prepare_forward_execution(executor, key, hidden, ids, scores, expert_weights=expert_weights)
        self.prepare_expert_weights(key)
        return key

    def require_weight_lease(self, key: ExecutionKey) -> Any:
        """Return a prepared lease without launching weight communication.

        Args:
            key: Current original or replayed invocation.

        Returns:
            The lease prepared by FSDP hooks or an explicit standalone entry.
        """
        lease = self.weight_leases.get(key)
        if lease is None:
            raise RuntimeError("MoonEP weight lease is missing; restoration hooks must prepare it before consumption")
        return lease


class ExpertExecutionPolicy:
    """Retain standalone prefetch and repeated-module ambiguity rules."""

    def __init__(self, standalone_prefetch: bool) -> None:
        """init  ."""
        self.standalone_prefetch = standalone_prefetch
        self.closed = self.poisoned = False
        self.active_calls = Counter()
        self.shared_executors = set()

    def record_new_execution(self, key: ExecutionKey) -> None:
        """Record the existing backend schedule constraint after identity creation."""
        self.active_calls[key.layer] += 1
        if self.active_calls[key.layer] > 1:
            self.shared_executors.add(key.layer)

    def retire_completed_execution(self, service: Any, key: Any, executor: Any, plan: Any) -> None:
        """Release only metadata belonging to the completed invocation."""
        self.active_calls[key.layer] -= 1
        if not self.active_calls[key.layer]:
            del self.active_calls[key.layer]
            self.shared_executors.discard(key.layer)

    def begin_backward_execution(self, service: Any, key: ExecutionKey) -> None:
        """Validate the true backward node before reading checkpoint tensors."""
        service.admit_backward(key)

    def prefetch_previous(self, service: Any, key: ExecutionKey) -> None:
        """无 FSDP 的脚本路径预取前一层；例如独立三层模型的 K7 预取 K6。"""
        if not service.trace or service.trace[-1] != key:
            raise RuntimeError("首版MoonEP预取要求按原前向调用的逆序执行backward")
        if self.standalone_prefetch and len(service.trace) > 1:
            with torch.profiler.record_function("moonep::prefetch_previous"):
                service.prepare_expert_weights(service.trace[-2])

    def select_prefetch_execution(self, service: Any, executor: Any) -> ExecutionKey | None:
        """Select a retained invocation only when its layer has no ambiguity."""
        if executor.layer in self.shared_executors:
            service.statistics["prefetch_ambiguous"] += 1
            return None
        return next(
            (
                item
                for item in reversed(service.trace)
                if item.layer == executor.layer and service.executions[item][0] is executor
            ),
            None,
        )

    def validate_parameter_version_end(self, service: Any) -> None:
        """优化器更新前检查租约全部归还；例如两个微批均反向后才推进版本。"""
        if (
            self.poisoned
            or service.trace
            or service.executions
            or service.weight_leases
            or service.forward_inputs
            or self.active_calls
            or self.shared_executors
            or getattr(service.resources, "home_layout_slots", None)
            or service.replay_released
            or service.fsdp_prefetch_candidates
        ):
            raise RuntimeError("尚有MoonEP前向/预取未完成，拒绝进入下一参数版本")
        if any(
            executor.gradient_owner and executor.gradient_owner.has_pending_expert_gradients()
            for executor in service.executors
        ):
            raise RuntimeError("专家副本梯度尚未在 FSDP 归约前完成归并")
        # 池只在W使用，通信Work与record_stream保护最后读取；不resize单个借用切片。
