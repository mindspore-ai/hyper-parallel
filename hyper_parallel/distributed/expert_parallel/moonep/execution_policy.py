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
"""Backend schedule constraints; execution state remains unique in the shared service."""
from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from .device_token_dispatch import DeviceDispatchPlan
from .execution_lifecycle import ExecutionKey


class CollectiveExecutionPolicy:
    """Retain standalone prefetch and repeated-module ambiguity rules."""

    controlled_backward = False

    def __init__(self, standalone_prefetch: bool) -> None:
        """init  ."""
        self.standalone_prefetch = standalone_prefetch
        self.closed = False
        self.active_calls = Counter()
        self.shared_executors = set()

    def prepare_new_execution(self, service: Any, executor: Any) -> None:
        """Collective calls have no native control admission."""
        if self.closed:
            raise RuntimeError("MoonEP service is closed")

    def record_new_execution(self, service: Any, key: Any) -> None:
        """Record the existing backend schedule constraint after identity creation."""
        self.active_calls[key.layer] += 1
        if self.active_calls[key.layer] > 1:
            self.shared_executors.add(key.layer)

    def prepare_execution_completion(self, service: Any, key: Any) -> None:
        """Completion uses the common reverse trace check."""

    def retire_completed_execution(self, service: Any, key: Any, executor: Any, plan: Any) -> None:
        """Release only metadata belonging to the completed invocation."""
        device_forward = getattr(plan, "token_transport", None)
        if isinstance(device_forward, DeviceDispatchPlan):
            service.resources.device_dispatcher.forget(device_forward)
        chunked = getattr(executor, "chunked", None)
        if chunked is not None:
            chunked.forget(plan)
        self.active_calls[key.layer] -= 1
        if not self.active_calls[key.layer]:
            del self.active_calls[key.layer]
            self.shared_executors.discard(key.layer)

    def begin_backward_execution(self, service: Any, key: Any) -> None:
        """Normal autograd is the collective backward entry."""

    def retire_forward_resources_after_output(self, service: Any, key: Any, *, requires_backward: bool) -> None:
        """Collective scratch already follows the original autograd ownership."""

    def backward(
        self, service: Any, loss: torch.Tensor, *, retain_graph: bool = False, create_graph: bool = False
    ) -> None:
        """Run the backend-supported backward entry with its original control admission."""
        loss.backward(retain_graph=retain_graph, create_graph=create_graph)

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
            service.trace
            or service.executions
            or service.weight_leases
            or service.forward_inputs
            or self.active_calls
            or self.shared_executors
            or service.resources.home_layout_slots
            or service.replay_released
            or service.pending_weight_preparations
        ):
            raise RuntimeError("尚有MoonEP前向/预取未完成，拒绝进入下一参数版本")
        if any(
            executor.gradient_owner and executor.gradient_owner.has_pending_expert_gradients()
            for executor in service.executors
        ):
            raise RuntimeError("专家副本梯度尚未在 FSDP 归约前完成归并")
        # 池只在W使用，通信Work与record_stream保护最后读取；不resize单个借用切片。
