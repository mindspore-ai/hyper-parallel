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


class MegakernelExecutionPolicy:
    """Preserve fixed forward order, controlled backward, and poisoning."""

    controlled_backward = True

    def __init__(self) -> None:
        """init  ."""
        self.backward_layers = set()
        self.backward_active = False
        self.backward_token = None
        self.backward_position = 0
        self.poisoned = False
        self.closed = False
        self._initialization_failed = False

    def prepare_new_execution(self, service: Any, executor: Any) -> None:
        """Apply backend admission before creating an original invocation."""
        if self.poisoned:
            raise RuntimeError("sparse runtime is poisoned")
        if (
            executor.layer == 0
            and service.resources.arena is not None
            and not (service.trace or service.executions or service.weight_leases or self.backward_active)
        ):
            service.resources._retire_backward_scratch()

    def record_new_execution(self, service: Any, key: Any) -> None:
        """Native identity is retained only by the service trace."""

    def prepare_execution_completion(self, service: Any, key: Any) -> None:
        """Validate backend reverse-order constraints before common trace retirement."""
        if not service.trace or service.trace[-1] != key:
            raise RuntimeError("sparse executor requires reverse original-forward backward order")
        if self.backward_active:
            self.validate_backward(service, key)
            self.backward_position += 1

    def retire_completed_execution(self, service: Any, key: Any, executor: Any, plan: Any) -> None:
        """Release only metadata belonging to the completed invocation."""
        route = plan.route
        for phase in (False, True, "readiness"):
            service.resources.workspace.metadata.pop((route, phase), None)
        service.resources.workspace.metadata.pop(
            (route, "host_transport", service.resources.workspace.spec.block_rows), None
        )
        self.backward_layers.discard(key.layer)
        if self.backward_active and not (
            service.trace or service.executions or service.weight_leases or self.backward_layers
        ):
            service.resources._retire_backward_scratch()

    def begin_backward_execution(self, service: Any, key: Any) -> None:
        """Apply the backend backward admission before reading saved tensors."""
        self.validate_backward(service, key)
        self.backward_layers.add(key.layer)

    def retire_forward_resources_after_output(self, service: Any, key: Any, *, requires_backward: bool) -> None:
        """Retire backend scratch only after the original output-gradient requirement is known."""
        service.retire_forward_scratch(key, requires_backward=requires_backward)

    def forward_header(self, service: Any, executor: Any, key: ExecutionKey, failed: bool) -> tuple[int, ...]:
        """Describe one original call for the existing counts all-gather.

        The final field carries local host validation failures. It is checked
        together with all ranks' call identities before placement or W/T work.
        """
        expected = (key.invocation - 1) % len(service.executors)
        invalid = (
            self.backward_active
            or self.poisoned
            or self.closed
            or key.version != service.version
            or key.invocation < 1
            or key.invocation != service.sequence
            or key.layer != executor.layer
            or len(service.trace) > len(service.executors)
            or not service.trace
            or service.trace[-1] != key
            or executor.layer != expected
            or service.executors[expected] is not executor
        )
        return key.layer, key.invocation, key.version, len(service.executors), expected, int(failed or invalid)

    def admit_forward_headers(self, service: Any, headers: torch.Tensor) -> None:
        """Validate host headers from the same completed counts all-gather."""
        if headers.device.type != "cpu" or headers.dtype != torch.int64 or headers.ndim != 2:
            raise ValueError("forward admission headers must be a CPU int64 matrix")
        rows = headers.tolist()
        if (
            not rows
            or any(len(row) != 6 or row[-1] != 0 for row in rows)
            or any(row[:-1] != rows[0][:-1] for row in rows[1:])
        ):
            self.poisoned = True
            raise RuntimeError(f"sparse forward calls violate the registered rank-consistent order: {rows}")

    def select_prefetch_execution(self, service: Any, executor: Any) -> ExecutionKey | None:
        """Select one admitted invocation without waiting for a future lease release."""
        if not self.backward_active or service.resources.weight_domain is None or len(service.weight_leases) >= 2:
            return None
        matches = [key for key in service.trace if key.layer == executor.layer]
        if len(matches) == 1 and matches[0] not in service.weight_leases:
            key = matches[0]
            if service.resources.weight_domain.parked and (
                self.backward_token is None or self.backward_token[self.backward_position] != key
            ):
                return None
            return key
        return None

    def _append_backward_trace_errors(self, service, errors: list[str]) -> None:
        """Report retained execution identity errors in their original diagnostic order."""
        if len(service.trace) != len(service.executors):
            errors.append("backward requires one complete registered forward sequence")
        for previous, key in zip((None, *service.trace[:-1]), service.trace):
            if (
                key.version != service.version
                or key.layer != (key.invocation - 1) % len(service.executors)
                or previous is not None
                and key.invocation != previous.invocation + 1
            ):
                errors.append("trace contains an invalid version, layer, or invocation")
                break
        if service.trace and (service.trace[0].layer != 0 or service.trace[-1].invocation != service.sequence):
            errors.append("trace does not cover the complete most recent forward")
        if (
            len(set(service.trace)) != len(service.trace)
            or set(service.executions) != set(service.trace)
            or not set(service.weight_leases).issubset(service.trace)
        ):
            errors.append("trace and live executions or leases disagree")

    def _append_backward_gradient_errors(self, service, errors: list[str]) -> None:
        """Report an unfinished expert backward after execution-trace validation."""
        if self.backward_layers:
            errors.append("a previous gradient phase is unfinished")

    def _backward_errors(self, service, loss: torch.Tensor, retain_graph: bool, create_graph: bool) -> tuple[str, ...]:
        """Collect local host errors without leaving peers before entry admission."""
        errors = []
        if retain_graph is not False or create_graph is not False:
            errors.append("retain_graph and create_graph must both be False")
        if self.backward_active or self.poisoned or self.closed:
            errors.append("runtime is nested, poisoned, or closed")
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1 or not loss.requires_grad:
            errors.append("loss must be a scalar tensor requiring gradients")
        self._append_backward_trace_errors(service, errors)
        self._append_backward_gradient_errors(service, errors)
        return tuple(errors)

    def validate_backward(self, service: Any, key: ExecutionKey) -> None:
        """Validate one node against the immutable token admitted at backward entry.

        This local guard poisons unexpected execution. It is not a new collective
        and cannot make arbitrary rank divergence inside autograd symmetric.
        """
        token = self.backward_token
        if (
            not self.backward_active
            or self.poisoned
            or token is None
            or self.backward_position >= len(token)
            or token[self.backward_position] != key
            or not service.trace
            or service.trace[-1] != key
            or key.version != service.version
        ):
            self.poisoned = True
            raise RuntimeError("sparse backward node does not match the controlled execution token")

    def backward(
        self, service: Any, loss: torch.Tensor, *, retain_graph: bool = False, create_graph: bool = False
    ) -> None:
        """Validate the local fixed-order trace, then run its non-retained backward.

        Every rank must execute the same model schedule. Divergent inputs or
        failures terminate the distributed job; no diagnostic collective is added.
        """
        if service.resources.workspace is None:
            raise RuntimeError("sparse backward requires an initialized original forward")
        errors = self._backward_errors(service, loss, retain_graph, create_graph)
        if errors:
            self.poisoned = True
            raise RuntimeError(f"sparse backward admission failed on this rank: {errors}")
        self.backward_token = tuple(reversed(service.trace))
        self.backward_position = 0
        self.backward_active = True
        try:
            loss.backward(retain_graph=False, create_graph=False)
            if self.backward_position != len(self.backward_token) or service.trace:
                raise RuntimeError("controlled backward did not complete every admitted sparse execution")
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self.backward_active = False
            self.backward_token = None
            self.backward_position = 0

    def validate_parameter_version_end(self, service: Any) -> None:
        """Validate completion and retire B-only scratch before the optimizer update."""
        if (
            self.poisoned
            or self.backward_active
            or self.backward_token is not None
            or service.trace
            or service.executions
            or service.weight_leases
            or service.forward_inputs
            or self.backward_layers
            or service.replay_released
            or service.pending_weight_preparations
        ):
            raise RuntimeError("sparse MoonEP step still owns live or failed execution state")
        if any(
            executor.gradient_owner and executor.gradient_owner.has_pending_expert_gradients()
            for executor in service.executors
        ):
            raise RuntimeError("sparse MoonEP gradients have not been delivered before FSDP reduction")
