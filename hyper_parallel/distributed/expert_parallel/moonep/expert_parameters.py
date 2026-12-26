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
"""Collective weight leases, staging, and complete owner gradient contributions."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.components.quantization.quantizers import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor import MXFP8Tensor
from hyper_parallel.distributed.expert_parallel.moonep.routing.plan import DenseExecutionPlan, ExecutionPlan
from hyper_parallel.distributed.expert_parallel.moonep.expert_math import (
    accumulate_grouped_expert_weight_gradients,
    compute_grouped_expert_weight_gradients,
)
from hyper_parallel.distributed.expert_parallel.moonep.collective_exchange import communication_stream
from hyper_parallel.distributed.expert_parallel.moonep.lifecycle import ExecutionKey


def _exchange_mxfp8_rows(executor, plan, packed, remote):
    """Fence the dedicated group's first real packet, including zero-byte peers."""
    resources = None
    if packed.device.type == "npu" and executor.weight_group is not executor.group:
        resources = executor.runtime.resources
    # All dedicated groups can overlap the receive with local table assembly.
    # exchange_mxfp8_axis joins the work before installing any guest rows.
    if resources is not None and resources.first_weight_exchange_complete:
        return dist.all_to_all_single(remote, packed, plan.weight_recv, plan.weight_send,
                                      group=executor.weight_group, async_op=True)
    if resources is None:
        dist.all_to_all_single(remote, packed, plan.weight_recv, plan.weight_send, group=executor.weight_group)
        return
    # On A5 a cold variable-size exchange can expose stale guest data even
    # after Work.wait(). Drain only this stream around the first transfer.
    stream = torch.npu.current_stream(packed.device)
    stream.synchronize()
    dist.all_to_all_single(remote, packed, plan.weight_recv, plan.weight_send, group=executor.weight_group)
    stream.synchronize()
    resources.first_weight_exchange_complete = True


@dataclass(frozen=True)
class WeightLayout:
    """Mapping from execution phase to the physical storage used by one backend."""

    transposed: bool
    fixed_slots: bool

    def axis(self, backward: bool) -> str:
        return "col" if self.transposed == backward else "row"


MEGA_LAYOUT = WeightLayout(transposed=False, fixed_slots=True)
NF_LAYOUT = WeightLayout(transposed=True, fixed_slots=False)


@dataclass
class _WeightTableSlot:
    """Final weights and fences for their EP and compute readers."""

    gate_up: torch.Tensor
    down: torch.Tensor
    key: ExecutionKey | None = None
    compute_read_done: Any = None
    home_layout_read_done: Any = None


@dataclass
class _WeightLease:
    """当前执行键的槽租约与物化完成事件；例如K6被K7预取后直接命中。"""

    slot: _WeightTableSlot | None
    gate_up: torch.Tensor | None
    down: torch.Tensor | None
    ready: Any
    consumed: bool = False
    mx_axes: dict[str, tuple] | None = None
    cached_home_dtype: torch.dtype | None = None
    quantized_home: tuple | None = None
    restored_axes: dict[str, tuple] | None = None
    zeroed_grads: tuple | None = None

    @property
    def home_dtype(self) -> torch.dtype:
        """Return the gradient destination dtype even after releasing the home table."""
        return self.gate_up.dtype if self.gate_up is not None else self.cached_home_dtype


def local_tensor(value: torch.Tensor) -> torch.Tensor:
    """取布局张量的本地可微视图；例如EP的全局[E,H,I]变为本rank[P,H,I]。"""
    return value.to_local() if isinstance(value, DTensor) else value


def _selected_expert_rows(value: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """仅物化被选中的转置专家；例如从16个转置专家中选1个，避免先复制全部16个。

    输入三维GMM权重与专家行号，输出保留GMM逻辑维度的选中行。
    发送行数达到源专家数时使用原gather，避免重复专家的转置工作随发送量放大。
    """
    if rows.numel() < value.shape[0] and not value.is_contiguous():
        original = value.transpose(1, 2)
        if original.is_contiguous():
            return original.index_select(0, rows).transpose(1, 2)
    return value.index_select(0, rows)


@torch.no_grad()
def pack_expert_rows(
    gate_up: torch.Tensor, down: torch.Tensor, rows: torch.Tensor | None, out: torch.Tensor | None = None
) -> torch.Tensor:
    """按专家行打包两矩阵，依据源布局避免额外的全专家转置。

    输入 gate[A,H,2I]、down[A,I,H] 与 rows[S]；输出 [S,3HI]。
    例如 rows=[2,0,2] 时每行依次放该专家的 gate/up 和 down，允许重复发送。
    单行连续源直接写入连续out；多行采用gather+cat，避免NPU非连续out的内部临时量。
    可选out为连续[S,3HI]存储；例如复用EP流上的发送工作区，避免重复分配。
    rows为None时直接打包全部物理行；固定的副本梯度后缀不再gather。
    """
    count = gate_up.shape[0] if rows is None else rows.numel()
    gate_up_width, down_width = gate_up.shape[1] * gate_up.shape[2], down.shape[1] * down.shape[2]
    if out is not None and (
        out.shape != (count, gate_up_width + down_width)
        or not out.is_contiguous()
        or out.dtype != gate_up.dtype
        or out.device != gate_up.device
    ):
        raise ValueError("专家打包out必须具有正确shape、dtype、device并且连续")
    if rows is None:
        return torch.cat((gate_up.reshape(count, gate_up_width), down.reshape(count, down_width)), dim=1, out=out)
    if count == 1 and gate_up.is_contiguous() and down.is_contiguous():
        packed = gate_up.new_empty((count, gate_up_width + down_width)) if out is None else out
        gate_view = packed[:, :gate_up_width].view(count, *gate_up.shape[1:])
        down_view = packed[:, gate_up_width:].view(count, *down.shape[1:])
        torch.index_select(gate_up, 0, rows, out=gate_view)
        torch.index_select(down, 0, rows, out=down_view)
        return packed
    return torch.cat(
        (
            _selected_expert_rows(gate_up, rows).reshape(count, gate_up_width),
            _selected_expert_rows(down, rows).reshape(count, down_width),
        ),
        dim=1,
        out=out,
    )


@torch.no_grad()
def local_home_gradients(
    gate_up: torch.Tensor, down: torch.Tensor, plan: ExecutionPlan
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract home gradients from the fixed physical prefix without gathering.

    返回 [P,H,2I]、[P,I,H]，未在本卡计算的 home 专家写零。
    普通路径保留输入 dtype；GF 路径直接写 FP32 g，回传后由 FSDP 扩展归并。
    """
    home_gate_up = gate_up.new_zeros((plan.home_count, *gate_up.shape[1:]))
    home_down = down.new_zeros((plan.home_count, *down.shape[1:]))
    # Retain the original zero-plus-gradient operation, including signed-zero
    # behavior; each fixed home slot contributes exactly once before remote sums.
    home_gate_up.add_(gate_up[: plan.home_count])
    home_down.add_(down[: plan.home_count])
    return home_gate_up, home_down


def launch_replica_gradient_return(
    replicas: tuple[torch.Tensor, torch.Tensor], plan: ExecutionPlan, group: Any, transpose_wire: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Pack both expert matrices and reverse the weight exchange in the same EP group."""
    if transpose_wire:
        # Write straight into the two fields of each wire row. An owner can
        # then add a contiguous parameter row even when several peers send it.
        gate, down = replicas
        count = gate.shape[0]
        width = gate.shape[1] * gate.shape[2] + down.shape[1] * down.shape[2]
        outgoing = gate.new_empty((count, width))
        if count:
            fields = unpack_replica_gradient_rows(outgoing, (gate.mT, down.mT))
            for target, source in zip(fields, replicas):
                target.copy_(source.mT)
    else:
        outgoing = pack_expert_rows(*replicas, None)
    received = outgoing.new_empty((sum(plan.weight_send), outgoing.shape[1]))
    work = dist.all_to_all_single(received, outgoing, plan.weight_send, plan.weight_recv,
                                  group=group, async_op=True)
    return outgoing, received, work


def unpack_replica_gradient_rows(
    received: torch.Tensor, replicas: tuple[torch.Tensor, torch.Tensor], transpose_wire: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return logical GMM views without copying the wire payload."""
    gate, down = replicas
    if transpose_wire:
        gate, down = gate.mT, down.mT
    gate_width = gate.shape[1] * gate.shape[2]
    count = received.shape[0]
    left = received[:, :gate_width].view(count, *gate.shape[1:])
    right = received[:, gate_width:].view(count, *down.shape[1:])
    return (left.mT, right.mT) if transpose_wire else (left, right)


@torch.no_grad()
def return_home_gradients(
    gate_up: torch.Tensor, down: torch.Tensor, plan: ExecutionPlan, group: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return gradients to autograd when the standalone runtime has no FSDP hook."""
    home_gate_up, home_down = local_home_gradients(gate_up, down, plan)
    if plan.any_migration:
        replicas = gate_up[plan.home_count:], down[plan.home_count:]
        _outgoing, received, work = launch_replica_gradient_return(replicas, plan, group)
        work.wait()
        remote_gate_up, remote_down = unpack_replica_gradient_rows(received, replicas)
        home_gate_up.index_add_(0, plan.send_ids, remote_gate_up)
        home_down.index_add_(0, plan.send_ids, remote_down)
    return home_gate_up, home_down


def submit_expert_weight_gradients(
    executor: Any, plan: DenseExecutionPlan, values: tuple[torch.Tensor, ...], *, compute=compute_grouped_expert_weight_gradients,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute NF gradients and publish the two physical expert contributions."""
    x, intermediate, derivative, du = values
    extension = executor.gradient_owner
    if extension is not None and extension.uses_accumulated_grad(executor.owner.hsdp_scheduler.hsdp_state):
        state = executor.owner.hsdp_scheduler.hsdp_state
        home_rows = sum(plan.group_counts[:plan.home_count])
        bounds = plan.boundaries[plan.home_count:] - home_rows
        replicas = (
            compute(x[home_rows:], du[home_rows:], bounds),
            compute(intermediate[home_rows:], derivative[home_rows:], bounds),
        )
        for target, (_, transposed), left, right in zip(
            extension.accumulation_buffers(state), extension._layouts(state), (x, intermediate), (du, derivative)
        ):
            home_bounds = plan.boundaries[:plan.home_count]
            if compute is compute_grouped_expert_weight_gradients:
                accumulate_grouped_expert_weight_gradients(
                    target, left[:home_rows], right[:home_rows], home_bounds, transposed=transposed,
                )
            else:
                gradient = compute(left[:home_rows], right[:home_rows], home_bounds)
                target.add_(gradient.mT if transposed else gradient)
        extension.publish_expert_gradients(None, replicas, plan)
    else:
        gate_up = compute(x, du, plan.boundaries)
        down = compute(intermediate, derivative, plan.boundaries)
        if extension is None:
            return return_home_gradients(gate_up, down, plan, executor.group)
        home = gate_up[:plan.home_count], down[:plan.home_count]
        replicas = gate_up[plan.home_count:], down[plan.home_count:]
        extension.publish_expert_gradients(home, replicas, plan)
    return None, None


class CollectiveExpertParameterResources:
    """Own collective weight tables and I/O storage, never invocation identity."""

    def __init__(self, executors: list) -> None:
        """Describe capacity; device storage is allocated by original first demand."""
        self.bindings = executors
        self.layout = MEGA_LAYOUT
        self.dx_stream = None
        self.first_weight_exchange_complete = False
        self.slots = []
        self.weight_workspace = {}
        self.weight_workspace_demand = {}
        self._routing_home = None
        self.weight_workspace_busy = False
        self.planning_graphs = {}
        self.stream = None
        self.capacity = max(executor.home_count + executor.replica_capacity for executor in executors)
        self.weight_send_capacity = max(executor.home_count for executor in executors)
        self.weight_recv_capacity = max(executor.replica_capacity for executor in executors)

    def token_return_stream(self, device: torch.device) -> Any:
        """Reuse the existing EP stream for the NF token dX return."""
        if device.type != "npu":
            return None
        if self.stream is None:
            raise RuntimeError("Token dX return requires the initialized EP communication stream")
        if self.bindings[0].weight_group is self.bindings[0].group:
            return self.stream
        if self.dx_stream is None:
            self.dx_stream = communication_stream(self.bindings[0].group, device)
        return self.dx_stream

    def ensure_weight_table_slots(self, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        """首次计算只分配一张最终表；例如 BF16 计算不会按 FSDP 深度预留空槽。"""
        if not self.slots:
            if len({id(executor.weight_group) for executor in self.bindings}) != 1:
                raise ValueError("共享权重表要求所有专家层共用同一 EP 权重通信域")
            if gate_up.device.type == "npu":
                binding = self.bindings[0]
                # FSDP can stage the first home before routing admission installs
                # the replica group. Borrowing the original EP stream here would
                # make later token collectives wait for next-layer weight I/O.
                if (getattr(binding, "replica_planner", None) == "moonep"
                        and binding.precision == "mxfp8"):
                    self.stream = torch.npu.Stream(device=gate_up.device)
                else:
                    self.stream = communication_stream(binding.weight_group, gate_up.device)
            self.slots = [self.allocate_weight_table_slot(gate_up, down)]
        slot = self.slots[0]
        if (
            slot.gate_up.shape[1:] != gate_up.shape[1:]
            or slot.down.shape[1:] != down.shape[1:]
            or slot.gate_up.dtype != gate_up.dtype
            or slot.gate_up.device != gate_up.device
        ):
            raise ValueError("共享专家表槽要求所有专家层的H/I、计算dtype和设备相同")

    def allocate_weight_table_slot(self, gate_up: torch.Tensor, down: torch.Tensor) -> _WeightTableSlot:
        """Allocate one maximum-capacity table when concurrent leases need another slot."""
        # 长期表使用既有 EP 通信流的分配池，减少与 C 激活和交叉熵临时量的交错分配。
        count = self.bindings[0].home_count if getattr(self.bindings[0], "precision", "bf16") == "mxfp8" else self.capacity
        with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
            return _WeightTableSlot(
                gate_up.new_empty((count, *gate_up.shape[1:])), down.new_empty((count, *down.shape[1:]))
            )

    def _stage_home_weights(
        self, slot: _WeightTableSlot, gate_up: torch.Tensor, down: torch.Tensor, ready_events: tuple
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Copy installed home views before their FSDP storage can be released."""
        current = torch.npu.current_stream(gate_up.device) if self.stream is not None else None
        if current is not None:
            for event in (*ready_events, slot.home_layout_read_done, slot.compute_read_done):
                if event is not None:
                    current.wait_event(event)
        home_gate_up = slot.gate_up[: gate_up.shape[0]]
        home_down = slot.down[: down.shape[0]]
        home_gate_up.copy_(gate_up)
        home_down.copy_(down)
        ready = None
        if current is not None:
            ready = torch.npu.Event()
            ready.record(current)
        return home_gate_up, home_down, ready

    @torch.no_grad()
    def stage_home_for_routing(self, executor: Any, key: ExecutionKey) -> None:
        """Copy restored BF16 rows on the weight stream while computing the original route.

        Only reuse an idle table. First demand, CPU and table pressure keep the
        ordinary preparation path. The copy cannot initiate replica traffic.
        """
        if self.stream is None or self.weight_workspace_busy:
            return
        if self._routing_home is not None:
            raise RuntimeError("A previous MoonEP routing copy has not been consumed")
        slot = next((item for item in self.slots if item.key is None), None)
        if slot is None:
            return
        gate_up, down = executor.read_weights()
        self.ensure_weight_table_slots(gate_up, down)
        slot.key = key
        self.stream.wait_stream(torch.npu.current_stream(gate_up.device))
        with torch.npu.stream(self.stream):
            gate_up.record_stream(self.stream)
            down.record_stream(self.stream)
            # _stage_home_weights also joins the previous compute and EP readers.
            staged = self._stage_home_weights(slot, gate_up, down, ())
        self._routing_home = key, slot, staged

    @torch.no_grad()
    def prepare_expert_weights(
        self, executor: Any, plan: ExecutionPlan, key: ExecutionKey, *, ready_events: tuple = ()
    ) -> _WeightLease:
        """Exchange replicas from the MoonEP-owned table, then publish the lease."""
        if self.weight_workspace_busy:
            raise RuntimeError("权重工作区仍在提交或上次物化失败，不能覆盖可能在途的EP输入")
        self.weight_workspace_busy = True
        if self._routing_home is not None:
            staged_key, slot, staged = self._routing_home
            if staged_key != key or slot.key != key:
                raise RuntimeError("MoonEP routing copy belongs to a different execution")
            self._routing_home = None
            source_gate_up, source_down, home_ready = staged
            for event in ready_events:
                if event is not None:
                    self.stream.wait_event(event)
        else:
            gate_up, down = executor.read_weights()
            self.ensure_weight_table_slots(gate_up, down)
            slot = next((item for item in self.slots if item.key is None), None)
            if slot is None:
                slot = self.allocate_weight_table_slot(self.slots[0].gate_up, self.slots[0].down)
                self.slots.append(slot)
            slot.key = key
            source_gate_up, source_down, home_ready = self._stage_home_weights(slot, gate_up, down, ready_events)
            del gate_up, down
        self.weight_workspace_busy = self.stream is not None
        with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
            if self.stream is not None:
                # The staging stream has already joined every producer fence.
                self.stream.wait_event(home_ready)
                source_gate_up.record_stream(self.stream)
                source_down.record_stream(self.stream)
            if executor.precision == "mxfp8":
                remote_gate_up = remote_down = None
                keepalive = ()
            else:
                remote_gate_up, remote_down, keepalive = self.exchange_replica_weights(
                    executor, plan, source_gate_up, source_down
                )
            active = executor.home_count if executor.precision == "mxfp8" else plan.active_experts
            target_gate_up, target_down = slot.gate_up[:active], slot.down[:active]
            if remote_gate_up is not None and sum(plan.weight_recv):
                target_gate_up[plan.home_count :].copy_(remote_gate_up)
                target_down[plan.home_count :].copy_(remote_down)
            ready = None
            if self.stream is not None:
                ready = torch.npu.Event()
                ready.record(self.stream)
            slot.home_layout_read_done = ready
        del keepalive
        lease = _WeightLease(slot, target_gate_up, target_down, ready)
        self.weight_workspace_busy = False
        return lease

    @torch.no_grad()
    def quantize_home(self, binding, key):
        """Overlap local quantization with routing. No remote rows are requested."""
        lease = self.prepare_expert_weights(binding, None, key)
        lease.quantized_home = self._submit_mxfp8_axis(
            binding, None, (lease.gate_up, lease.down),
            "dual" if binding.cache_backward_weights else self.layout.axis(False), self.layout, lease.ready)
        lease.slot.home_layout_read_done = lease.quantized_home[1]
        return lease

    @torch.no_grad()
    def quantize_restored_home(self, executor, ready_events, *, replay):
        """Quantize restored FSDP weights on W with one layout conversion per matrix.

        Only one backward lease owns these local axes. Submit all reads before
        exchanging either axis, so even the first consumer joins the last read
        before FSDP can reshard. Replay needs both axes of the same weights.
        """
        home = executor.read_weights()
        axes = {}
        with torch.npu.stream(self.stream):
            for event in ready_events:
                self.stream.wait_event(event)
            for weight in home:
                weight.record_stream(self.stream)
            payload, ready, quantizer, dtypes = self._submit_mxfp8_axis(
                executor, None, home, "dual" if replay else "row", MEGA_LAYOUT, None,
            )
            width = 2 * len(home)
            if replay:
                axes["col"] = (payload[:width], ready, quantizer, dtypes)
            axes["row"] = (payload[-width:], ready, quantizer, dtypes)
        return _WeightLease(None, None, None, None, cached_home_dtype=home[0].dtype, restored_axes=axes)

    @torch.no_grad()
    def prefetch_mxfp8_axis(self, executor, plan, lease, *, backward: bool):
        """Publish one immutable axis after home copy, without joining the consumer stream."""
        layout = getattr(self, "layout", MEGA_LAYOUT)
        axis = layout.axis(backward)
        if lease.mx_axes is None:
            lease.mx_axes = {}
        if axis in lease.mx_axes:
            return
        if getattr(lease, "restored_axes", None) is not None:
            homes, _, quantizer, dtypes = lease.restored_axes.pop(axis)
            with torch.npu.stream(self.stream):
                slots = executor.home_count + min(executor.replica_capacity, executor.experts - executor.home_count)
                physical = self.exchange_mxfp8_axis(executor, plan, homes, slots)
                if backward:
                    # Exact physical MX routes need zero gradients for empty
                    # slots. Prepare only the current backward lease on W.
                    lease.zeroed_grads = tuple(value.new_zeros(value.shape, dtype=torch.float32)
                                               for value in physical[::2])
                lease.mx_axes[axis] = (physical, self.stream.record_event(), quantizer, dtypes)
            return
        if lease.slot is None:
            raise RuntimeError("Cached MoonEP lease is missing its requested MXFP8 axis")
        dual = not backward and getattr(executor, "cache_backward_weights", False)
        # The collective schedule must depend only on the shared plan, even
        # if some ranks did not get the FSDP lookahead hook for this layer.
        if (dual and layout.fixed_slots and getattr(executor, "replica_planner", None) == "moonep"
                and executor.weight_transport == "hccl"
                and plan.any_migration):
            if lease.quantized_home is None:
                lease.quantized_home = self._submit_mxfp8_axis(
                    executor, None, (lease.gate_up, lease.down), "dual", layout, lease.ready,
                )
            homes, _, quantizer, dtypes = lease.quantized_home
            slots = executor.home_count + executor.replica_capacity
            with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
                for name, tensors in (("col", homes[:4]), ("row", homes[4:])):
                    payload = self.exchange_mxfp8_axis(executor, plan, tensors, slots)
                    ready = self.stream.record_event() if self.stream is not None else None
                    lease.mx_axes[name] = (payload, ready, quantizer, dtypes)
            # Forward joins col only. Keep the slot live through the last read.
            lease.slot.home_layout_read_done = lease.mx_axes["row"][1]
            lease.quantized_home = None
            return
        if lease.quantized_home is None:
            payload, ready, quantizer, dtypes = self._submit_mxfp8_axis(
                executor, plan, (lease.gate_up, lease.down), "dual" if dual else axis, layout, lease.ready,
            )
        else:
            homes, _, quantizer, dtypes = lease.quantized_home
            slots = executor.home_count + executor.replica_capacity if layout.fixed_slots else plan.active_experts
            with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
                payload = self.exchange_mxfp8_axis(executor, plan, homes, slots)
                ready = self.stream.record_event() if self.stream is not None else None
            lease.quantized_home = None
        if dual:
            # One wire row holds both matrices' columns followed by both rows.
            lease.mx_axes["row"] = (payload[4:], ready, quantizer, dtypes)
            lease.mx_axes["col"] = (payload[:4], ready, quantizer, dtypes)
        else:
            lease.mx_axes[axis] = (payload, ready, quantizer, dtypes)
        # The slot may be retired without consuming both axes (e.g. early checkpoint stop).
        lease.slot.home_layout_read_done = lease.mx_axes[axis][1]

    @staticmethod
    def restore_mxfp8_axes(backward: tuple, replay: tuple | None, layout=MEGA_LAYOUT) -> _WeightLease:
        """Borrow immutable quantized data without another FSDP home copy."""
        axes = {layout.axis(True): backward}
        if replay is not None:
            axes[layout.axis(False)] = replay
        _, ready, _, dtypes = backward
        return _WeightLease(None, None, None, ready, mx_axes=axes, cached_home_dtype=dtypes[0])

    def _submit_mxfp8_axis(self, executor, plan, home, axis, layout: WeightLayout, home_ready):
        quantizer = MXFP8Quantizer()
        with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
            if self.stream is not None:
                if home_ready is not None:
                    self.stream.wait_event(home_ready)
                if plan is not None and plan.send_ids.device.type != "cpu":
                    plan.send_ids.record_stream(self.stream)
            roots = tuple(quantizer.quantize(
                (weight.mT if layout.transposed else weight).contiguous(), rowwise=axis != "col", colwise=axis != "row",
            ) for weight in home)
            axes = ("col", "row") if axis == "dual" else (axis,)
            payloads = tuple(tensor for name in axes for root in roots for tensor in (
                getattr(root, f"{name}_data"), getattr(root, f"{name}_scale"),
            ))
            if plan is None:
                ready = self.stream.record_event() if self.stream is not None else None
                return payloads, ready, quantizer, tuple(t.dtype for t in roots)
            slots = (executor.home_count + min(executor.replica_capacity, executor.experts - executor.home_count)
                     if layout.fixed_slots else plan.active_experts)
            with torch.profiler.record_function(f"MoonEP.replica_weights.mxfp8.{axis}"):
                physical = self.exchange_mxfp8_axis(executor, plan, payloads, slots)
            ready = None
            if self.stream is not None:
                ready = torch.npu.Event()
                ready.record(self.stream)
        return physical, ready, quantizer, tuple(t.dtype for t in roots)

    def acquire_mxfp8_weights(self, executor, plan, lease, megamoe: bool, backward: bool):
        """Join only the requested data and scale axis."""
        layout = MEGA_LAYOUT if megamoe else NF_LAYOUT
        axis = layout.axis(backward)
        if getattr(lease, "restored_axes", None) is not None and axis in lease.restored_axes:
            self.prefetch_mxfp8_axis(executor, plan, lease, backward=backward)
        if lease and lease.mx_axes and axis in lease.mx_axes:
            physical, ready, quantizer, dtypes = lease.mx_axes.pop(axis)
            lease.consumed = True
        else:
            home = self.acquire_expert_weight_views(lease)
            if self.stream is not None:
                self.stream.wait_stream(torch.npu.current_stream(home[0].device))
            physical, ready, quantizer, dtypes = self._submit_mxfp8_axis(executor, plan, home, axis, layout, None)
        if ready is not None:
            current = torch.npu.current_stream(physical[0].device)
            current.wait_event(ready)
            for tensor in physical:
                tensor.record_stream(current)
        result = []
        for index, dtype in enumerate(dtypes):
            data, scale = physical[2 * index:2 * index + 2]
            result.append(MXFP8Tensor(data.shape, dtype, quantizer=quantizer,
                                      **{f"{axis}_data": data, f"{axis}_scale": scale}))
        return tuple(result)

    @staticmethod
    def exchange_mxfp8_axis(executor, plan, payloads: tuple, slots: int) -> tuple:
        """Pack one expert per wire row and retain the original guest ordering."""
        splits = [value[0].numel() for value in payloads]
        received = sum(plan.weight_recv)
        if plan.any_migration:
            sent = sum(plan.weight_send)
            if not sent:
                packed = payloads[0].new_empty((0, sum(splits)), dtype=torch.uint8)
            elif (getattr(executor, "cache_backward_weights", False)
                  or getattr(executor, "weight_transport", None) == "peer"):
                # Send slots follow wire order. Balanced plans may repeat an expert.
                chunks = [value[row].view(torch.uint8).reshape(-1)
                          for row in plan.send_slots for value in payloads]
                packed = torch.cat(chunks).view(sent, sum(splits))
            else:
                packed = torch.cat([value.view(torch.uint8).index_select(0, plan.send_ids).reshape(
                    sent, width,
                ) for value, width in zip(payloads, splits)], dim=1)
            remote = packed.new_empty((received, sum(splits)))
            work = _exchange_mxfp8_rows(executor, plan, packed, remote)
            guests = remote.split(splits, dim=1)
        else:
            work = None
            guests = (None,) * len(payloads)
        physical, pending = [], []
        end = plan.home_count + received
        for value, guest, width in zip(payloads, guests, splits):
            if slots == plan.home_count:
                physical.append(value)
                continue
            local = value.view(torch.uint8).reshape(plan.home_count, width)
            if work is None and end == slots:
                table = torch.cat((local, guest), dim=0)
            else:
                # Local rows and padding are independent of the HCCL receive.
                table = local.new_empty((slots, width))
                table[:plan.home_count].copy_(local)
                if end < slots:
                    table[end:].zero_()
                if received:
                    pending.append((table[plan.home_count:end], guest))
            physical.append(table.view(value.dtype).reshape(slots, *value.shape[1:]))
        if work is not None:
            work.wait()
        for destination, guest in pending:
            destination.copy_(guest)
        return tuple(physical)

    def borrow_weight_exchange_workspace(
        self, role: str, template: torch.Tensor, elements: int, limit: int
    ) -> torch.Tensor:
        """按需建立有界工作区，在唯一预取流复用，超限使用独立临时存储。

        Args:
            role: 发送或接收工作区；FSDP 自行管理 AG 转换输入。
            template: 决定dtype和device的已有权重。
            elements: 当前规划实际需要的元素数。
            limit: 由专家数与副本容量配置推导的工作区预算，不代表立即申请量。

        Returns:
            足够容纳当前请求的连续视图；超预算请求不改变已有工作区。

        Example:
            预算16行，首次接收1行只申请1行；下次接收3行增长为3行，
            再接收4行增长为6行，后续不超过6行均复用。17行走独立申请。
            步末释放Tensor但记住实际需求4行，下一步首次接收1行直接申请4行。
            所有读写在W按home就绪→打包→A2Av wait→填表顺序提交；
            增长创建新storage，已有权重借用保留的旧视图不会被resize破坏。
        """
        if elements == 0 or elements > limit:
            return template.new_empty(elements)
        demand = max(elements, min(limit, self.weight_workspace_demand.get(role, 0)))
        self.weight_workspace_demand[role] = demand
        buffer = self.weight_workspace.get(role)
        if buffer is not None and (
            buffer.dtype != template.dtype or buffer.device != template.device or buffer.numel() > limit
        ):
            raise ValueError("共享权重工作区要求相同的dtype、device且不超过配置预算")
        if buffer is None or buffer.numel() < elements:
            capacity = demand if buffer is None else min(limit, max(demand, 2 * buffer.numel()))
            buffer = template.new_empty(capacity)
            self.weight_workspace[role] = buffer
        return buffer[:elements]

    def exchange_replica_weights(
        self, executor: Any, plan: ExecutionPlan, gate_up: torch.Tensor, down: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, list]:
        """打包两矩阵交换，临时缓冲保留到ready；例如e0的两组权重只发一次A2Av。"""
        if not plan.any_migration:
            return None, None, []
        gate_up_width, down_width = gate_up.shape[1] * gate_up.shape[2], down.shape[1] * down.shape[2]
        sent, received = sum(plan.weight_send), sum(plan.weight_recv)
        width = gate_up_width + down_width
        packed = None
        if self.stream is not None:
            # Keep transient sends in the stream that packs and consumes them,
            # including oversized packets that bypass the bounded workspace.
            limit = self.weight_send_capacity * width
            packed = self.borrow_weight_exchange_workspace("send", gate_up, sent * width, limit).view(sent, width)
            limit = self.weight_recv_capacity * width
            remote = self.borrow_weight_exchange_workspace("recv", gate_up, received * width, limit).view(
                received, width
            )
        else:
            remote = gate_up.new_empty((received, width))
        packed = pack_expert_rows(gate_up, down, plan.send_ids, out=packed)
        work = dist.all_to_all_single(
            remote, packed, plan.weight_recv, plan.weight_send, group=executor.weight_group, async_op=True
        )
        # 后续组表马上要在 W 流读取 remote，因此此处只建立 W 对 HCCL 的依赖。
        # 主计算流不在这里等待；它直到 consume() 紧邻专家 GMM 时才等待 ready。
        work.wait()
        remote_gate_up = remote[:, :gate_up_width].reshape(received, *gate_up.shape[1:])
        remote_down = remote[:, gate_up_width:].reshape(received, *down.shape[1:])
        return remote_gate_up, remote_down, [packed, remote]

    def acquire_expert_weight_views(self, lease: _WeightLease) -> tuple[torch.Tensor, torch.Tensor]:
        """在真正消费流等待当前ready；例如已预取K6无需再执行AG或EP。"""
        if lease.slot is None:
            raise RuntimeError("The retained MXFP8 lease has no high-precision home table")
        if self.stream is not None:
            current = torch.npu.current_stream()
            current.wait_event(lease.ready)
            # 表在 W 分配、由 C 读取；等待 ready 保证数据就绪，record_stream 保护存储生命周期。
            lease.gate_up.record_stream(current)
            lease.down.record_stream(current)
        lease.consumed = True
        return lease.gate_up, lease.down

    def release_expert_weight_lease(self, lease: _WeightLease) -> None:
        """最后一次GMM读取排队后退役，下一写者等事件；例如K7槽供K5复用。"""
        if not lease.consumed:
            raise RuntimeError("不能按正常路径归还尚未消费的预取")
        if lease.slot is None:
            return
        if self.stream is not None:
            lease.slot.compute_read_done = torch.npu.Event()
            lease.slot.compute_read_done.record(torch.npu.current_stream())
        lease.slot.key = None
