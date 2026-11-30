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
from typing import Any, Callable

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.expert_parallel.moonep.backends.collective.expert_execution_plan import ExecutionPlan
from hyper_parallel.distributed.expert_parallel.moonep.backends.collective.expert_forward_backward_math import (
    accumulate_grouped_expert_weight_gradients,
    compute_grouped_expert_weight_gradients,
)
from hyper_parallel.distributed.expert_parallel.moonep.device_token_dispatch import DeviceDispatcher
from hyper_parallel.distributed.expert_parallel.moonep.ep_communication_stream import communication_stream
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey


@dataclass
class _WeightTableSlot:
    """Final weights, cached home-prefix views, and independent reader fences."""

    gate_up: torch.Tensor
    down: torch.Tensor
    key: ExecutionKey | None = None
    compute_read_done: Any = None
    home_gate_up: torch.Tensor | None = None
    home_down: torch.Tensor | None = None
    home_layout_key: ExecutionKey | None = None
    home_layout_ready: Any = None
    home_layout_read_done: Any = None


@dataclass
class _WeightLease:
    """当前执行键的槽租约与物化完成事件；例如K6被K7预取后直接命中。"""

    slot: _WeightTableSlot
    gate_up: torch.Tensor
    down: torch.Tensor
    ready: Any
    consumed: bool = False


@dataclass
class _GradientPacket:
    """在梯度通信域等待归并的 BF16 副本梯度；例如 B7 的 e0 贡献。"""

    receive_buffer: torch.Tensor
    send_buffer: torch.Tensor
    plan: ExecutionPlan
    gate_up_shape: torch.Size
    down_shape: torch.Size
    work: Any


def combine_selection_outputs(
    hidden: torch.Tensor, returned: torch.Tensor, scores: torch.Tensor, plan: ExecutionPlan, source_rows: torch.Tensor
) -> torch.Tensor:
    """Restore original token order while preserving FP32 router-weight gradients."""
    if hidden.device.type == "npu" and returned.numel():
        # torch_npu is optional on non-Ascend hosts, so import only for this native route.
        from hyper_parallel.components.functional.moe_token_unpermute import (  # pylint: disable=C0415
            moe_token_unpermute,
        )

        return moe_token_unpermute(
            returned,
            plan.unpermute_indices,
            scores.float().contiguous(),
        ).reshape_as(hidden)
    selected_scores = scores.reshape(-1).index_select(0, plan.dispatch_order)
    weighted = returned * selected_scores[:, None]
    result = torch.zeros_like(hidden.reshape(-1, hidden.shape[-1]), dtype=weighted.dtype)
    return result.index_add(0, source_rows, weighted).to(hidden.dtype).reshape_as(hidden)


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


@torch.no_grad()
def return_home_gradients(
    gate_up: torch.Tensor, down: torch.Tensor, plan: ExecutionPlan, group: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """EP副本梯度求和回归属，不改变FSDP缩放；例如rank1的e0 dW返回rank0。"""
    home_gate_up, home_down, packet = launch_home_gradients(gate_up, down, plan, group, None)
    if packet is not None:
        remote_gate_up, remote_down = wait_home_gradients(packet)
        home_gate_up.index_add_(0, plan.send_ids, remote_gate_up)
        home_down.index_add_(0, plan.send_ids, remote_down)
    return home_gate_up, home_down


@torch.no_grad()
def launch_home_gradients(
    gate_up: torch.Tensor, down: torch.Tensor, plan: ExecutionPlan, group: Any, stream: Any
) -> tuple[torch.Tensor, torch.Tensor, _GradientPacket | None]:
    """返回本地梯度并在现有梯度域流提交 EP 回传；例如 B7 先发出 e0 的 BF16 dW。

    Args:
        gate_up: GMM 产生的 gate/up 专家梯度。
        down: GMM 产生的 down 专家梯度。
        plan: 原前向冻结的专家副本与归属计划。
        group: 专家梯度回传的 EP 通信域。
        stream: 该通信域已有的 collective 流；CPU 测试时为 None。

    Returns:
        可以先交给 autograd 的两份本地 home 梯度，以及等待 FSDP 归并的通信包。
    """
    home_gate_up, home_down = local_home_gradients(gate_up, down, plan)
    packet = launch_replica_gradients(gate_up[plan.home_count :], down[plan.home_count :], plan, group, stream)
    return home_gate_up, home_down, packet


@torch.no_grad()
def launch_replica_gradients(
    gate_up: torch.Tensor, down: torch.Tensor, plan: ExecutionPlan, group: Any, stream: Any
) -> _GradientPacket | None:
    """Return only replica dW; home accumulators never enter the communication payload."""
    if not plan.any_migration:
        return None
    sent = sum(plan.weight_send)
    gate_up_width = gate_up.shape[1] * gate_up.shape[2]
    down_width = down.shape[1] * down.shape[2]
    packed = pack_expert_rows(gate_up, down, None)
    returned = packed.new_empty((sent, gate_up_width + down_width))
    if stream is not None:
        # G 必须在 C 完成打包后读取；通信使用梯度域既有流，避免新增流割裂分配池。
        stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream) if stream is not None else nullcontext():
        if stream is not None:
            # Home accumulation can outlive submission, including its failure path.
            packed.record_stream(stream)
            returned.record_stream(stream)
        with torch.profiler.record_function("moonep::all_to_all_v::gradient_replica"):
            work = dist.all_to_all_single(
                returned, packed, plan.weight_send, plan.weight_recv, group=group, async_op=True
            )
    packet = _GradientPacket(returned, packed, plan, gate_up.shape, down.shape, work)
    return packet


@torch.no_grad()
def wait_home_gradients(packet: _GradientPacket) -> tuple[torch.Tensor, torch.Tensor]:
    """等待梯度域结果并拆出两张专家表；例如 B7 的远程 dW 在 RS 前变为可读。

    Args:
        packet: 待归并队列保活的 BF16 通信包。

    Returns:
        按原 GMM 布局排列的 gate/up 与 down 远程贡献。
    """
    packet.work.wait()
    if packet.receive_buffer.device.type != "cpu":
        stream = torch.get_device_module(packet.receive_buffer.device).current_stream(packet.receive_buffer.device)
        packet.send_buffer.record_stream(stream)
        packet.receive_buffer.record_stream(stream)
    sent = sum(packet.plan.weight_send)
    width = packet.gate_up_shape[1] * packet.gate_up_shape[2]
    gate_up = packet.receive_buffer[:, :width].reshape(sent, *packet.gate_up_shape[1:])
    down = packet.receive_buffer[:, width:].reshape(sent, *packet.down_shape[1:])
    return gate_up, down


def _weight_gradient_rows(
    value: torch.Tensor, order: torch.Tensor | None, begin: int = 0, end: int | None = None
) -> torch.Tensor:
    """Restore only the rows consumed by the next reduction, limiting temporary lifetimes."""
    if order is None:
        return value[begin:end]
    return value.index_select(0, order[begin:end])


def submit_expert_weight_gradients(
    executor: Any,
    resources: Any,
    statistics: Any,
    plan: ExecutionPlan,
    values: tuple[torch.Tensor, ...],
    scheduler: Any,
    order: torch.Tensor | None = None,
    *,
    publish_home_gradient_delivery: Callable,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Use FSDP's FP32 home accumulators while retaining BF16 replica payloads.

    Canonical rows preserve each complete expert reduction across chunks. The
    executor policy is shared with the nonchunk path, including microstep reuse.
    """
    x, intermediate, derivative, du = values
    accumulate_home_grads = scheduler is not None and executor.gradient_owner.uses_accumulated_grad(
        scheduler.hsdp_state
    )
    if accumulate_home_grads:
        extension = executor.gradient_owner
        home_rows = sum(plan.group_counts[: plan.home_count])
        targets = extension.accumulation_buffers(scheduler.hsdp_state)
        boundaries = plan.boundaries[plan.home_count :] - home_rows
        gate_up = compute_grouped_expert_weight_gradients(
            _weight_gradient_rows(x, order, home_rows), _weight_gradient_rows(du, order, home_rows), boundaries
        )
        down = compute_grouped_expert_weight_gradients(
            _weight_gradient_rows(intermediate, order, home_rows),
            _weight_gradient_rows(derivative, order, home_rows),
            boundaries,
        )
        stream = resources.gradient_stream(executor, x.device) if plan.any_migration else None
        packet = launch_replica_gradients(gate_up, down, plan, executor.gradient_group, stream)
        del gate_up, down
        if packet is not None:
            statistics["gradient_exchanges"] += 1
        # Replica dW is independent of home g; submit G before these home GEMMs.
        # Layouts belong to the same gradient extension that owns these buffers.
        for target, (_parameter, transposed), left, right in zip(
            targets, extension._layouts(scheduler.hsdp_state), (x, intermediate), (du, derivative)
        ):
            accumulate_grouped_expert_weight_gradients(
                target,
                _weight_gradient_rows(left, order, 0, home_rows),
                _weight_gradient_rows(right, order, 0, home_rows),
                plan.boundaries[: plan.home_count],
                transposed=transposed,
            )
        publish_home_gradient_delivery(None, packet)
        statistics["home_wgrad_add_calls"] += 2
        return None, None
    down = compute_grouped_expert_weight_gradients(
        _weight_gradient_rows(intermediate, order), _weight_gradient_rows(derivative, order), plan.boundaries
    )
    gate_up = compute_grouped_expert_weight_gradients(
        _weight_gradient_rows(x, order), _weight_gradient_rows(du, order), plan.boundaries
    )
    if scheduler is None:
        result = return_home_gradients(gate_up, down, plan, executor.gradient_group)
    else:
        stream = resources.gradient_stream(executor, gate_up.device) if plan.any_migration else None
        home_gate_up, home_down, packet = launch_home_gradients(gate_up, down, plan, executor.gradient_group, stream)
        if packet is not None:
            statistics["gradient_exchanges"] += 1
        result = publish_home_gradient_delivery((home_gate_up, home_down), packet)
    return result


class CollectiveExpertParameterResources:
    """Own collective weight tables and I/O storage, never invocation identity."""

    def __init__(self, executors: list, statistics: Any) -> None:
        """Describe capacity; device storage is allocated by original first demand."""
        self.bindings, self.statistics = executors, statistics
        self.home_layout_slots = {}
        self.home_layout_stream = None
        self.slots = []
        self.weight_workspace = {}
        self.weight_workspace_demand = {}
        self.weight_workspace_busy = False
        self.planning_graphs = {}
        self.stream = None
        self.device_dispatcher = None
        self.capacity = max(executor.home_count + executor.replica_capacity for executor in executors)
        self.weight_send_capacity = max(executor.home_count for executor in executors)
        self.weight_recv_capacity = max(executor.replica_capacity for executor in executors)

    def gradient_stream(self, executor: Any, device: torch.device) -> Any:
        """复用 EP mesh 的唯一通信流；例如 B7 的 dW 接在其权重与 token 通信之后。"""
        if device.type != "npu":
            return None
        if executor.gradient_group is not executor.weight_group or self.stream is None:
            raise RuntimeError("专家梯度必须复用已初始化的 EP mesh 通信流")
        return self.stream

    @staticmethod
    def wait_gradient_return(packet: _GradientPacket) -> tuple[torch.Tensor, torch.Tensor]:
        """在 FSDP 参数梯度就绪后等通信包；例如 B7 的远程 dW 到达再执行 RS。"""
        return wait_home_gradients(packet)

    def ensure_weight_table_slots(self, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        """首次计算只分配一张最终表；例如 BF16 计算不会按 FSDP 深度预留空槽。"""
        if not self.slots:
            if len({id(executor.weight_group) for executor in self.bindings}) != 1:
                raise ValueError("共享权重表要求所有专家层共用同一 EP 权重通信域")
            self.stream = (
                communication_stream(self.bindings[0].weight_group, gate_up.device)
                if gate_up.device.type == "npu"
                else None
            )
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
        with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
            return _WeightTableSlot(
                gate_up.new_empty((self.capacity, *gate_up.shape[1:])), down.new_empty((self.capacity, *down.shape[1:]))
            )

    def acquire_home_layout_slot(
        self, key: ExecutionKey, gate_up: torch.Tensor, down: torch.Tensor
    ) -> _WeightTableSlot:
        """Reserve a table for layout work or reuse the same pending reservation."""
        self.ensure_weight_table_slots(gate_up, down)
        if key in self.home_layout_slots:
            return self.home_layout_slots[key]
        slot = next((item for item in self.slots if item.key is None), None)
        if slot is None:
            slot = self.allocate_weight_table_slot(self.slots[0].gate_up, self.slots[0].down)
            self.slots.append(slot)
        slot.key = key
        self.home_layout_slots[key] = slot
        return slot

    @torch.no_grad()
    def prepare_home_layout(self, executor: Any, key: ExecutionKey, *, ready_events: tuple = ()) -> None:
        """Normalize restored homes without occupying the EP communication stream.

        Args:
            executor: Expert owner whose native FSDP hooks restored its home views.
            key: Current invocation and parameter version, also used by ``prepare``.
            ready_events: Parameter restoration fences that must precede the copies.

        Note:
            P writes the final table's home prefix. Its next writer waits
            for both W's last packing reader and C's last GMM reader.
            All waits stay on device.
        """
        gate_up, down = executor.read_weights()
        if gate_up.device.type not in ("cpu", "npu") or (gate_up.is_contiguous() and down.is_contiguous()):
            return
        slot = self.acquire_home_layout_slot(key, gate_up, down)
        if slot.home_layout_key == key:
            return
        if gate_up.device.type == 'npu' and self.home_layout_stream is None:
            self.home_layout_stream = torch.npu.Stream(device=gate_up.device)
        if self.home_layout_stream is not None and not ready_events:
            self.home_layout_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.home_layout_stream) if self.home_layout_stream is not None else nullcontext():
            if self.home_layout_stream is not None:
                for event in ready_events:
                    self.home_layout_stream.wait_event(event)
            if self.home_layout_stream is not None and slot.home_layout_read_done is not None:
                self.home_layout_stream.wait_event(slot.home_layout_read_done)
            if self.home_layout_stream is not None and slot.compute_read_done is not None:
                self.home_layout_stream.wait_event(slot.compute_read_done)
            slot.home_gate_up = slot.gate_up[: gate_up.shape[0]]
            slot.home_down = slot.down[: down.shape[0]]
            if self.home_layout_stream is not None:
                gate_up.record_stream(self.home_layout_stream)
                down.record_stream(self.home_layout_stream)
            slot.home_gate_up.copy_(gate_up)
            slot.home_down.copy_(down)
            if self.home_layout_stream is not None:
                slot.home_layout_ready = torch.npu.Event()
                slot.home_layout_ready.record(self.home_layout_stream)
            slot.home_layout_key = key
        self.statistics["home_layout_preparations"] += 1

    def cancel_home_layout(self, key: ExecutionKey) -> None:
        """Cancel a reservation after planning fails, retaining its stream fences.

        Args:
            key: Invocation whose final table has not yet been consumed.
        """
        slot = self.home_layout_slots.pop(key, None)
        if slot is not None:
            slot.key, slot.home_layout_key = None, None

    @torch.no_grad()
    def prepare_expert_weights(
        self, executor: Any, plan: ExecutionPlan, key: ExecutionKey, *, ready_events: tuple = ()
    ) -> _WeightLease:
        """用FSDP已恢复的home视图提交副本交换和组表，消费时才等待ready。"""
        # 原生模块hook或预取post已恢复home；本函数只管理副本和计算表。
        if self.weight_workspace_busy:
            raise RuntimeError("权重工作区仍在提交或上次物化失败，不能覆盖可能在途的EP输入")
        gate_up, down = executor.read_weights()
        slot = self.acquire_home_layout_slot(key, gate_up, down)
        if not (gate_up.is_contiguous() and down.is_contiguous()) and slot.home_layout_key != key:
            self.prepare_home_layout(executor, key, ready_events=ready_events)
        self.home_layout_slots.pop(key, None)
        self.weight_workspace_busy = self.stream is not None
        slot.key = key
        if self.stream is not None and not ready_events:
            self.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.stream) if self.stream is not None else nullcontext():
            if ready_events:
                stream = self.stream or torch.get_device_module(gate_up.device).current_stream(gate_up.device)
                for event in ready_events:
                    stream.wait_event(event)
            if slot.compute_read_done is not None:
                self.stream.wait_event(slot.compute_read_done)
            gate_up, down = executor.read_weights()
            self.ensure_weight_table_slots(gate_up, down)
            prepared = slot.home_layout_key == key
            source_gate_up, source_down = (slot.home_gate_up, slot.home_down) if prepared else (gate_up, down)
            sending = sum(plan.weight_send) > 0
            # Only senders need normalized inputs before entering the collective.
            # Receivers can cover P's remaining work with the incoming transfer.
            if prepared and self.stream is not None:
                # P owns the scratch; protect W's readers even if a later launch fails.
                source_gate_up.record_stream(self.stream)
                source_down.record_stream(self.stream)
            if prepared and sending and self.stream is not None:
                self.stream.wait_event(slot.home_layout_ready)
            with torch.profiler.record_function("moonep::ep_weight_exchange"):
                remote_gate_up, remote_down, keepalive = self.exchange_replica_weights(
                    executor, plan, source_gate_up if sending else gate_up, source_down if sending else down
                )
            if prepared and not sending and self.stream is not None:
                self.stream.wait_event(slot.home_layout_ready)
            active = len(plan.group_counts)
            target_gate_up, target_down = slot.gate_up[:active], slot.down[:active]
            if not prepared:
                target_gate_up[: plan.home_count].copy_(source_gate_up)
                target_down[: plan.home_count].copy_(source_down)
            if sum(plan.weight_recv):
                target_gate_up[plan.home_count :].copy_(remote_gate_up)
                target_down[plan.home_count :].copy_(remote_down)
            ready = None
            if self.stream is not None:
                if not prepared:
                    gate_up.record_stream(self.stream)
                    down.record_stream(self.stream)
                ready = torch.npu.Event()
                ready.record(self.stream)
            if prepared:
                slot.home_layout_read_done = ready
        # Exchange scratch has only EP readers, all ordered before ready.
        # Retaining it until C consumes the table would pin prefetch-depth copies.
        del keepalive
        lease = _WeightLease(slot, target_gate_up, target_down, ready)
        self.weight_workspace_busy = False
        return lease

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
            if elements > limit:
                self.statistics["weight_workspace_oversized"] += 1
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
            self.statistics["weight_workspace_allocations"] += 1
            self.statistics["weight_workspace_peak_bytes"] = max(
                self.statistics["weight_workspace_peak_bytes"],
                sum(value.numel() * value.element_size() for value in self.weight_workspace.values()),
            )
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
        # 精确包住 collective 提交；在 ASCEND_PROFILER_OUTPUT 的 CPU 轨道中，
        # HcclAlltoAllV 会嵌套于此标记，并通过 HostToDevice 箭头对应设备通信。
        with torch.profiler.record_function("moonep::all_to_all_v::weight_replica"):
            work = dist.all_to_all_single(
                remote, packed, plan.weight_recv, plan.weight_send, group=executor.weight_group, async_op=True
            )
        # 后续组表马上要在 W 流读取 remote，因此此处只建立 W 对 HCCL 的依赖。
        # 主计算流不在这里等待；它直到 consume() 紧邻专家 GMM 时才等待 ready。
        work.wait()
        self.statistics["weight_exchanges"] += 1
        remote_gate_up = remote[:, :gate_up_width].reshape(received, *gate_up.shape[1:])
        remote_down = remote[:, gate_up_width:].reshape(received, *down.shape[1:])
        return remote_gate_up, remote_down, [packed, remote]

    def acquire_expert_weight_views(
        self, executor: Any, plan: ExecutionPlan, lease: _WeightLease
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """在真正消费流等待当前ready；例如已预取K6无需再执行AG或EP。"""
        del executor, plan  # NF needs only the concrete table lease at this boundary.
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
        if self.stream is not None:
            lease.slot.compute_read_done = torch.npu.Event()
            lease.slot.compute_read_done.record(torch.npu.current_stream())
        lease.slot.key = None
        lease.slot.home_layout_key = None

    @property
    def workspace(self) -> Any:
        """Expose the dispatcher's current window without duplicating mutable state."""
        dispatcher = getattr(self, "device_dispatcher", None)
        return None if dispatcher is None else dispatcher.workspace

    def initialize_dispatch(self, executor: Any, hidden: torch.Tensor) -> None:
        """Share the native FD window without changing replica W/G stream ownership."""
        if self.device_dispatcher is None:
            self.device_dispatcher = DeviceDispatcher()
        self.device_dispatcher.initialize(
            executor.group, executor.ranks, hidden, communication_stream(executor.group, hidden.device)
        )

    def close(self) -> None:
        """Release the optional FD window after Service has validated all owners."""
        if self.device_dispatcher is not None:
            self.device_dispatcher.close()
