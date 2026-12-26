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
"""Step-level MoE monitoring, also callable from an independent training loop."""

from contextlib import contextmanager
from math import prod
from typing import Any, Iterator, Optional

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.core.activation_memory.wrapper import ActivationWrapper
from hyper_parallel.core.utils.communication import _is_tracing_or_compiling, differentiable_all_reduce
from hyper_parallel.components.modules.moe.moe_utils import capture_router_loads, sync_and_update_expert_biases
from hyper_parallel.components.modules.moe.router import GateModule


class MoEMonitorCallback:
    """Callback that automates expert bias updates across all MoE layers.

    Provides a three-layer invocation architecture:

    - **Layer 0**: :func:`sync_and_update_expert_bias` — per-module sync + update
    - **Layer 1**: :meth:`on_step_end` — iterates all MoE layers, calling Layer 0
    - **Layer 2**: :meth:`register` — registers optimizer post-hook for auto-trigger

    Each layer can be used independently; Layer 0 is sufficient for basic usage,
    while Layers 1–2 add convenience for production training loops.

    Args:
        model: The model containing MoE layers to monitor.
        lr: Step size for expert bias updates. Defaults to ``1e-3``.
        tp_group: Tensor parallel process group. Only needed for TP+SP
            (sequence-sharded activations across TP ranks). Standard TP
            does not need this — pass ``None``.
        cp_group: Context parallel process group. Sync across sequence shards.
        dp_group: Data parallel process group. Sync across different samples.
        num_recomputations: Number of forward executions per optimizer step.
            Default ``1``. Set to ``2`` when activation checkpoint is enabled.

    Example:
        >>> # Layer 1: manual trigger in training loop
        >>> callback = MoEMonitorCallback(
        ...     model, lr=1e-3, dp_group=dp_group_info,
        ... )
        >>> for batch in dataloader:
        ...     loss = model(batch)
        ...     loss.backward()
        ...     optimizer.step()
        ...     callback.on_step_end()  # auto-updates all MoE layers
        ...     optimizer.zero_grad()
        >>>
        >>> # Layer 2: auto-trigger via optimizer post-hook
        >>> callback = MoEMonitorCallback(model, lr=1e-3, dp_group=dp_group_info)
        >>> callback.register(optimizer)
        >>> # optimizer.step() now auto-triggers callback.on_step_end()

    Note:
        Sync dimensions use ``dp_group``/``tp_group``/``cp_group`` (not ``ep_group``).
        The adapter reduces unique data and token partition axes. A TP-extended
        dispatch group overlaps those axes and must not be reduced again.
    """

    def __init__(
        self,
        model: "nn.Module",
        lr: float = 1e-3,
        tp_group: Optional[Any] = None,
        cp_group: Optional[Any] = None,
        dp_group: Optional[Any] = None,
        num_recomputations: int = 1,
    ) -> None:
        """Initialize MoEMonitorCallback."""
        self.model = model
        self.lr = lr
        self.tp_group = tp_group
        self.cp_group = cp_group
        self.dp_group = dp_group
        self.num_recomputations = num_recomputations
        self._hook_handle = None
        self._pending_loads = []
        self._bias_gates = tuple(
            m for m in model.modules()
            if isinstance(m, GateModule) and m.enable_expert_bias and m.expert_bias_update_groups
        )

    @property
    def has_bound_bias(self) -> bool:
        """Return whether this model has a public gate with a bound statistics group."""
        return bool(self._bias_gates)

    @contextmanager
    def capture_final_loads(self) -> Iterator[None]:
        """Start an asynchronous sum after the last eager microbatch forward.

        Earlier microbatches have already written their backward counts. Keep
        those counters untouched until the regular post-optimizer bias update.
        """
        self.discard_forward_loads()
        with capture_router_loads() as loads:
            yield
        buckets = {}
        for gate in self._bias_gates:
            if (not gate.training or not gate.enable_expert_bias or gate.frozen_expert_bias
                    or gate.expert_bias_update_rate == 0):
                continue
            groups = gate.expert_bias_update_groups
            if not groups:
                continue
            # Bound Gate axes are orthogonal. Only the complete training world
            # can replace the product of those axes with a single WORLD sum.
            if len(groups) > 1 and groups == gate.dp_groups + gate.sequence_partition_groups:
                width = prod(dist.get_world_size(group) for group in groups)
                if width == dist.get_world_size():
                    groups = (dist.group.WORLD,)
                elif self.dp_group is not None and width == dist.get_world_size(self.dp_group):
                    groups = (self.dp_group,)
            counts = gate.tokens_per_expert
            key = (tuple(groups), counts.device, counts.dtype)
            buckets.setdefault(key, []).append(gate)

        for (groups, _, _), gates in buckets.items():
            # Batch the additions as well as the collective. The backward
            # counters still belong to autograd until the step is consumed.
            counters = [gate.tokens_per_expert for gate in gates]
            local = torch.cat([value.reshape(-1) for value in counters])
            current = [loads.get(id(value)) for value in counters]
            if any(value is not None for value in current):
                local.add_(torch.cat([
                    (value if value is not None else torch.zeros_like(counter)).reshape(-1)
                    for value, counter in zip(current, counters)
                ]))
            packed = local.clone()
            for group in groups[:-1]:
                dist.all_reduce(packed, group=group)
            work = dist.all_reduce(packed, group=groups[-1], async_op=True)
            self._pending_loads.append((work, gates, local, packed))

    def discard_forward_loads(self) -> None:
        """Drain outstanding work without applying a failed or abandoned step."""
        while self._pending_loads:
            work, _, _, _ = self._pending_loads.pop()
            work.wait()

    @torch.no_grad()
    def _finish_forward_loads(self) -> set:
        """Check the speculative counts against actual backward usage before committing."""
        completed = set()
        while self._pending_loads:
            work, gates, local, packed = self._pending_loads.pop()
            work.wait()
            counters = [gate.tokens_per_expert for gate in gates]
            observed = torch.cat([value.reshape(-1) for value in counters])
            torch._assert_async((observed == local).all(), "Expert bias overlap requires all routed outputs in backward")
            for gate, counts, reduced in zip(gates, counters, packed.split([v.numel() for v in counters])):
                counts.copy_(reduced.view_as(counts))
                gate.update_expert_bias(lr=gate.expert_bias_update_rate)
                completed.add(id(gate))
        return completed

    @torch.no_grad()
    def sync_aux_loss_metrics(self) -> None:
        """Sum detached partial metrics across their token groups once per microbatch.

        Call on all participating ranks after forward, before reading distributed
        metrics. Repeated reads and calls without new metrics do not communicate.
        """
        buckets = {}
        routers = []
        for module in self.model.modules():
            if isinstance(module, ActivationWrapper):
                continue
            pending = getattr(module, "pending_aux_metrics", None)
            if not pending:
                continue
            routers.append(module)
            for name, (value, groups) in pending.items():
                key = (groups, value.device, value.dtype)
                buckets.setdefault(key, []).append((module, name, value))

        for (groups, _, _), entries in buckets.items():
            values = torch.stack([value for _, _, value in entries])
            for group in groups:
                if _is_tracing_or_compiling():
                    values = differentiable_all_reduce(values, "sum", group)
                else:
                    dist.all_reduce(values, group=group)
            for (module, name, _), metric in zip(entries, values.unbind()):
                module.last_aux_losses[name] = metric

        for router in routers:
            metrics = tuple(router.last_aux_losses.values())
            router.last_aux_loss = metrics[0] if len(metrics) == 1 else torch.stack(metrics).sum()
            router.pending_aux_metrics.clear()

    @property
    def last_mean_aux_loss(self) -> Optional[torch.Tensor]:
        """Return the mean router metric as an on-device scalar Tensor.

        Keep the mean on-device so graph capture never reads a Python scalar.
        Logging callbacks convert the result only when formatting output.
        Writers detach ``last_aux_loss`` at the source, so the result carries
        no autograd graph in production. Auxiliary loss remains observable
        when expert-bias updates are disabled.
        """
        aux_losses = self.last_aux_losses()
        return torch.stack(aux_losses).mean() if aux_losses else None

    @property
    def last_mean_aux_losses_by_type(self) -> dict[str, torch.Tensor]:
        """Return per-type mean auxiliary loss metrics across local MoE routers."""
        grouped = self.last_aux_losses_by_type()
        return {name: torch.stack(values).mean() for name, values in grouped.items()}

    def last_aux_losses(self) -> list[torch.Tensor]:
        """Return each local router metric once for aggregation across pipeline stages."""
        return [
            module.last_aux_loss
            for module in self.model.modules()
            if not isinstance(module, ActivationWrapper) and getattr(module, "last_aux_loss", None) is not None
        ]

    def last_aux_losses_by_type(self) -> dict[str, list[torch.Tensor]]:
        """Return per-type detached auxiliary loss metrics from local MoE routers."""
        grouped: dict[str, list[torch.Tensor]] = {}
        for module in self.model.modules():
            if isinstance(module, ActivationWrapper):
                continue
            per_type = getattr(module, "last_aux_losses", None)
            if per_type:
                for name, metric in per_type.items():
                    grouped.setdefault(name, []).append(metric)
        return grouped

    def reset_global_aux_loss_trackers(self) -> None:
        """Reset step-level global_aux_loss accumulators for all MoE routers."""
        for module in self.model.modules():
            if isinstance(module, ActivationWrapper):
                continue
            reset = getattr(module, "reset_global_aux_loss_tracker", None)
            if reset is not None:
                reset()

    def on_step_end(self) -> None:
        """Update expert bias and reset global aux-loss trackers for all MoE layers.

        Coalesces ``tokens_per_expert`` all-reduces across compatible routers
        with ``enable_expert_bias=True`` and unconditionally resets
        ``global_aux_loss`` step accumulators on every optimizer step.

        Auxiliary loss is read separately through ``last_mean_aux_loss`` so
        bias updates do not synchronize device scalars for logging each step.
        """
        completed = self._finish_forward_loads()
        moes = [
            module
            for module in self.model.modules()
            if not isinstance(module, ActivationWrapper) and getattr(module, "enable_expert_bias", False)
            and id(module) not in completed
        ]
        if moes:
            sync_and_update_expert_biases(
                moes,
                lr=self.lr,
                tp_group=self.tp_group,
                cp_group=self.cp_group,
                dp_group=self.dp_group,
                num_recomputations=self.num_recomputations,
            )
        self.reset_global_aux_loss_trackers()

    def register(self, optimizer: Any) -> None:
        """Register an optimizer post-hook to auto-trigger :meth:`on_step_end`.

        Uses ``optimizer.register_step_post_hook``.
        The hook fires after each ``optimizer.step()`` call, so that
        expert bias is updated once parameters have been updated. Repeated
        calls replace the existing hook registration.

        Args:
            optimizer: The optimizer instance to register the hook on.

        Raises:
            RuntimeError: If the optimizer does not support step post-hooks.
        """
        if not hasattr(optimizer, "register_step_post_hook"):
            raise RuntimeError(
                "Optimizer does not support register_step_post_hook. "
                "Requires PyTorch 2.0+. Call on_step_end() manually instead."
            )
        self.remove()
        self._hook_handle = optimizer.register_step_post_hook(
            lambda *_: self.on_step_end(),
        )

    def remove(self) -> None:
        """Remove the optimizer post-hook if registered."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
