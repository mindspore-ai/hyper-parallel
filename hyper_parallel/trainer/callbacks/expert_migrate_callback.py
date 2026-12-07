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
"""Optimizer-step orchestration for fixed-slot expert relocation."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from hyper_parallel.distributed.expert_parallel.eplb_context import EPLBContext
from hyper_parallel.components.optim.mixed_precision_optimizer import MixedPrecisionOptimizer
from hyper_parallel.core.dtensor.dtensor import SkipDTensorDispatch
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.muon import Muon


def _optimizer_leaves(optimizer: Any) -> tuple[list, dict]:
    """Resolve existing composition wrappers and optional FP32 master parameter identities."""
    main_params, leaves = {}, []
    for current in optimizer if isinstance(optimizer, list) else [optimizer]:
        # Host Engram exposes its dense wrapper through the existing checkpoint protocol.
        dense = getattr(current, "optimizer_for_dcp", None)
        if callable(dense):
            current = dense()
        if isinstance(current, MixedPrecisionOptimizer):
            main_params.update(current.optimizer_param_by_model_param)
            current = current.optimizer
        if isinstance(current, ChainedOptimizer):
            if current.parameter_views is not None:
                raise ValueError("expert relocation requires unflattened, unsharded optimizer parameters")
            leaves.extend(current.chained_optimizers)
        else:
            leaves.append(current)
    return leaves, main_params


@contextmanager
def _materialized_optimizer_state(optimizer: Any):
    """Reuse checkpoint broadcast/cleanup for distributed optimizer state ownership."""
    leaves, _ = _optimizer_leaves(optimizer)
    distributed = [leaf for leaf in leaves if isinstance(leaf, Muon)]
    try:
        for leaf in distributed:
            # This is the same state materialization used by ChainedOptimizer.state_dict().
            leaf._broadcast_state_fused_for_ckpt()  # pylint: disable=protected-access
        yield
    finally:
        for leaf in distributed:
            leaf.cleanup_synced_state()


def _parameter_owner(parameter: nn.Parameter, optimizer_param: nn.Parameter, leaves: list) -> tuple | None:
    """Find a unique leaf without relying on optimizer/FQN string conventions."""
    matches = [(leaf, group) for leaf in leaves for group in leaf.param_groups
               if any(candidate is optimizer_param for candidate in group["params"])]
    if not matches:
        if parameter.requires_grad:
            raise ValueError("trainable expert parameter is missing from the optimizer")
        return None
    if len(matches) != 1:
        raise ValueError("expert parameter must have exactly one optimizer owner")
    if not isinstance(matches[0][0], (torch.optim.AdamW, AdamW, Muon)):
        raise ValueError("expert parameters require AdamW or Muon for relocation")
    return matches[0]


def _optimizer_signature(leaf: Any, group: dict, state: dict) -> tuple:
    """Compare scalar progress and every optimizer group option before moving expert rows."""
    step = state.get("step", group.get("step", 0))
    if isinstance(step, Tensor):
        if step.numel() != 1:
            raise ValueError("expert relocation requires a scalar optimizer step")
        step = step.item()
    options = tuple(sorted((key, str(value)) for key, value in group.items() if key not in ("params", "step")))
    return type(leaf).__name__, bool(state), step, options


def _parameter_state(parameter: nn.Parameter, leaves: list, main_params: dict) -> tuple[list[Tensor], tuple]:
    """Find a unique optimizer owner and collect whole expert rows with matching state."""
    model = to_local_if_dtensor(parameter)
    optimizer_param = main_params.get(parameter, parameter)
    tensors = [model]
    owner = _parameter_owner(parameter, optimizer_param, leaves)
    if owner is None:
        return tensors, ("frozen",)
    leaf, group = owner
    if isinstance(leaf, Muon) and parameter.shape[1] == 1:
        raise ValueError("expert relocation requires Muon's independent batched-matrix path")
    if group.get("amsgrad", False):
        raise ValueError("expert relocation currently requires AdamW with amsgrad=False")
    if parameter.grad is not None or optimizer_param.grad is not None:
        raise ValueError("clear gradients after optimizer.step() and before expert relocation")
    if optimizer_param is not parameter:
        tensors.append(to_local_if_dtensor(optimizer_param))
    state = leaf.state.get(optimizer_param, {})
    keys = ("momentum_buffer",) if isinstance(leaf, Muon) else ("exp_avg", "exp_avg_sq")
    if state:
        if set(state) - {"step", *keys} or not set(keys) <= set(state):
            raise ValueError("expert relocation requires complete supported optimizer state")
        tensors.extend(to_local_if_dtensor(state[key]) for key in keys)
    return tensors, _optimizer_signature(leaf, group, state)



def _migration_tensors(module: nn.Module, optimizer: Any) -> tuple[list[Tensor], tuple]:
    """Validate full local weights, optional master weights and matching optimizer rows."""
    leaves, main_params = _optimizer_leaves(optimizer)
    local = module.ep_context.local_experts
    tensors, metadata = [], []
    for parameter in (module.gate_up_proj, module.down_proj):
        rows, state = _parameter_state(parameter, leaves, main_params)
        mapping = module.ep_context.expert_mapping
        if mapping is not None and rows[0].device != mapping.device:
            raise ValueError("materialize expert weights on the activation device before relocation")
        expected = (local, *parameter.shape[1:])
        for tensor in rows:
            if tuple(tensor.shape) != expected or tensor.device != rows[0].device or tensor.is_meta:
                raise ValueError(
                    "expert relocation requires materialized full local expert rows and device-local state"
                )
        tensors.extend(rows)
        metadata.append((state, tuple((tuple(row.shape), str(row.dtype), row.device.type) for row in rows)))
    return tensors, tuple(metadata)


class ExpertMigrateCallback:
    """Relocate experts after optimizer updates and gradient clearing.

    Args:
        model: Model containing module-family relocation members.
        optimizer: AdamW/Muon or existing Chained/MixedPrecision composition.
    """

    def __init__(self, model: nn.Module, optimizer: Any) -> None:
        """Collect relocation members without creating communication resources."""
        members = [(name, module) for name, module in model.named_modules()
                   if isinstance(vars(module).get("ep_context"), EPLBContext)]
        self.modules = [module for _, module in members]
        self.module_names = [name for name, _ in members]
        self.optimizer = optimizer
        self.last_step = 0
        owned = set()
        for module in self.modules:
            identities = {id(parameter) for parameter in module.parameters()}
            if owned & identities:
                raise ValueError("expert relocation members cannot share parameter storage")
            owned.update(identities)

    @property
    def enabled(self) -> bool:
        """Return whether any member changes expert ownership."""
        return any(module.ep_context.enable_expert_relocation for module in self.modules)

    def validate_trainer(self, config: Any) -> None:
        """Check supported Trainer combinations before the first training step.

        Args:
            config: Existing Trainer configuration.
        """
        if not self.enabled:
            return
        _optimizer_leaves(self.optimizer)
        if config.optimizer.swap.enabled:
            raise ValueError("expert relocation does not support optimizer state swap")
        if config.checkpoint.save_ckpt and config.checkpoint.is_async:
            raise ValueError("expert relocation currently requires synchronous checkpointing")
        if config.compile.selects_graph_compiler():
            raise ValueError("expert relocation currently requires eager execution")
        for module in self.modules:
            if module.ep_context.enable_expert_relocation:
                _migration_tensors(module, self.optimizer)

    def _relocate(self, module: nn.Module, order: np.ndarray, step: int, reset_history: bool = True) -> None:
        """Collectively validate metadata, stage every state tensor, then commit the new mapping."""
        context = module.ep_context
        tensors, metadata, error = [], (), None
        try:
            tensors, metadata = _migration_tensors(module, self.optimizer)
        except (ValueError, TypeError) as failure:
            error = str(failure)
        signature = (step, tuple(order), tuple(context.expert_mapping.cpu().tolist()), metadata)
        context.validate_collectively(error, signature)
        with torch.no_grad(), SkipDTensorDispatch():
            context.relocate(tensors, order)
        if reset_history:
            context.reset_expert_load()

    def on_step_end(self, step: int) -> None:
        """Update history and apply each member's initial-step/frequency configuration.

        Args:
            step: One-based completed optimizer step, after gradient clearing.
        """
        if isinstance(step, bool) or not isinstance(step, int) or step <= self.last_step:
            raise ValueError("expert migration step must be a strictly increasing positive integer")
        planned = []
        for module in self.modules:
            context = module.ep_context
            if context is None:
                raise ValueError("bind relocation members before calling ExpertMigrateCallback")
            error = "finish all expert backward calls before relocation" if context.pending_forwards else None
            signature = (step, context.enable_expert_relocation, context.expert_relocation_initial_iteration,
                         context.expert_relocation_freq, context.print_expert_load, context.expert_mapping is not None)
            context.validate_collectively(error, signature)
            if context.expert_mapping is None:
                continue
            context.update_expert_load_history()
            if context.print_expert_load:
                context.expert_load_history_cnt = min(context.expert_load_history_cnt, 100)
                context.log_expert_load(step)
            initial = context.expert_relocation_initial_iteration
            due = step >= initial and (step - initial) % context.expert_relocation_freq == 0
            if context.enable_expert_relocation and due:
                planned.append((module, context.planned_order()))
        if planned:
            with _materialized_optimizer_state(self.optimizer):
                for module, order in planned:
                    self._relocate(module, order, step)
        self.last_step = step

    def restore_expert_placement(self) -> None:
        """Restore canonical expert order and matching optimizer rows before standalone serialization."""
        relocated = []
        for module in self.modules:
            context = module.ep_context
            if context is None:
                continue
            error = "finish expert backward before restoring placement" if context.pending_forwards else None
            context.validate_collectively(error, (self.last_step, context.relocated))
            if context.relocated:
                relocated.append(module)
        if relocated:
            with _materialized_optimizer_state(self.optimizer):
                for module in relocated:
                    self._relocate(module, np.arange(module.config.num_experts), self.last_step, reset_history=False)

    def state_dict(self) -> dict:
        """Persist logical load history alongside the Trainer's existing extra state."""
        history = {}
        for name, module in zip(self.module_names, self.modules):
            context = module.ep_context
            load = context.expert_load_history if context is not None else None
            history[name] = {
                "load": (torch.zeros(module.config.num_experts, dtype=torch.float64)
                         if load is None else load.cpu().clone()),
                "count": context.expert_load_history_cnt if context is not None else 0,
            }
        return {"last_step": self.last_step, "history": history}

    def load_state_dict(self, state: dict) -> None:
        """Restore logical observations after canonical weights and optimizer state have loaded.

        Args:
            state: This callback's saved progress/history dictionary.
        """
        step = state["last_step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("invalid expert relocation checkpoint step")
        if set(state["history"]) != set(self.module_names):
            raise ValueError("expert relocation checkpoint module names do not match the model")
        for name, module in zip(self.module_names, self.modules):
            context = module.ep_context
            if context is None or context.relocated:
                raise ValueError("load expert relocation history after binding canonical expert weights")
            local = to_local_if_dtensor(module.gate_up_proj)
            context.map_experts(torch.empty(0, dtype=torch.long, device=local.device))
            saved = state["history"][name]
            load, count = saved["load"], saved["count"]
            if (not isinstance(load, Tensor) or load.shape != (module.config.num_experts,)
                    or not torch.isfinite(load).all() or (load < 0).any()
                    or isinstance(count, bool) or not isinstance(count, int) or count < 0):
                raise ValueError("invalid expert relocation load-history checkpoint")
            context.expert_load_history.copy_(saved["load"])
            context.expert_load_history_cnt = saved["count"]
        self.last_step = step
