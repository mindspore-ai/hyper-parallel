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
"""HSDP scheduler"""
import functools
import inspect
import weakref
from collections import deque
from contextlib import nullcontext
from itertools import chain
from typing import Any, Callable, List, Mapping, Optional, ParamSpec, Protocol, Tuple, TypeVar, Union

import torch
from torch import nn
from torch.autograd import Variable
from torch.utils._pytree import tree_flatten, tree_unflatten

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.hsdp_utils import (
    FSDPSchedulerState,
    get_managed_modules_parameters,
)
from hyper_parallel.core.fully_shard.utils import (
    CommFusionPolicy,
    SourceShardMetaInfo,
    apply_to_tensors,
    cast_fp_tensor,
    parameters_dict,
    profiler_record,
)
from hyper_parallel.tools.logging import get_logger

logger = get_logger("FSDP")

nn.Module = nn.Module


_P = ParamSpec("_P")
_R = TypeVar("_R")


class FSDPAllGatherExtension(Protocol):
    """Notify consumers during FSDP-owned parameter restoration."""

    def fsdp_pre_forward(self, state: Any, args: tuple, kwargs: dict) -> None:
        """Optionally inspect cast forward inputs before restoring parameters."""

    def fsdp_pre_all_gather(self, state: Any) -> None:
        """Observe submission of an actual parameter all-gather."""

    def fsdp_post_unshard(self, state: Any) -> None:
        """Consume complete parameters, including restores that reuse them."""


def _dynamo_disable(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Disable Dynamo tracing while an FSDP runtime hook executes."""

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        return torch._dynamo.disable(
            func,
            recursive=True,
        )(*args, **kwargs)

    return wrapper


class ParamGroupCommCtx:
    """Track the in-flight parameter-group communication for one module tree."""

    def __init__(self) -> None:
        self.pre_param_group = None
        self.all_reduce_param_group = None
        self.comm_handle = None


class HSDPSchedulerContext:
    """Share scheduler and backward-pipeline state within one HSDP module tree."""

    def __init__(self) -> None:
        """Initialize bookkeeping and communication queues for a module tree."""
        self.is_last_backward: bool = True
        self.root_module = None
        # Compile tracing may enter the root more than once; initialize shared
        # parameter state only on the first real forward.
        self.lazy_init_done: bool = False
        self.root_bp_state = False
        self.post_backward_final_callback_queued = False
        self.defer_grad_finalize = False
        # all_hsdp_schedulers (for one module tree structure), deduplicated at
        # registration time because ``fully_shard`` may be given a module list
        # whose modules share one scheduler.
        self.all_hsdp_schedulers = []
        # Parameter FQNs are initialized once after all schedulers share this context.
        self._param_fqn_initialized = False
        self.all_gather_post_stream = None
        # Each queue entry normally belongs to one non-fused unit, including empty units.
        # Configuration and queues are shared by the entire module tree.
        self.reduce_interval: int = 1
        self.pre_reduce_scatter_params = deque()
        self.pre_all_reduce_params = []
        self.pre_direct_all_reduce_grads = []
        self.pre_all_reduce_groups = deque()
        self.pending_all_reduce_groups = []
        self.param_group_comm_ctx = ParamGroupCommCtx()

    def merge_reduce_scatter_tail(self) -> None:
        """Keep the last two entries in one batch for the next PP backward."""
        if len(self.pre_reduce_scatter_params) < 2:
            return
        params = self.pre_reduce_scatter_params.pop()
        groups = self.pre_all_reduce_groups.pop()
        self.pre_reduce_scatter_params[-1].extend(params)
        self.pre_all_reduce_groups[-1].extend(groups)


def _resolve_module_hook(reference):
    """Resolve a cached weak method without extending its module's lifetime."""
    if reference is None:
        return None
    hook = reference()
    if hook is None:
        raise RuntimeError("FSDP module hook owner was released before its unit")
    return hook


class HSDPSchedulerV2:
    """HSDPScheduler is used to scheduler hsdp"""

    def __init__(
        self,
        cell: Union[nn.Module, Tuple[nn.Module, ...]],
        mesh,
        reshard_after_forward,
        shard_placement_fn,
        mp_policy,
        offload_policy,
        ignored_params,
        replicate_params,
        device,
        comm_fusion,
        comm_fusion_zero_copy=False,
        source_shard_infos: Optional[Mapping[nn.Parameter, SourceShardMetaInfo]] = None,
    ):
        """init hsdp scheduler.

        Args:
            cell: A single module or tuple of modules to manage as one FSDP unit.
            mesh: Explicit data-parallel device mesh.
            reshard_after_forward: Whether to reshard parameters after forward.
            shard_placement_fn: Optional function selecting the parameter shard dimension.
            mp_policy: Mixed-precision policy.
            offload_policy: Parameter offload policy.
            ignored_params: Parameters excluded from fully_shard management.
            replicate_params: Managed parameters that remain replicated.
            device: Target device for parameters.
            comm_fusion: Communication fusion configuration.
            comm_fusion_zero_copy: Whether fused communication writes into views.
            source_shard_infos: Optional per-parameter TP/EP source metadata.
        """
        self.modules = (cell,) if isinstance(cell, nn.Module) else tuple(cell)
        self.cell = self.modules[0]
        self.mesh: DeviceMesh = mesh
        self.shard_placement_fn = shard_placement_fn
        self.mp_policy = mp_policy
        self.offload_policy = offload_policy
        self.comm_fusion_policy = CommFusionPolicy(comm_fusion, comm_fusion_zero_copy)
        self.ignored_params = ignored_params
        self.replicate_params = replicate_params
        self.device = device
        self.reshard_after_forward = reshard_after_forward
        self.source_shard_infos = source_shard_infos
        self.scheduler_state = None
        self.forward_prefetch_cells = []
        self.backward_prefetch_cells = []
        self._backup_forward_fetch = None
        self._pre_reduce_hook = None
        # Flag to identify root module.
        self._is_root = True
        # module and its all sub-modules share one same 'HSDPSchedulerContext'
        self.scheduler_ctx = HSDPSchedulerContext()
        # When ``fully_shard`` is given multiple root modules, forward pre/post hooks coordinate
        # so unshard / PostBackward / reshard run once per forward (aligned with PyTorch FSDP2).
        self._fsdp_group_post_pending: Optional[set] = set() if len(self.modules) > 1 else None
        self._new_cell_state()
        self._module_pre_forward_hook = None
        self._module_pre_reduce_hook = None
        self._discover_module_hooks()
        self._register_hooks()

    def _new_cell_state(self):
        """Create the HSDP state that owns this scheduler's managed parameters."""
        # Imported lazily: ``state`` pulls in ``param_group``, which imports this
        # module for ``ParamGroupCommCtx``.
        from hyper_parallel.core.fully_shard.hsdp_state import (  # pylint: disable=C0415
            HSDPStateV2,
        )

        self.hsdp_state = HSDPStateV2(
            self.modules,
            self.mesh,
            self.shard_placement_fn,
            self.comm_fusion_policy,
            self.mp_policy,
            self.offload_policy,
            self.ignored_params,
            self.replicate_params,
            self.scheduler_ctx,
            self.device,
            source_shard_infos=self.source_shard_infos,
        )

    def _discover_module_hooks(self) -> None:
        """Discover enabled unit-root hooks and reject swallowed child providers."""
        state = self.hsdp_state
        state._owning_scheduler_ref = weakref.ref(self)
        state._module_post_unshard_hook = None
        owners = {}
        for param in state.hsdp_params:
            param._owning_scheduler_ref = weakref.ref(self)
            info = param._module_info
            for owner in (info.module, *info.shared_modules):
                if getattr(owner, "fsdp_lifecycle_hooks_enabled", False):
                    owners[id(owner)] = owner
        enabled_roots = [owner for owner in self.modules if getattr(owner, "fsdp_lifecycle_hooks_enabled", False)]
        if owners and (len(self.modules) != 1 or any(owner is not self.cell for owner in owners.values())):
            raise ValueError("enabled expert lifecycle providers must form an independent FSDP unit")
        if not enabled_roots:
            return
        if len(self.modules) != 1 or len(enabled_roots) != 1:
            raise ValueError("module lifecycle hooks require an independent single-root FSDP unit")
        owner = enabled_roots[0]
        for name, arguments, target, attribute in (
            ("fsdp_pre_forward", (state, (), {}), self, "_module_pre_forward_hook"),
            ("fsdp_post_unshard", (state,), state, "_module_post_unshard_hook"),
            ("fsdp_pre_reduce", (state,), self, "_module_pre_reduce_hook"),
        ):
            hook = getattr(owner, name, None)
            if not callable(hook):
                raise ValueError(f"enabled FSDP module must implement {name}")
            try:
                inspect.signature(hook).bind(*arguments)
            except TypeError as error:
                raise ValueError(f"invalid module hook signature: {name}") from error
            setattr(target, attribute, weakref.WeakMethod(hook))

    def _register_hooks(self):
        """Register the forward and backward hooks driving shard/unshard."""
        self._register_forward_backward_hooks()

    def _get_managed_params(self):
        """Return deduplicated parameters from all managed modules."""
        return get_managed_modules_parameters(self.modules, self.ignored_params)

    def set_reshard_after_forward(self, reshard_after_forward: bool) -> None:
        """Set reshard_after_forward flag.

        Args:
            reshard_after_forward: Whether to reshard parameters after forward.
        """
        if not isinstance(reshard_after_forward, bool):
            raise ValueError(f"reshard_after_forward should be a bool, got {type(reshard_after_forward)}")
        self.reshard_after_forward = reshard_after_forward

    def set_reshard_after_backward(self, reshard_after_backward: bool) -> None:
        """Set reshard_after_backward flag.

        Args:
            reshard_after_backward: Whether to reshard after backward completes.
        """
        if not isinstance(reshard_after_backward, bool):
            raise ValueError(f"reshard_after_backward should be a bool, got {type(reshard_after_backward)}")
        if self.hsdp_state is not None:
            self.hsdp_state.reshard_after_backward = reshard_after_backward

    def set_requires_all_reduce(self, requires_all_reduce: bool) -> None:
        """Set requires_all_reduce flag.

        Args:
            requires_all_reduce: Whether this unit participates in all-reduce.
        """
        if not isinstance(requires_all_reduce, bool):
            raise ValueError(f"requires_all_reduce should be a bool, got {type(requires_all_reduce)}")
        if self.hsdp_state is not None:
            self.hsdp_state.set_requires_all_reduce(requires_all_reduce)

    @_dynamo_disable
    def reset_iter_state(self) -> None:
        """Reset scheduler bookkeeping after a completed iteration."""
        self.scheduler_ctx.root_bp_state = False
        self.scheduler_ctx.post_backward_final_callback_queued = False
        self.scheduler_ctx.pre_direct_all_reduce_grads.clear()
        self.scheduler_ctx.param_group_comm_ctx.pre_param_group = None
        self.scheduler_ctx.param_group_comm_ctx.all_reduce_param_group = None
        self.scheduler_ctx.param_group_comm_ctx.comm_handle = None
        self.scheduler_state = None
        if self._fsdp_group_post_pending is not None:
            self._fsdp_group_post_pending.clear()
        self._restore_forward_prefetch_after_recompute()
        self.hsdp_state.reset_iter_state()

    def abort_iter_state(self) -> None:
        """Discard an interrupted iteration after the device has been stopped.

        The recovery coordinator must first abort outstanding device work
        and park the training thread. Unlike ordinary finalization this
        path never waits on a failed collective, reads an unsharded buffer,
        or replaces a persistent sharded parameter.
        """
        state = self.hsdp_state
        self.reset_iter_state()
        for param in state.hsdp_params:
            param.sharded_param.grad = None
            if hasattr(param.sharded_param, "main_grad"):
                param.sharded_param.main_grad = None
            param._setattr_on_modules(param.sharded_param)
            # Avoid to_sharded(): a failure before the first all-gather may
            # leave unsharded_param_buffers empty.
            if param.unsharded_param_buffers and param.unsharded_param_buffers[0] is not param._sharded_param_data:
                param.free_unsharded_param()
            param.sharded_state = type(param.sharded_state).SHARDED
        state.is_shard = True

    def set_requires_grad_sync(self, requires_grad_sync: bool) -> None:
        """Set flag controlling whether gradients are synchronized.

        Args:
            requires_grad_sync: When True, enable grad sync for this scheduler.
        """
        if not isinstance(requires_grad_sync, bool):
            raise ValueError(f"requires_grad_sync should be a bool, got {type(requires_grad_sync)}")
        self.hsdp_state.set_requires_grad_sync(requires_grad_sync)

    def lazy_init(self) -> None:
        """Register the module tree and initialize its sharded states once."""
        if self.scheduler_ctx.defer_grad_finalize and self.scheduler_ctx.reduce_interval != 1:
            raise ValueError("Deferred gradient finalization requires reduce_interval=1")
        if self.scheduler_ctx.lazy_init_done:
            return
        # HSDPModule imports the scheduler to implement its public API.
        from hyper_parallel.core.fully_shard.api import HSDPModule  # pylint: disable=import-outside-toplevel
        # Share the root context and register each unit's module name once.
        if self.scheduler_ctx.root_module is None:
            tree_ctx = self.scheduler_ctx
            tree_ctx.root_module = self.cell
            registered_schedulers = set()
            for module_name, module in tree_ctx.root_module.named_modules():
                if not isinstance(module, HSDPModule):
                    continue
                submod_scheduler = module.hsdp_scheduler
                if submod_scheduler is None or submod_scheduler in registered_schedulers:
                    continue
                registered_schedulers.add(submod_scheduler)
                if submod_scheduler.scheduler_ctx is not tree_ctx:
                    if submod_scheduler.scheduler_ctx.root_module is not None:
                        raise ValueError("HSDP scheduler already belongs to another initialized module tree")
                    submod_scheduler.scheduler_ctx = tree_ctx
                    submod_scheduler.hsdp_state.scheduler_ctx = tree_ctx
                    if submod_scheduler.hsdp_state.param_group is not None:
                        submod_scheduler.hsdp_state.param_group.comm_ctx = tree_ctx.param_group_comm_ctx
                submod_scheduler._is_root = submod_scheduler is self  # pylint: disable=protected-access
                submod_scheduler.hsdp_state.module_name = module_name
                tree_ctx.all_hsdp_schedulers.append(submod_scheduler)
        # Initialize parameter names and reset sharded state.
        self._init_params_fqn()
        self._lazy_init_all_states()
        self.scheduler_ctx.lazy_init_done = True

    def _hsdp_forward_pre_hook(self, unused_cell, args, kwargs):
        """Forward pre hook to unsharded parameter for forward process."""
        logger.debug("hook=forward_pre enter module=%s", self.hsdp_state)
        if self.scheduler_state == FSDPSchedulerState.PRE_BACKWARD:
            extension = self.hsdp_state.all_gather_extension
            prepare = _resolve_module_hook(getattr(self, "_module_pre_forward_hook", None))
            if prepare is None:
                prepare = getattr(extension, "fsdp_pre_forward", None)
            if prepare is not None:
                prepare(self.hsdp_state, args, kwargs)
                self.hsdp_state.complete_unshard()
            logger.debug("hook=forward_pre skip module=%s reason=pre_backward", self.hsdp_state)
            return args, kwargs
        if self.scheduler_ctx.root_bp_state:
            self._disable_forward_prefetch_for_recompute()
        self.lazy_init()
        self.scheduler_state = FSDPSchedulerState.PRE_FORWARD
        if self.mp_policy.cast_forward_inputs and self.mp_policy.param_dtype:
            cast_fn = functools.partial(cast_fp_tensor, self.mp_policy.param_dtype)
            args = apply_to_tensors(cast_fn, args)
            kwargs = apply_to_tensors(cast_fn, kwargs)
        extension = self.hsdp_state.all_gather_extension
        prepare = _resolve_module_hook(getattr(self, "_module_pre_forward_hook", None))
        if prepare is None:
            prepare = getattr(extension, "fsdp_pre_forward", None)
        if prepare is not None:
            prepare(self.hsdp_state, args, kwargs)
        with profiler_record(f"pre_forward unshard:{self.hsdp_state.module_name}"):
            logger.debug("hook=forward_pre action=unshard module=%s", self.hsdp_state)
            if self.scheduler_ctx.root_bp_state:
                self.hsdp_state.unshard(phase="backward")
            else:
                self.hsdp_state.unshard()
        for prefetch_cell in self.forward_prefetch_cells:
            prefetch_state = prefetch_cell.hsdp_scheduler.hsdp_state
            with profiler_record(f"pre_forward prefetch:" f"{prefetch_state.module_name}"):
                logger.debug(
                    "hook=forward_pre action=prefetch module=%s target=%s",
                    self.hsdp_state,
                    prefetch_state,
                )
                prefetch_state.prefetch()
        for prefetch_cell in self.forward_prefetch_cells:
            prefetch_cell.hsdp_scheduler.hsdp_state.complete_prefetch()
        return args, kwargs

    def _lazy_init_all_states(self):
        if self._is_root and self.scheduler_ctx.root_module is not None:
            for submod_scheduler in self.scheduler_ctx.all_hsdp_schedulers:
                hsdp_state = submod_scheduler.hsdp_state
                if hsdp_state:
                    hsdp_state.lazy_init()

    def _init_params_fqn(self):  # pylint: disable=W0212
        if not self._is_root or self.scheduler_ctx.root_module is None:
            return
        if self.scheduler_ctx._param_fqn_initialized:  # pylint: disable=protected-access
            return
        # Build a map from original (sharded) parameter tensor to its HSDPParam wrapper.
        param_to_hsdp_param = {}
        for submod_scheduler in self.scheduler_ctx.all_hsdp_schedulers:
            hsdp_state = submod_scheduler.hsdp_state
            if hsdp_state is None:
                continue
            for hsdp_param in hsdp_state.hsdp_params:
                orig_param = hsdp_param.sharded_param
                # Shared parameters: keep only the first mapping to preserve the
                # first-seen FQN (consistent with the deduplication in _init_hsdp_params).
                if orig_param not in param_to_hsdp_param:
                    param_to_hsdp_param[orig_param] = hsdp_param

        # Walk the full parameter tree and assign FQNs; skip params already seen
        # (shared-parameter deduplication: first name wins).
        visited_params = set()
        for param_name, parameter in parameters_dict(self.scheduler_ctx.root_module):
            if parameter in visited_params:
                continue
            visited_params.add(parameter)
            hsdp_param = param_to_hsdp_param.get(parameter)
            if hsdp_param is not None:
                hsdp_param._param_fqn = param_name  # pylint: disable=W0212
        self.scheduler_ctx._param_fqn_initialized = True  # pylint: disable=protected-access

    # pylint: disable=W0613, R1710
    def _hsdp_forward_hook(self, cell, inputs, outputs):
        """Forward hook to shard parameter for saving memory."""
        logger.debug("hook=forward enter module=%s", self.hsdp_state)
        if self.scheduler_state == FSDPSchedulerState.PRE_BACKWARD:
            logger.debug("hook=forward skip module=%s reason=pre_backward", self.hsdp_state)
            return
        self.scheduler_state = FSDPSchedulerState.FORWARD
        if self.reshard_after_forward:
            with profiler_record(f"forward reshard:{self.hsdp_state.module_name}"):
                logger.debug("hook=forward action=reshard module=%s", self.hsdp_state)
                self.hsdp_state.shard()
        if self.mp_policy.output_dtype is not None:
            outputs = apply_to_tensors(
                functools.partial(cast_fp_tensor, self.mp_policy.output_dtype),
                outputs,
            )
        return outputs

    # pylint: disable=W0613
    def _hsdp_backward_pre_hook(self, cell, grad_outputs):
        """Backward pre hook to unsharded parameter for backward process."""
        logger.debug("hook=backward_pre enter module=%s", self.hsdp_state)
        self.scheduler_state = FSDPSchedulerState.PRE_BACKWARD
        with profiler_record(f"pre_backward unshard:{self.hsdp_state.module_name}"):
            logger.debug("hook=backward_pre action=unshard module=%s", self.hsdp_state)
            self.hsdp_state.unshard(phase="backward")
        for prefetch_cell in self.backward_prefetch_cells:
            prefetch_state = prefetch_cell.hsdp_scheduler.hsdp_state
            with profiler_record(f"pre_backward prefetch:" f"{prefetch_state.module_name}"):
                logger.debug(
                    "hook=backward_pre action=prefetch module=%s target=%s",
                    self.hsdp_state,
                    prefetch_state,
                )
                prefetch_state.prefetch(phase="backward")

        for prefetch_cell in self.backward_prefetch_cells:
            prefetch_cell.hsdp_scheduler.hsdp_state.complete_prefetch()

    # pylint: disable=W0613
    def _hsdp_backward_hook(self, cell, grad_inputs, grad_outputs):
        """Backward hook to shard parameter for optimizer process or saving memory."""
        logger.debug("hook=backward_hook enter module=%s", self.hsdp_state)
        self.scheduler_state = FSDPSchedulerState.BACKWARD
        with profiler_record(f"post_backward:{self.hsdp_state.module_name}"):
            logger.debug("hook=backward_hook action=post_backward module=%s", self.hsdp_state)
            # An empty root would consume a child's tail without issuing its own work.
            if not self.scheduler_ctx.defer_grad_finalize or self.hsdp_state.hsdp_params:
                module_hook = _resolve_module_hook(getattr(self, "_module_pre_reduce_hook", None))
                delivery = module_hook if module_hook is not None else self._pre_reduce_hook
                reduction_context = None
                if delivery is not None:
                    with torch.profiler.record_function("fsdp::gradient_delivery"):
                        reduction_context = delivery(self.hsdp_state)
                with nullcontext() if reduction_context is None else reduction_context:
                    self.hsdp_state.post_backward()
        if self._fsdp_group_post_pending is not None:
            self._fsdp_group_post_pending.clear()

    # pylint: disable=W0613
    @staticmethod
    def _grouped_forward_pre_hook_skip(cell, args, kwargs) -> None:
        """Return value when grouped pre-forward should not run (first module already did).

        ``nn.Module`` pre-hooks use ``None`` for a no-op.
        """
        return None

    @staticmethod
    def _grouped_forward_post_hook_skip(outputs) -> None:
        """Return value when grouped post-forward is deferred to a later module.

        ``nn.Module`` forward hooks use ``None`` for a no-op.
        """
        return None

    @_dynamo_disable
    def _grouped_forward_pre_hook(self, cell, args, kwargs):
        """Run FSDP pre-forward only for the first module in the group (PyTorch FSDP2-aligned)."""
        pending = self._fsdp_group_post_pending
        if pending is None:
            return self._forward_pre_hook(cell, args, kwargs)
        if len(pending) == 0:
            pending.update(self.modules)
            return self._forward_pre_hook(cell, args, kwargs)
        return self._grouped_forward_pre_hook_skip(cell, args, kwargs)

    def _make_grouped_forward_post_hook(self, mod):
        """Build post-forward hook: last module in the group runs reshard + output backward hooks."""

        def grouped_post_hook(cell, inputs, outputs):
            pending = self._fsdp_group_post_pending
            if pending is None:
                return self._forward_hook(cell, inputs, outputs)
            pending.discard(mod)
            if len(pending) == 0:
                return self._forward_hook(cell, inputs, outputs)
            return self._grouped_forward_post_hook_skip(outputs)

        return grouped_post_hook

    def set_forward_prefetch_cells(self, hsdp_cell_list: List[Any]) -> None:
        """Set cells prefetched during forward.

        Args:
            hsdp_cell_list: HSDP cells to prefetch ahead of forward.
        """
        self.forward_prefetch_cells = hsdp_cell_list

    def set_backward_prefetch_cells(self, hsdp_cell_list: List[Any]) -> None:
        """Set cells prefetched during backward.

        Args:
            hsdp_cell_list: HSDP cells to prefetch ahead of backward.
        """
        self.backward_prefetch_cells = hsdp_cell_list

    def _disable_forward_prefetch_for_recompute(self) -> None:
        """Temporarily disable forward prefetch during activation recompute."""
        self._backup_forward_fetch = self.forward_prefetch_cells
        self.forward_prefetch_cells = []

    def _restore_forward_prefetch_after_recompute(self) -> None:
        """Restore the saved forward prefetch list after activation recompute."""
        if self._backup_forward_fetch is None:
            return
        self.forward_prefetch_cells = self._backup_forward_fetch
        self._backup_forward_fetch = None

    def _register_post_backward_hook(self, args, kwargs):
        """Wrap forward args/kwargs through PostBackwardFunction to register backward hook."""
        if not torch.is_grad_enabled():
            return args, kwargs
        args_list, args_spec = tree_flatten(args)
        kwargs_list, kwargs_spec = tree_flatten(kwargs)
        args_kwargs_list = list(args_list) + list(kwargs_list)
        inp_tensor_indices: List[int] = []
        inp_tensors: List[torch.Tensor] = []
        for i, obj in enumerate(args_kwargs_list):
            if torch.is_tensor(obj) and obj.requires_grad:
                inp_tensor_indices.append(i)
                inp_tensors.append(obj)
        if len(inp_tensors) == 0:
            return args, kwargs  # no tensors that require gradients
        processed_tensors = PostBackwardFunction.apply(self, *inp_tensors)
        for inp_tensor_idx, processed_tensor in zip(inp_tensor_indices, processed_tensors):
            args_kwargs_list[inp_tensor_idx] = processed_tensor
        args_list = args_kwargs_list[: len(args_list)]
        kwargs_list = args_kwargs_list[len(args_list) :]
        args = tree_unflatten(args_list, args_spec)
        kwargs = tree_unflatten(kwargs_list, kwargs_spec)
        return args, kwargs

    @_dynamo_disable
    def _forward_pre_hook(self, cell, args, kwargs):
        """Execute forward pre hook and set up backward hook."""
        args, kwargs = self._hsdp_forward_pre_hook(cell, args, kwargs)
        return self._register_post_backward_hook(args, kwargs)

    def _register_backward_pre_hook(self, outputs) -> None:
        """Register gradient hooks on all requires-grad outputs to trigger backward pre hook."""
        flat_outputs, _ = tree_flatten(outputs)
        for output in flat_outputs:
            if isinstance(output, torch.Tensor) and output.requires_grad:
                handle_ref = [None]
                # pylint: disable=C0103, W0102

                def wrapper_for_backward_pre_hook(grad, _handle_ref=handle_ref):
                    """Remove this hook after it fires to prevent accmulation"""
                    handle = _handle_ref[0]
                    if handle is not None:
                        handle.remove()
                    return self._backward_pre_hook(grad)
                # pylint: enable=C0103, W0102
                handle = output.register_hook(wrapper_for_backward_pre_hook)
                handle_ref[0] = handle

    @_dynamo_disable
    def _forward_hook(self, cell, inputs, outputs):  # pylint: disable=R1710
        """Execute forward hook."""
        if self.scheduler_state == FSDPSchedulerState.PRE_BACKWARD:
            return
        self._register_backward_pre_hook(outputs)
        if self.scheduler_ctx.root_bp_state:
            self._restore_forward_prefetch_after_recompute()
            return
        return self._hsdp_forward_hook(cell, inputs, outputs)

    # pylint: disable=W0212
    @_dynamo_disable
    def _backward_pre_hook(self, grad):
        """Execute backward pre hook."""
        if self.scheduler_state == FSDPSchedulerState.PRE_BACKWARD:
            return grad
        if not self.scheduler_ctx.post_backward_final_callback_queued:
            self.scheduler_ctx.post_backward_final_callback_queued = True
            root_scheduler = self.scheduler_ctx.root_module.hsdp_scheduler
            Variable._execution_engine.queue_callback(root_scheduler._root_backward_hook)
        self.scheduler_ctx.root_bp_state = True
        self._hsdp_backward_pre_hook(self.cell, None)
        return grad

    @_dynamo_disable
    def _root_backward_hook(self):
        """Finish backward for all states and let PP finalize deferred gradients."""
        logger.debug("hook=root_backward_hook enter module=%s", self.hsdp_state)
        context = self.scheduler_ctx
        for hsdp_scheduler in context.all_hsdp_schedulers:
            # let modules which are not triggered backward_hook launch backward communication.
            if context.defer_grad_finalize:
                hsdp_scheduler._launch_remaining_backward_reductions()
            else:
                hsdp_scheduler._backward_hook()
            hsdp_scheduler._finalize_unused_prefetches()
            hsdp_scheduler.scheduler_state = None
            hsdp_scheduler._restore_forward_prefetch_after_recompute()
        self.scheduler_ctx.root_bp_state = False
        if not context.defer_grad_finalize:
            with torch.profiler.record_function(f"root_backward reduce:{self.hsdp_state.module_name}"):
                logger.debug(
                    "hook=root_backward_hook action=final_reduce module=%s",
                    self.hsdp_state,
                )
                self._finalize_gradients()
        self.scheduler_ctx.post_backward_final_callback_queued = False

    def _launch_remaining_backward_reductions(self) -> None:
        """Launch reductions for units without an autograd post-backward hook."""
        if self.scheduler_state == FSDPSchedulerState.BACKWARD:
            return
        if self._fsdp_group_post_pending is not None:
            self._fsdp_group_post_pending.clear()
        state = self.hsdp_state
        if not state.hsdp_params:
            return
        state.accumulate_grads_in_reduce_dtype_and_reshard()
        if not state.reduce_grads:
            return
        if any(
            param.reduce_scatter_comm_ctx.reduce_scatter_output is not None
            and (param.unsharded_param.grad is not None or param.unsharded_accumulated_grad_data is not None)
            for param in state.hsdp_params
        ):
            # Keep the full gradient on the parameter until the previous RS releases its slot.
            return
        state.issue_reduce_scatter_for_current_module()
        self.scheduler_ctx.merge_reduce_scatter_tail()

    def _finalize_unused_prefetches(self) -> None:
        """Wait and release this scheduler's unused all-gathers after backward.

        A module used in forward need not participate in this backward. Its
        speculative prefetch may therefore have no pre-backward consumer.
        """
        state = self.hsdp_state
        if state is None:
            return
        if state.param_group is not None and getattr(state.param_group, "_extension_gathers", ()):
            state.param_group.discard_extension_gathers()
        if not state.is_shard and any(
            getattr(param, "has_all_gather_extension", False) is True
            and not getattr(param, "_representation_consumed", True)
            for param in state.hsdp_params
        ):
            state.shard()
        for param in state.hsdp_params:
            if (
                getattr(param, "has_all_gather_extension", False) is True
                and getattr(param, "_extension_inputs", None) is not None
            ):
                param.discard_extension_request()
            context = param.allgather_comm_ctx
            if context.allgather_handle is None and context.allgather_output is None:
                continue
            with profiler_record(f"finalize_unused_prefetch param:{param}"):
                if context.allgather_handle is not None:
                    context.allgather_handle.wait()
                    context.allgather_handle = None
                context.allgather_input = None
                context.allgather_output = None
                if state.is_shard and param.shard_world_size > 1:
                    param.free_unsharded_param()
        if state.param_group is not None:
            for bucket in state.param_group.all_gather_buckets:
                result = bucket.all_gather_result
                if result is None:
                    continue
                param_fqns = ", ".join(str(param) for param in bucket.hsdp_params)
                with profiler_record(f"finalize_unused_prefetch bucket:{state.module_name}:{param_fqns}"):
                    if result.handle is not None:
                        result.handle.wait()
                        result.handle = None
                    result.all_gather_input = None
                    result.all_gather_output = None
                    bucket.all_gather_result = None

        if state.is_shard:
            state._all_gather_started = False
            state._prefetch_pending = False
            state._unshard_event = None

    def check_state_prefetch_handles_consumed(self) -> None:
        """Check that all parameters in the module tree consumed their prefetch work.

        Raises:
            RuntimeError: If a parameter or fused bucket retains an all-gather
                handle because the configured prefetch order is incorrect.
        """
        unconsumed_param_fqns = []
        for hsdp_scheduler in self.scheduler_ctx.all_hsdp_schedulers:
            hsdp_state = hsdp_scheduler.hsdp_state
            if hsdp_state is None:
                continue
            unconsumed_param_fqns.extend(
                str(param) for param in hsdp_state.hsdp_params if param.allgather_comm_ctx.allgather_handle is not None
            )
            unconsumed_param_fqns.extend(
                str(param) for param in hsdp_state.hsdp_params if getattr(param, "_extension_packet", None) is not None
            )
            if hsdp_state.param_group is not None:
                for entries, _packet in getattr(hsdp_state.param_group, "_extension_gathers", ()):
                    unconsumed_param_fqns.extend(str(param) for param, _inputs in entries)
                for bucket in hsdp_state.param_group.all_gather_buckets:
                    result = bucket.all_gather_result
                    if result is not None and result.handle is not None:
                        unconsumed_param_fqns.extend(str(param) for param in bucket.hsdp_params)
        if unconsumed_param_fqns:
            param_fqns = ", ".join(dict.fromkeys(unconsumed_param_fqns))
            raise RuntimeError(
                f"Unconsumed prefetch handles for parameters: {param_fqns}. "
                "The prefetch order is incorrect. Set forward/backward prefetch order "
                "according to the model's actual execution order."
            )

    def _finalize_comm_fusion_reductions(self) -> None:
        """Drain the comm_fusion=True RS/AR pipeline."""
        comm_ctx = self.scheduler_ctx.param_group_comm_ctx
        if comm_ctx.all_reduce_param_group is not None:
            logger.debug(
                "hook=root_backward_hook wait=comm_fusion_all_reduce module=%s",
                self.hsdp_state,
            )
            comm_ctx.all_reduce_param_group.wait_all_reduce_and_save_grad()
            comm_ctx.all_reduce_param_group = None
        if comm_ctx.pre_param_group is not None:
            logger.debug(
                "hook=root_backward_hook wait=comm_fusion_reduce_scatter module=%s",
                self.hsdp_state,
            )
            comm_ctx.pre_param_group.wait_reduce_scatter_and_issue_all_reduce()
            comm_ctx.pre_param_group = None
        if comm_ctx.all_reduce_param_group is not None:
            comm_ctx.all_reduce_param_group.wait_all_reduce_and_save_grad()
            comm_ctx.all_reduce_param_group = None

    def _finalize_per_param_reductions(self) -> None:
        """Drain the module-tree-local comm_fusion=False RS/AR queues."""
        # A fused root may own non-fused children, so always drain the tree queues.
        self.flush_reduce_scatter()
        self.wait_all_reduce()

    def flush_reduce_scatter(self) -> None:
        """Consume this tree's old shards and submit their replica reductions."""
        while self.scheduler_ctx.pre_reduce_scatter_params:
            last_all_reduce_groups = self.hsdp_state._wait_prev_reduce_scatter()
            self.hsdp_state._wait_prev_reduce_scatter_without_all_reduce()
            self.hsdp_state.issue_prev_fused_all_reduce(last_all_reduce_groups)

    def wait_all_reduce(self) -> None:
        """Wait for replica reductions already submitted in this tree."""
        self.hsdp_state.wait_and_split_all_reduce_work_groups()

    def launch_pending_reduce_scatter(self) -> None:
        """Release occupied slots and submit full gradients left by the root hook."""
        context = self.scheduler_ctx
        direct_params = chain.from_iterable(context.pre_reduce_scatter_params)
        replica_params = (param for groups in context.pre_all_reduce_groups for group in groups
                          for param in group.hsdp_params)
        blocked_params = {
            param for param in chain(direct_params, replica_params)
            if param.unsharded_param.grad is not None or param.unsharded_accumulated_grad_data is not None
        }
        if not blocked_params:
            return
        pending = []
        for scheduler in context.all_hsdp_schedulers:
            state = scheduler.hsdp_state
            if state.reduce_grads and any(param in blocked_params for param in state.hsdp_params):
                pending.append(state)
        if not pending:
            return
        self.flush_reduce_scatter()
        for state in pending:
            state.issue_reduce_scatter_for_current_module()
            context.merge_reduce_scatter_tail()

    def _finalize_gradients(self) -> None:
        """Finish all reductions and apply their completed results."""
        if self.scheduler_ctx.defer_grad_finalize:
            self.launch_pending_reduce_scatter()
        self._finalize_comm_fusion_reductions()
        self._finalize_per_param_reductions()
        self.apply_reduced_gradients()

    def apply_reduced_gradients(self) -> None:
        """Apply pending reduced gradients after communication completes."""
        for hsdp_scheduler in self.scheduler_ctx.all_hsdp_schedulers:
            hsdp_state = hsdp_scheduler.hsdp_state
            if hsdp_state is None:
                continue
            fused = hsdp_state.comm_fusion_policy.enable_comm_fusion
            need_synchronize = False
            for hsdp_param in hsdp_state.hsdp_params:
                all_reduce_output = hsdp_param.all_reduce_comm_ctx.all_reduce_output
                reduced_grad = all_reduce_output
                if reduced_grad is None and fused:
                    # The fused wait publishes its ready shard here. The per-parameter
                    # wait already consumes its shard directly or submits replica AR.
                    reduced_grad = hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output
                if reduced_grad is None:
                    continue
                need_synchronize = hsdp_param.apply_reduced_grad(reduced_grad) or need_synchronize
                if all_reduce_output is not None:
                    hsdp_param.clear_all_reduce_output()
                else:
                    hsdp_param.clear_reduce_scatter_output()
            hsdp_state._sync_current_stream_if_needed(need_synchronize)

    @_dynamo_disable
    def _backward_hook(self):
        """Execute backward hook."""
        if self.scheduler_state == FSDPSchedulerState.BACKWARD:
            return
        self._hsdp_backward_hook(self.cell, None, None)

    @staticmethod
    def _register_forward_module_hook(mod, hook) -> None:
        """Register forward hook; use ``always_call=True`` when supported (matches PyTorch FSDP)."""
        sig = inspect.signature(mod.register_forward_hook)
        if "always_call" in sig.parameters:
            mod.register_forward_hook(hook, prepend=False, always_call=True)
        else:
            mod.register_forward_hook(hook, prepend=False)

    def _register_forward_backward_hooks(self):
        """Register module forward and backward hook on all managed modules."""
        if self._fsdp_group_post_pending is None:
            for mod in self.modules:
                mod.register_forward_pre_hook(self._forward_pre_hook, with_kwargs=True)
                mod.register_forward_hook(self._forward_hook)
            return
        for mod in self.modules:
            mod.register_forward_pre_hook(self._grouped_forward_pre_hook, with_kwargs=True)
            grouped_forward_hook = _dynamo_disable(self._make_grouped_forward_post_hook(mod))
            self._register_forward_module_hook(mod, grouped_forward_hook)

    def register_all_gather_extension(self, extension: FSDPAllGatherExtension) -> None:
        """Register hooks on this unit's fixed FSDP restoration lifecycle.

        Args:
            extension: Notifications before all-gather and after parameter readiness.
        """
        if not callable(getattr(extension, "fsdp_pre_all_gather", None)) or not callable(
            getattr(extension, "fsdp_post_unshard", None)
        ):
            raise ValueError("all-gather 扩展必须同时实现前置和后置 hook")
        if getattr(self.hsdp_state, "_module_post_unshard_hook", None) is not None:
            raise ValueError("legacy registration and automatic module hooks are mutually exclusive")
        registered = self.hsdp_state.all_gather_extension
        if registered is not None and registered is not extension:
            raise ValueError("同一 FSDP 单元不能注册多个 all-gather 扩展")
        self.hsdp_state.all_gather_extension = extension

    def register_pre_reduce_hook(self, hook: Callable[[Any], Any]) -> None:
        """Register completion of asynchronous gradients before native reduction.

        Args:
            hook: Callback that guarantees complete gradients on FSDP's
                reduction stream. The root backward joins it before applying grads.
                Register before the first forward so the restoration/reduction lifecycle is fixed.
                May return a context manager for the unchanged native post_backward
                call. A stream context must publish its completion through each
                parameter's reduce_scatter_comm_ctx.ready_event before exiting.
        """
        if getattr(self, "_module_pre_reduce_hook", None) is not None:
            raise ValueError("legacy registration and automatic module hooks are mutually exclusive")
        if self.scheduler_ctx.lazy_init_done:
            raise RuntimeError("pre-reduce hooks must be registered before the first forward")
        if not callable(hook):
            raise ValueError("pre-reduce hook must be callable")
        if self._pre_reduce_hook is not None:
            raise ValueError("同一 FSDP 单元不能注册多个归约前 hook")
        self._pre_reduce_hook = hook
