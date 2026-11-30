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
"""HSDP cell state"""
# pylint: disable=protected-access

from collections import defaultdict
from typing import List, Mapping, Optional

import torch
from torch import nn

from hyper_parallel.tools.logging import get_logger
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.fully_shard.hsdp_utils import (
    _get_param_module_infos,
)
from hyper_parallel.core.fully_shard.utils import (
    CPUOffloadPolicy,
    DDPMeshInfo,
    FSDPMeshInfo,
    HSDPMeshInfo,
    SourceShardMetaInfo,
)
from hyper_parallel.core.fully_shard.hsdp_scheduler import _resolve_module_hook
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.param_group import HSDPParamGroup, AllReduceParamGroup

logger = get_logger("FSDP")

nn.Module = nn.Module


def _to_dtype_if_needed(
        tensor: torch.Tensor, dtype: Optional[torch.dtype]
) -> torch.Tensor:
    """Cast tensor to the given dtype if it differs from current dtype.

    Args:
        tensor: The input tensor to potentially cast.
        dtype: Target dtype. If None or same as tensor dtype, no-op.
    """
    if dtype is not None and tensor.dtype != dtype:
        return tensor.to(dtype)
    return tensor


class HSDPStateV2:
    """HSDP state for cell"""

    def __init__(
        self,
        cell,
        mesh,
        shard_placement_fn,
        comm_fusion_policy,
        mp_policy,
        offload_policy,
        raw_ignored_params,
        raw_replicate_params,
        scheduler_ctx,
        device,
        source_shard_infos: Optional[Mapping[torch.nn.Parameter, SourceShardMetaInfo]] = None,
    ):
        """
        Initialize HSDPStateV2.

        Args:
            cell (nn.Module): The module whose parameters are managed by this state.
            mesh: Mesh topology for shard/replicate dimensions.
            shard_placement_fn: Optional function selecting the parameter shard dimension.
            comm_fusion_policy: Communication fusion configuration.
            mp_policy: Mixed-precision policy.
            offload_policy: Parameter offload policy.
            raw_ignored_params: Parameters excluded from fully_shard management.
            raw_replicate_params: Managed parameters that remain replicated.
            scheduler_ctx: Scheduler context shared by this module tree.
            device (torch.device): Target device.
            source_shard_infos: Optional per-parameter TP/EP source metadata.
        """
        self.source_shard_infos = source_shard_infos
        self.modules = (cell,) if isinstance(cell, nn.Module) else tuple(cell)
        self.cell = self.modules[0]
        self.mesh = mesh
        self.shard_placement_fn = shard_placement_fn
        self.mp_policy = mp_policy
        self.offload_policy = offload_policy
        self.comm_fusion_policy = comm_fusion_policy
        self.raw_ignored_params = set(raw_ignored_params or ())
        self.raw_replicate_params = set(raw_replicate_params or ())
        self.scheduler_ctx = scheduler_ctx
        self.device = device
        self.hsdp_params: List[HSDPParamV2] = []
        self.param_group = None
        self._move_states_to_device()
        self._init_hsdp_params()
        self.is_shard = True
        self.all_gather_extension = None
        self._all_gather_started = False
        self._unshard_event = None
        self._prefetch_pending = False
        self.module_name = None
        # requires_gradient_sync
        self.reduce_grads = True
        # Reshard parameter after backward
        self.reshard_after_backward = True
        # Requires AllReduce for grad When HSDP
        self.requires_all_reduce = True
        self.set_reduce_op_type("avg")
        self._reset_sharded_params = False
        self._init_param_group()

    def __repr__(self) -> str:
        """Stable debug name used in log lines.

        ``module_name`` is only assigned by the root forward pre-hook, so fall
        back to the managed module class and object id before names are set.
        Logging's ``%s`` calls this lazily -- only when a record is emitted.
        """
        if self.module_name:
            return str(self.module_name)
        return f"{self.cell.__class__.__name__}@{id(self.cell):x}"

    def _init_param_group(self):
        """Initialize fused parameter group for communication fusion.

        All managed parameters enter one ``HSDPParamGroup``. Parameters without
        an FSDP shard dimension use the group's local all-gather and
        reduce-scatter paths before entering replicate all-reduce buckets.
        """
        self.param_group = None
        if not self.comm_fusion_policy.enable_comm_fusion:
            return
        if self.hsdp_params:
            # pylint: disable=E1128
            self.param_group = HSDPParamGroup(
                self.hsdp_params,
                self.device,
                self.comm_fusion_policy.comm_fusion_zero_copy,
                comm_ctx=self.scheduler_ctx.param_group_comm_ctx,
            )

    def _move_states_to_device(self):
        """move states to device"""
        for mod in self.modules:
            for param in mod.parameters():
                if hasattr(param, "_hsdp_param_initialized") and param._hsdp_param_initialized:
                    continue
                if param.device == self.device or param.device.type == "meta":
                    continue
                param.data = param.to(self.device)
            for buffer in mod.buffers():
                if buffer.device == self.device or buffer.device.type == "meta":
                    continue
                buffer.data = buffer.to(self.device)

    def _build_param_source_shard_info(
        self, param: torch.nn.Parameter
    ) -> Optional[SourceShardMetaInfo]:
        """Build normalized source-layout metadata for one managed parameter."""
        if isinstance(param, DTensor):
            if self.source_shard_infos is not None:
                raise ValueError(
                    "source_shard_infos cannot be provided when fully_shard manages a native DTensor parameter"
                )
            return SourceShardMetaInfo(
                mesh=param.device_mesh,
                placements=tuple(param.placements),
                origin_is_dtensor=True,
            )
        if self.source_shard_infos is None:
            return None
        return self.source_shard_infos.get(param)

    def _init_hsdp_params(self):
        """Initialize all fully_shard-managed parameters for the module."""
        # all parameters in the module tree(s), deduplicated
        visited_params = set()
        filtered_params = []
        for mod in self.modules:
            for _, param in mod.named_parameters():
                if param in self.raw_ignored_params:
                    continue
                if hasattr(param, "_hsdp_param_initialized") and param._hsdp_param_initialized:
                    continue
                if param in visited_params:
                    continue
                visited_params.add(param)
                filtered_params.append(param)

        module_infos = _get_param_module_infos(filtered_params, tuple(self.modules))
        for param, module_info in zip(filtered_params, module_infos):
            self.hsdp_params.append(
                HSDPParamV2(
                    param,
                    module_info,
                    self._build_param_mesh_info(param),
                    shard_placement_fn=self.shard_placement_fn,
                    mp_policy=self.mp_policy,
                    offload_policy=self.offload_policy,
                    device=self.device,
                    source_shard_info=self._build_param_source_shard_info(param),
                )
            )

    def _build_param_mesh_info(self, parameter):
        if self.mesh.ndim not in (1, 2):
            raise ValueError(
                "fully_shard only supports explicit 1D DP/FSDP meshes or 2D HSDP meshes. "
                f"Got mesh.ndim={self.mesh.ndim}."
            )
        if parameter in self.raw_replicate_params:
            return DDPMeshInfo(
                mesh=self.mesh if self.mesh.ndim == 1 else self.mesh.flatten(),
                replicate_mesh_dim=0,
            )
        if self.mesh.ndim == 1:
            return FSDPMeshInfo(mesh=self.mesh, shard_mesh_dim=0)
        return HSDPMeshInfo(
            mesh=self.mesh,
            shard_mesh_dim=1,
            replicate_mesh_dim=0,
        )

    def _init_mp_dtypes(self):
        """Initialize dtype attributes for each parameter from the mixed-precision policy."""
        for hsdp_param in self.hsdp_params:
            hsdp_param.init_dtype_attrs(self.mp_policy)

    def _validate_cpu_offload_params(self):
        """Validate that all parameters are on CPU when CPU offload policy is enabled."""
        if not isinstance(self.offload_policy, CPUOffloadPolicy):
            return
        hsdp_params_not_on_cpu = [
            hsdp_param
            for hsdp_param in self.hsdp_params
            if hsdp_param.sharded_param.device.type != "cpu"
        ]
        if hsdp_params_not_on_cpu:
            raise RuntimeError(
                "HSDP parameters should be materialized on CPU when enabling CPU offloading. "
                'For example, load a CPU state dict or call module.to_empty(device="cpu"). '
                "Found following parameters on non-CPU device: "
                f"{[(p._param_fqn, p.sharded_param.device) for p in hsdp_params_not_on_cpu]}\n"
            )

    def lazy_init(self):
        """Deferred initialization: reset sharded params, validate devices, and set mixed-precision dtypes."""
        if self.is_shard and not self._reset_sharded_params:
            for hsdp_param in self.hsdp_params:
                hsdp_param.reset_sharded_param()
            self._reset_sharded_params = True
        self._validate_no_meta_params()
        self._validate_cpu_offload_params()
        self._init_mp_dtypes()

    def _validate_no_meta_params(self):
        param_names_on_meta = [
            hsdp_param._param_fqn
            for hsdp_param in self.hsdp_params
            if hsdp_param.sharded_param.device.type == "meta"
        ]
        if param_names_on_meta:
            raise RuntimeError(
                "HSDP parameters should be materialized from meta device before training, "
                f"but the following were still on meta device: {param_names_on_meta}\n"
                "For example, call module.to_empty(device) to materialize to device and "
                "call module.reset_parameters() on each module to initialize values."
            )

    def post_backward_for_comm_fusion(self):
        """post_backward_for_comm_fusion."""
        logger.debug("post_backward module=%s mode=comm_fusion enter", self)
        # Fused gradient reduction path: first apply any pending async reduction
        # from the previous module's backward (pipelined overlap), then issue
        # this module's fused reduce-scatter (+ all-reduce for HSDP).
        comm_ctx = self.scheduler_ctx.param_group_comm_ctx
        # Phase 2: save gradients for the param group whose all-reduce is done.
        if comm_ctx.all_reduce_param_group is not None:
            logger.debug("post_backward module=%s wait=comm_fusion_all_reduce", self)
            comm_ctx.all_reduce_param_group.wait_all_reduce_and_save_grad()
            comm_ctx.all_reduce_param_group = None
        # Phase 1: wait reduce_scatter, issue async all_reduce for previous layer
        if comm_ctx.pre_param_group is not None:
            logger.debug("post_backward module=%s wait=comm_fusion_reduce_scatter", self)
            comm_ctx.pre_param_group.wait_reduce_scatter_and_issue_all_reduce()
            comm_ctx.pre_param_group = None
        if self.param_group is not None:
            logger.debug("post_backward module=%s launch=comm_fusion_reduce_scatter", self)
            self.param_group.foreach_reducescatter(
                reduce_scatter_reduce_op=self.reduce_op_type,
            )

    def post_backward(self, *unused):  # pylint: disable=unused-argument
        """Reduce gradients and reshard parameters after backward."""
        logger.debug(
            "post_backward module=%s enter reduce_grads=%s comm_fusion=%s reshard_after_backward=%s",
            self,
            self.reduce_grads,
            self.comm_fusion_policy.enable_comm_fusion,
            self.reshard_after_backward,
        )
        for hsdp_param in self.hsdp_params:
            hsdp_param.accumulate_unsharded_grad_if_needed()
        if not self.reduce_grads:
            if self.reshard_after_backward:
                self.shard()
            for hsdp_param in self.hsdp_params:
                hsdp_param.to_accumulated_grad_if_needed()
            return
        if self.reshard_after_backward:
            # Reshard before gradient communication to reduce backward memory peak.
            self.shard()
        if not self.comm_fusion_policy.enable_comm_fusion:
            prev_group = []
            if len(self.scheduler_ctx.pre_reduce_scatter_params) >= self.scheduler_ctx.reduce_interval:
                prev_group = self._wait_prev_reduce_scatter()
                self._wait_prev_reduce_scatter_without_all_reduce()

            # Step 3: issue current reduce_scatter
            self.issue_reduce_scatter_for_current_module()

            # Step 4: issue previous fused all-reduce asynchronously
            self.issue_prev_fused_all_reduce(prev_group)
        else:
            self.post_backward_for_comm_fusion()

    def accumulate_grads_in_reduce_dtype_and_reshard(self) -> None:
        """Accumulate unsharded gradients in the reduction dtype and reshard if enabled."""
        for hsdp_param in self.hsdp_params:
            hsdp_param.accumulate_unsharded_grad_if_needed()
        if self.reshard_after_backward:
            self.shard()
        if not self.reduce_grads:
            for hsdp_param in self.hsdp_params:
                hsdp_param.to_accumulated_grad_if_needed()

    def wait_reduce_scatter(self) -> List[AllReduceParamGroup]:
        """Wait queued reductions and return the replica groups ready to launch."""
        groups = []
        while self.scheduler_ctx.pre_reduce_scatter_params:
            groups.extend(self._wait_prev_reduce_scatter())
            self._wait_prev_reduce_scatter_without_all_reduce()
        return groups

    def issue_reduce_scatter_for_current_module(self) -> None:
        """Issue and queue ReduceScatter for the current module's parameters.

        This method groups parameters by their replicate_process_group and:
        1. For params without all_reduce needs: issue reduce_scatter directly
        2. For params with all_reduce needs: allocate fused buffer and issue reduce_scatter
           into aligned views, enabling zero-copy fused all_reduce later.
        """
        # Collect parameters that need gradient reduction
        params_to_reduce = []
        for hsdp_param in self.hsdp_params:
            skip_param = (
                not hasattr(hsdp_param, "_unsharded_param")
                or not hsdp_param.unsharded_param_buffers
                or not hsdp_param.sharded_param.requires_grad
                or (
                    hsdp_param.unsharded_param.grad is None
                    and hsdp_param.unsharded_accumulated_grad_data is None
                )
            )
            if skip_param:
                continue
            params_to_reduce.append(hsdp_param)
        params_without_all_reduce = []
        all_reduce_groups = []

        # Group by replicate process group and reduction dtype so every fused
        # all-reduce buffer has one communication group and one element type.
        groups_by_comm = defaultdict(list)
        for hsdp_param in params_to_reduce:
            if self.requires_all_reduce and hsdp_param.replicate_world_size > 1:
                replicate_process_group = hsdp_param.mesh_info.replicate_process_group
                group_key = (id(replicate_process_group), hsdp_param.reduce_comm_dtype())
                groups_by_comm[group_key].append(hsdp_param)
            else:
                groups_by_comm[None].append(hsdp_param)

        # Handle params that don't need all_reduce (FSDP or single replica)
        if None in groups_by_comm:
            for hsdp_param in groups_by_comm[None]:
                logger.debug(
                    "post_backward module=%s launch=reduce_scatter param=%s all_reduce=False",
                    self,
                    hsdp_param,
                )
                hsdp_param.reduce_scatter_grad(
                    reduce_op=self.reduce_op_type,
                )
                params_without_all_reduce.append(hsdp_param)

        # Handle params that need all_reduce (HSDP with multiple replicas)
        for group_key, hsdp_params in groups_by_comm.items():
            if group_key is None:
                continue
            # Create AllReduceParamGroup for fused all-reduce
            group = AllReduceParamGroup(
                replicate_group=hsdp_params[0].mesh_info.replicate_process_group,
                hsdp_params=hsdp_params,
                reduce_op=self.reduce_op_type,
            )

            # Allocate fused buffer with 512-byte alignment
            group.allocate_fused_buffer(self.device)

            # Issue reduce_scatter with output directly into fused buffer views
            logger.debug(
                "post_backward module=%s launch=fused_reduce_scatter group_params=%s",
                self,
                hsdp_params,
            )
            for idx, hsdp_param in enumerate(hsdp_params):
                buffer_view = group.get_param_buffer_view(idx)
                hsdp_param.reduce_scatter_grad(
                    reduce_op=self.reduce_op_type,
                    output_buffer=buffer_view,
                )

            all_reduce_groups.append(group)

        # Empty entries preserve the interval measured in module units.
        self.scheduler_ctx.pre_reduce_scatter_params.append(params_without_all_reduce)
        self.scheduler_ctx.pre_all_reduce_groups.append(all_reduce_groups)

    def _wait_prev_reduce_scatter(self) -> List[AllReduceParamGroup]:
        """Wait the oldest unit's reduce-scatter before replica all-reduce.

        The shared interval determines how many subsequent units overlap it.

        Returns:
            List of previous AllReduceParamGroups (one per communication group).
        """
        if self.scheduler_ctx.pre_all_reduce_groups:
            prev_groups = self.scheduler_ctx.pre_all_reduce_groups.popleft()
            for prev_group in prev_groups:
                logger.debug(
                    "post_backward module=%s wait=fused_reduce_scatter group_params=%s",
                    self,
                    prev_group.hsdp_params,
                )
                for hsdp_param in prev_group.hsdp_params:
                    reduced_grad = hsdp_param.reduce_scatter_output()
                    hsdp_param.all_reduce_source_replicate_grad_inplace(reduced_grad, torch.distributed.ReduceOp.SUM)
                    hsdp_param.clear_reduce_scatter_output()
            return prev_groups
        return []

    def issue_prev_fused_all_reduce(self, prev_groups: List[AllReduceParamGroup]) -> None:
        """Step 4: issue the previous module's fused all-reduce asynchronously.

        The all-reduce work is collected in ``pending_all_reduce_groups``
        and is waited in the root backward hook.

        Args:
            prev_groups: Previous parameter groups whose all-reduce should be issued.
        """
        for prev_group in prev_groups:
            prev_group.accumulate_reduce_partial_outputs()
            logger.debug(
                "post_backward module=%s launch=fused_all_reduce group_params=%s",
                self,
                prev_group.hsdp_params,
            )
            prev_group.issue_async_allreduce()
            self.scheduler_ctx.pending_all_reduce_groups.append(prev_group)

    def _wait_prev_reduce_scatter_without_all_reduce(self) -> None:
        """Wait RS outputs, accumulate partial results, and clear communication slots.

        Single-replica partials are applied immediately. Multi-replica partials
        remain for the existing AllReduceParamGroup to consume before all-reduce.
        """
        need_synchronize = False
        params = (
            self.scheduler_ctx.pre_reduce_scatter_params.popleft()
            if self.scheduler_ctx.pre_reduce_scatter_params else ()
        )
        for pre_hsdp_param in params:
            logger.debug(
                "post_backward module=%s wait=reduce_scatter param=%s",
                self,
                pre_hsdp_param,
            )
            reduced_grad = pre_hsdp_param.reduce_scatter_output()
            pre_hsdp_param.all_reduce_source_replicate_grad_inplace(reduced_grad, torch.distributed.ReduceOp.SUM)
            if pre_hsdp_param.reduce_partial_output is None:
                pre_hsdp_param.reduce_partial_output = reduced_grad
            else:
                pre_hsdp_param.reduce_partial_output.add_(reduced_grad)
            pre_hsdp_param.clear_reduce_scatter_output()

            if pre_hsdp_param.replicate_world_size <= 1:
                # No replica all-reduce follows, so accumulate into the parameter
                # gradient immediately and clear the consumed partial.
                need_synchronize = (
                    pre_hsdp_param.apply_reduced_grad(pre_hsdp_param.reduce_partial_output) or need_synchronize
                )
                pre_hsdp_param.reduce_partial_output = None

        self._sync_current_stream_if_needed(need_synchronize)

    def wait_and_split_all_reduce_work_groups(self) -> None:
        """Wait fused all-reduce work and expose each parameter result."""
        for group in self.scheduler_ctx.pending_all_reduce_groups:
            logger.debug(
                "post_backward module=%s wait=fused_all_reduce group_params=%s",
                self,
                group.hsdp_params,
            )
            group.wait_and_split_grads()
        self.scheduler_ctx.pending_all_reduce_groups.clear()

    def reset_iter_state(self) -> None:
        """Clear Torch communication bookkeeping without clearing optimizer gradients."""
        self.scheduler_ctx.pre_reduce_scatter_params.clear()
        self.scheduler_ctx.pre_all_reduce_params.clear()
        self.scheduler_ctx.pre_all_reduce_groups.clear()
        self.scheduler_ctx.pending_all_reduce_groups.clear()
        if self.param_group is not None:
            self.param_group.reset_iter_state()
        self._all_gather_started = self._prefetch_pending = False
        self._unshard_event = None
        for hsdp_param in self.hsdp_params:
            if getattr(hsdp_param, "has_all_gather_extension", False) is True:
                hsdp_param.clear_extension_request()
            hsdp_param.allgather_comm_ctx.allgather_input = None
            hsdp_param.allgather_comm_ctx.allgather_handle = None
            hsdp_param.allgather_comm_ctx.allgather_output = None
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_handle = None
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output = None
            hsdp_param.all_reduce_comm_ctx.all_reduce_handle = None
            hsdp_param.all_reduce_comm_ctx.all_reduce_output = None
            hsdp_param.reduce_partial_output = None
            hsdp_param.unsharded_accumulated_grad = None
            hsdp_param._grad = None
            if hsdp_param.unsharded_param_buffers and hasattr(hsdp_param, "_unsharded_param"):
                hsdp_param.unsharded_param.grad = None

    def set_requires_grad_sync(self, requires_grad_sync: bool) -> None:
        """set requires grad sync flag to control gradient sync."""
        self.reduce_grads = requires_grad_sync

    def set_reduce_op_type(self, reduce_op_type: str) -> None:
        """set reduce op type for gradient reduction."""
        fsdp_support_reduce_op = {
            "sum": torch.distributed.ReduceOp.SUM,
            "avg": torch.distributed.ReduceOp.AVG,
        }
        reduce_op = reduce_op_type.lower().strip() if isinstance(reduce_op_type, str) else reduce_op_type
        reduce_op_value = fsdp_support_reduce_op.get(reduce_op)
        if reduce_op_value is None:
            raise ValueError(
                f"Unsupported reduce op type {reduce_op_type}, "
                f"supported types are {list(fsdp_support_reduce_op.keys())}"
            )
        self.reduce_op_type = reduce_op_value

    def shard(self) -> None:
        """change parameters to sharded state"""
        logger.debug(
            "action=reshard module=%s params=%s",
            self,
            self.hsdp_params,
        )
        if self.is_shard:
            return
        self.wait_for_unshard()
        for param in self.hsdp_params:
            param.to_sharded()
        self.is_shard = True
        self._unshard_event = None

    def discard_pending_gather(self) -> None:
        """Wait all physical requests before discarding metadata without post hooks."""
        if self.param_group is not None and getattr(self.param_group, "_extension_gathers", ()):
            self.param_group.discard_extension_gathers()
        for param in self.hsdp_params:
            if getattr(param, "has_all_gather_extension", False) is True:
                param.discard_extension_request()
                continue
            context = param.allgather_comm_ctx
            if context.allgather_handle is not None:
                context.allgather_handle.wait()
                context.allgather_handle = None
            context.allgather_input = context.allgather_output = None
            if param.shard_world_size > 1:
                param.free_unsharded_param()
        self._all_gather_started = self._prefetch_pending = False
        self._unshard_event = None

    def _begin_gather_request(self, phase: str) -> None:
        """Freeze phase per physical restore, before the already-unsharded fast return."""
        if phase not in ("forward", "backward"):
            raise ValueError("FSDP gather phase must be forward or backward")
        extensions = [param for param in self.hsdp_params if getattr(param, "has_all_gather_extension", False) is True]
        if not extensions:
            return
        if any(param.requires_phase_refresh(phase) for param in extensions):
            if self.is_shard:
                self.discard_pending_gather()
            else:
                self.shard()
        if not self.is_shard or getattr(self, "_all_gather_started", False):
            return
        reference = getattr(self, "_owning_scheduler_ref", None)
        scheduler = reference() if reference is not None else None
        if reference is not None and scheduler is None:
            raise RuntimeError("FSDP gather request lost its owning scheduler")
        reshard = scheduler.reshard_after_forward if scheduler is not None else True
        for param in extensions:
            param._gather_phase = phase
            param._gather_reshard_after_forward = reshard

    def unshard(self, async_op: bool = False, *, phase: str = "forward") -> None:
        """Submit parameter restoration and optionally finish its lifecycle hooks."""
        logger.debug(
            "action=unshard module=%s async_op=%s params=%s",
            self,
            async_op,
            self.hsdp_params,
        )
        self._begin_gather_request(phase)
        if self.is_shard and not getattr(self, "_all_gather_started", False):
            extension = getattr(self, "all_gather_extension", None)
            if extension is not None:
                extension.fsdp_pre_all_gather(self)
            if self.comm_fusion_policy.enable_comm_fusion and self.param_group is not None:
                self.param_group.unshard(async_op)
            else:
                for param in self.hsdp_params:
                    param.unshard(async_op)
            self._all_gather_started = True
        if not async_op:
            self.complete_unshard()
            for param in self.hsdp_params:
                if getattr(param, "has_all_gather_extension", False) is True:
                    param._representation_consumed = True

    def prefetch(self, *, phase: str = "forward") -> None:
        """prefetch unsharded parameters"""
        logger.debug(
            "action=prefetch module=%s params=%s",
            self,
            self.hsdp_params,
        )
        self.unshard(async_op=True, phase=phase)
        self._prefetch_pending = True

    def wait_for_unshard(self) -> None:
        """wait for all unshard parameters"""
        logger.debug(
            "action=wait_unshard module=%s params=%s",
            self,
            self.hsdp_params,
        )
        if not self.is_shard:
            event = getattr(self, "_unshard_event", None)
            if event is not None:
                torch.get_device_module(self.device).current_stream(self.device).wait_event(event)
            self._prefetch_pending = False
            return

        if self.comm_fusion_policy.enable_comm_fusion and self.param_group is not None:
            self.param_group.wait_for_unshard()
        else:
            for param in self.hsdp_params:
                param.wait_for_unshard()
        self._prefetch_pending = False
        self.is_shard = False
        self._all_gather_started = False

    def set_gradient_scaling_factor(self, factor):
        """Propagate the gradient scaling factor to the layer that applies it.

        The factor is consumed on the reduce input: ``param_group.foreach_reduce``
        for the fused (comm_fusion) path, or per-parameter ``reduce_scatter_grad``
        / ``all_reduce_grad`` otherwise. The state does not hold a copy.
        """
        if self.param_group is not None:
            self.param_group.gradient_scaling_factor = factor
        else:
            for hsdp_param in self.hsdp_params:
                hsdp_param.gradient_scaling_factor = factor

    def set_requires_all_reduce(self, requires_all_reduce: bool) -> None:
        """Propagate the HSDP all-reduce switch to the active communication path."""
        self.requires_all_reduce = requires_all_reduce
        if self.param_group is not None:
            self.param_group.requires_all_reduce = requires_all_reduce

    def _sync_current_stream_if_needed(self, need_synchronize):
        if need_synchronize:
            if self.device.type == "npu":
                torch.npu.current_stream().synchronize()
            elif self.device.type == "cuda":
                torch.cuda.current_stream().synchronize()
            else:
                raise NotImplementedError(
                    f"Unsupported device type {self.device.type} for synchronization after CPU offload."
                )

    def complete_unshard(self) -> None:
        """Finish an existing restore and notify consumers on the current stream.

        A stale asynchronous handle must not submit another all-gather after
        the parameters have already been resharded.
        """
        if self.is_shard and not self._all_gather_started:
            return
        self.wait_for_unshard()
        module_hook = _resolve_module_hook(getattr(self, "_module_post_unshard_hook", None))
        if module_hook is not None:
            module_hook(self)
        elif self.all_gather_extension is not None:
            self.all_gather_extension.fsdp_post_unshard(self)

    def complete_prefetch(self) -> None:
        """Finish a prefetched restore on a shared FSDP completion stream.

        Native schedulers call this only after submitting every target AG.
        Extension consumers use their own streams, so the completion fence
        does not make compute wait early for unrelated downstream transfers.
        """
        extension = getattr(self, "all_gather_extension", None)
        if not getattr(self, "_prefetch_pending", False):
            return
        if extension is None and getattr(self, "_module_post_unshard_hook", None) is None:
            self._prefetch_pending = False
            return
        if self.device.type == "cpu":
            self.complete_unshard()
            return
        device_module = torch.get_device_module(self.device)
        stream = self.scheduler_ctx.all_gather_post_stream
        if stream is None:
            stream = device_module.Stream(device=self.device)
            self.scheduler_ctx.all_gather_post_stream = stream
        current = device_module.current_stream(self.device)
        if stream != current:
            stream.wait_stream(current)
        with device_module.stream(stream):
            self.complete_unshard()
            self._unshard_event = device_module.Event()
            self._unshard_event.record(stream)
