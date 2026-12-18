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
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.param_group import AllReduceParamGroup, GradientWriteback, HSDPParamGroup
from hyper_parallel.core.fully_shard.reduction import ReduceScatterBatch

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

    def post_backward(self, *unused: object) -> None:
        """Reduce gradients and reshard parameters after backward.

        Args:
            *unused: Extra arguments supplied by backward hooks.
        """
        logger.debug(
            "post_backward module=%s enter reduce_grads=%s comm_fusion=%s reshard_after_backward=%s",
            self,
            self.reduce_grads,
            self.comm_fusion_policy.enable_comm_fusion,
            self.reshard_after_backward,
        )
        self.accumulate_grads_in_reduce_dtype_and_reshard()
        if not self.reduce_grads:
            return

        self.scheduler_ctx.reduce_ctx.advance(self.scheduler_ctx.reduce_interval)
        self.issue_reduce_scatter()
        self.scheduler_ctx.reduce_ctx.issue_all_reduce()

    def accumulate_grads_in_reduce_dtype_and_reshard(self) -> None:
        """Accumulate unsharded gradients in the reduction dtype and reshard if enabled."""
        for hsdp_param in self.hsdp_params:
            hsdp_param.accumulate_unsharded_grad_if_needed()
        if self.reshard_after_backward:
            self.shard()
        if not self.reduce_grads:
            for hsdp_param in self.hsdp_params:
                hsdp_param.to_accumulated_grad_if_needed()

    def issue_reduce_scatter(self) -> None:
        """Launch this unit's shards and transfer their lifetime to the tree."""
        if self.param_group is not None:
            self.param_group.foreach_reducescatter(reduce_scatter_reduce_op=self.reduce_op_type)
            if self.param_group.reduce_scatter_buckets:
                self.scheduler_ctx.reduce_ctx.fused_group = self.param_group
            return

        batch = ReduceScatterBatch(self.scheduler_ctx.reduce_ctx.unit_index)
        replica_params = defaultdict(list)
        for param in self.hsdp_params:
            # Prefetch can allocate buffers before the first unsharded parameter exists.
            if not param.unsharded_param_buffers or not hasattr(param, "_unsharded_param"):
                continue
            if not param.sharded_param.requires_grad:
                continue
            if self.requires_all_reduce and param.replicate_world_size > 1:
                replica_params[param.mesh_info.replicate_process_group, param.reduce_comm_dtype()].append(param)
            else:
                batch.direct_params.append(param)

        for param in batch.direct_params:
            param.reduce_scatter_grad(reduce_op=self.reduce_op_type)
        for (process_group, _), params in replica_params.items():
            group = AllReduceParamGroup(process_group, params, self.reduce_op_type)
            group.allocate_fused_buffer(self.device)
            # Each shard lands directly in its slice of the future all-reduce input.
            for index, param in enumerate(params):
                param.reduce_scatter_grad(
                    reduce_op=self.reduce_op_type, output_buffer=group.get_param_buffer_view(index)
                )
            batch.replica_groups.append(group)
        self.scheduler_ctx.reduce_ctx.enqueue(batch)

    def apply_reduced_gradients(self) -> None:
        """Consume replica results and any final shards saved for source-layout writeback."""
        writeback = GradientWriteback()
        writeback.apply_replica_gradients(self.hsdp_params)
        # Only fused groups park final shards here. A per-parameter slot can
        # already belong to the next pipeline microbatch.
        if self.param_group is not None:
            for param in self.hsdp_params:
                grad = param.reduce_scatter_comm_ctx.reduce_scatter_output
                if grad is not None:
                    writeback.apply(param, grad)
                    param.clear_reduce_scatter_output()
        writeback.synchronize()

    def reset_iter_state(self) -> None:
        """Clear Torch communication bookkeeping without clearing optimizer gradients."""
        self.scheduler_ctx.reduce_ctx.reset()
        if self.param_group is not None:
            self.param_group.reset_iter_state()
        for hsdp_param in self.hsdp_params:
            hsdp_param.allgather_comm_ctx.allgather_handle = None
            hsdp_param.allgather_comm_ctx.allgather_output = None
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_handle = None
            hsdp_param.reduce_scatter_comm_ctx.reduce_scatter_output = None
            hsdp_param.all_reduce_comm_ctx.all_reduce_handle = None
            hsdp_param.all_reduce_comm_ctx.all_reduce_output = None
            hsdp_param.reduce_partial_output = None
            hsdp_param.unsharded_accumulated_grad = None
            hsdp_param._grad = None
            # ``_unsharded_param`` only exists once the module has run forward;
            # a never-executed module has no grad to clear.
            if hsdp_param.unsharded_param_buffers and hasattr(
                hsdp_param, "_unsharded_param"
            ):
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
        for param in self.hsdp_params:
            param.to_sharded()
        self.is_shard = True

    def set_all_gather_phase(self, phase: str, reshard_after_forward: bool) -> None:
        """Set the target phase before normal or prefetched parameter gathering.

        Args:
            phase: Forward or backward.
            reshard_after_forward: Storage policy of the target module.
        """
        for param in self.hsdp_params:
            if param.uses_fsdp_extension:
                param.set_all_gather_phase(phase, reshard_after_forward)

    def unshard(self, async_op: bool = False) -> None:
        """change parameters to unsharded state"""
        logger.debug(
            "action=unshard module=%s async_op=%s params=%s",
            self,
            async_op,
            self.hsdp_params,
        )
        if not self.is_shard:
            return

        if self.comm_fusion_policy.enable_comm_fusion and self.param_group is not None:
            self.param_group.unshard(async_op)
        else:
            for param in self.hsdp_params:
                param.unshard(async_op)
        if not async_op:
            self.wait_for_unshard()

    def prefetch(self) -> None:
        """prefetch unsharded parameters"""
        logger.debug(
            "action=prefetch module=%s params=%s",
            self,
            self.hsdp_params,
        )
        self.unshard(async_op=True)

    def wait_for_unshard(self) -> None:
        """wait for all unshard parameters"""
        logger.debug(
            "action=wait_unshard module=%s params=%s",
            self,
            self.hsdp_params,
        )
        if not self.is_shard:
            return

        if self.comm_fusion_policy.enable_comm_fusion and self.param_group is not None:
            self.param_group.wait_for_unshard()
        else:
            for param in self.hsdp_params:
                param.wait_for_unshard()
        self.is_shard = False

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
