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

# Adapted from https://github.com/pytorch/pytorch/blob/release/2.6/torch/distributed/fsdp/_fully_shard/_fsdp_param.py
# enhanced with fully_shard parameter management
# ============================================================================
"""HSDP parameter"""
# pylint: disable=W0212
from dataclasses import dataclass
import os
import inspect
import weakref
from typing import Any, Callable, List, Optional, cast

import torch
import torch.distributed as dist
from torch import nn
from torch._prims_common import make_contiguous_strides_for

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard, StridedShard
from hyper_parallel.core.fully_shard._fsdp_collectives import (
    ExtensionsData,
    FSDPGatherInfo,
    copy_out_all_gather,
    launch_all_gather,
    wait_all_gather,
)
from hyper_parallel.core.fully_shard.hsdp_utils import (
    ParamModuleInfo,
    ShardedState,
    apply_gradient_scaling_factor,
)
from hyper_parallel.core.fully_shard.utils import (
    CPUOffloadPolicy,
    DataParallelMeshInfo,
    DDPMeshInfo,
    FSDPMeshInfo,
    HSDPMeshInfo,
    MixedPrecisionPolicy,
    OffloadPolicy,
    SourceShardMetaInfo,
)


@torch.no_grad()
def pack_reduce_scatter_input(gradient: torch.Tensor, dtype: torch.dtype,
                              world_size: int, shard_dim: int, output: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Convert each shard directly into the final rank-major RS buffer.

    Avoids materializing both a full reduction-dtype gradient and its concatenated
    permutation. Each destination slice is contiguous, including when the source
    gradient is a transposed view. The caller owns the returned storage until RS
    has finished. Uneven nonzero-dimension shards are rejected by FSDP itself.
    """
    if world_size < 1 or not 0 <= shard_dim < gradient.ndim or gradient.size(shard_dim) % world_size:
        raise ValueError("reduce-scatter packing requires an evenly divisible valid shard dimension")
    shape = list(gradient.shape)
    shape[shard_dim] //= world_size
    result = torch.empty((world_size, *shape), dtype=dtype, device=gradient.device) if output is None else output
    if result.shape != (world_size, *shape) or result.dtype != dtype or result.device != gradient.device:
        raise ValueError("RS packing output has incorrect shape, dtype or device")
    for destination, source in zip(result.unbind(0), gradient.chunk(world_size, dim=shard_dim)):
        destination.copy_(source)
    return result.view(-1)


def _copy_without_bumping_version(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Copy into ``dst`` while preserving its autograd version counter."""
    # pylint: disable=W0212
    with torch.autograd._unsafe_preserve_version_counter(dst):
        dst.copy_(src)


@dataclass
class ReduceScatterCommCtx:
    """Per-parameter reduction output, work and optional producer-stream fence.

    A module gradient context may also produce a result without a collective
    when the shard group has size one. Its event is consumed at the same wait
    boundary as an asynchronous reduce-scatter handle.
    """

    reduce_scatter_output: Optional[torch.Tensor] = None
    reduce_scatter_handle: Optional[dist.Work] = None
    ready_event: Any = None


@dataclass
class AllReduceCommCtx:
    """Per-parameter all-reduce output and asynchronous work."""

    all_reduce_output: Optional[torch.Tensor] = None
    all_reduce_handle: Optional[dist.Work] = None


@dataclass
class AllGatherCommCtx:
    """Per-parameter all-gather output and asynchronous work."""

    allgather_output: Optional[torch.Tensor] = None
    allgather_handle: Optional[dist.Work] = None
    allgather_input: Optional[torch.Tensor] = None


class ParameterHookMigrator:
    """Preserve parameter backward hooks across HSDP parameter replacement."""

    def __init__(self) -> None:
        self._orig_param_hooks: List[Callable] = []
        self._saved_hook_ids: set[int] = set()

    def _save_backward_hooks(self, param: nn.Parameter) -> None:
        """Save backward hooks from a parameter, deduplicated by hook identity."""
        if not hasattr(param, "_backward_hooks") or param._backward_hooks is None:
            return

        for _, hook_func in param._backward_hooks.items():
            hook_func_id = id(hook_func)
            if hook_func_id not in self._saved_hook_ids:
                self._orig_param_hooks.append(hook_func)
                self._saved_hook_ids.add(hook_func_id)

    def _migrate_backward_hooks(self, new_param: nn.Parameter) -> None:
        """Register saved backward hooks on a replacement parameter once."""
        if not self._orig_param_hooks or hasattr(new_param, "migrate_backward_hooks_run_once"):
            return

        for hook_func in self._orig_param_hooks:
            try:
                if new_param.requires_grad:
                    new_param.register_hook(hook_func)
            except RuntimeError:
                # Skip hook registration if the parameter does not require gradients.
                pass
        new_param.migrate_backward_hooks_run_once = True


class HSDPParamV2:
    """
    HSDP parameter.
    """

    def __repr__(self) -> str:
        """Stable debug name used in log lines.

        Prefers the parameter FQN (assigned by the root forward pre-hook); before
        that, falls back to the owning module class plus param name and object id.
        Logging's ``%s`` calls this lazily -- only when a record is emitted.
        """
        fqn = getattr(self, "_param_fqn", None)
        if fqn:
            return str(fqn)
        module_info = getattr(self, "_module_info", None)
        if module_info is not None:
            return f"{module_info.module.__class__.__name__}.{module_info.param_name}@{id(self):x}"
        return f"{self.__class__.__name__}@{id(self):x}"

    def __init__(
        self,
        param: nn.Parameter,
        module_info: ParamModuleInfo,
        mesh_info: DataParallelMeshInfo,
        shard_placement_fn: Optional[Callable[[nn.Parameter], Optional[Shard]]] = None,
        mp_policy: MixedPrecisionPolicy = MixedPrecisionPolicy(),
        offload_policy: Optional[OffloadPolicy] = None,
        device: Optional[torch.device] = None,
        source_shard_info: Optional[SourceShardMetaInfo] = None,
    ) -> None:
        """
        Initialize HSDPParamV2 and shard the parameter.

        Args:
            param (nn.Parameter): The original full parameter to shard.
            module_info (ParamModuleInfo): Ownership and shared-weight metadata.
            mesh_info (DataParallelMeshInfo): Mesh topology for shard/replicate dimensions.
            shard_placement_fn (Callable, optional): Returns a Shard placement for the parameter,
                or None to use default (Shard(0)).
            mp_policy (MixedPrecisionPolicy, optional): Mixed precision dtype policy.
            offload_policy (OffloadPolicy, optional): CPU offload policy.
            device (torch.device, optional): Target device for the sharded parameter.
            source_shard_info (SourceShardMetaInfo, optional): Source TP/EP layout metadata, built by
                the owning ``HSDPStateV2``. Must be supplied (with ``origin_is_dtensor=True``)
                whenever ``param`` is a native DTensor, and omitted otherwise.

        Raises:
            ValueError: If ``source_shard_info.origin_is_dtensor`` disagrees with whether
                ``param`` is a native DTensor.
        """
        self._module_info: ParamModuleInfo = module_info
        self.mesh_info = mesh_info
        self._src_parameter_id = id(param)
        self.device = device
        self.orig_dtype = None
        self.param_dtype = None
        self.reduce_dtype = None
        self.offload_to_cpu: bool = isinstance(offload_policy, CPUOffloadPolicy)
        self.pin_memory = self.offload_to_cpu and cast(CPUOffloadPolicy, offload_policy).pin_memory
        self._parameter_hook_migrator = ParameterHookMigrator()
        # ``source_shard_info`` is built and validated by the owning state
        # (``_build_param_source_shard_info``): for a native DTensor parameter it always
        # describes that parameter's own mesh/placements. Only the agreement
        # between the two is re-checked here, because it is the invariant the
        # sharding math below depends on.
        if isinstance(param, DTensor) != (source_shard_info is not None and source_shard_info.origin_is_dtensor):
            raise ValueError(
                "source_shard_info.origin_is_dtensor must be True exactly for native DTensor parameters, "
                f"got parameter type {type(param).__name__} and source_shard_info={source_shard_info}"
            )
        self.source_shard_info = source_shard_info
        self._orig_param_is_dtensor = source_shard_info is not None and source_shard_info.origin_is_dtensor
        self._orig_dtensor_mesh = source_shard_info.mesh if self._orig_param_is_dtensor else None
        self._orig_dtensor_placements = tuple(source_shard_info.placements) if self._orig_param_is_dtensor else None
        self._storage_source_layout = self._build_storage_source_layout()
        self._spmd_shard_mesh_dim = self.mesh_info.shard_mesh_dim
        self._spmd_replicate_mesh_dim = self.mesh_info.replicate_mesh_dim
        self._owning_scheduler_ref: Optional[weakref.ReferenceType] = None
        self._gather_phase = "forward"
        self._gather_reshard_after_forward = True
        self._mp_policy = mp_policy
        self._extension_inputs = self._extension_local = self._extension_packet = None
        self._unsharded_inner_tensors = []
        self._init_sharded_param(param, shard_placement_fn)
        self.unsharded_accumulated_grad = None
        self._param_fqn: Optional[str] = None
        self.unsharded_param_buffers: List[torch.Tensor] = []
        self.allgather_comm_ctx = AllGatherCommCtx()
        self._post_load_hook_handle = module_info.module.register_load_state_dict_post_hook(
            lambda *args, **kwargs: self.reset_sharded_param()
        )
        self.reduce_scatter_comm_ctx = ReduceScatterCommCtx()
        self.all_reduce_comm_ctx = AllReduceCommCtx()
        self._parameter_hook_migrator._save_backward_hooks(param)
        self._grad = None
        self.pack_reduce_input = os.environ.get("HP_FSDP_PACK_REDUCE_INPUT", "0") == "1"
        # Keep reduce-scatter accumulation in reduce_dtype until the final
        # micro-step performs the optional replicate all-reduce.
        self._reduce_partial_output = None
        self.gradient_scaling_factor = None

    def _get_base_spmd_placements(self) -> tuple:
        if self.source_shard_info is not None:
            # Preserve the source distributed layout and prefix the explicit
            # DP/FSDP mesh dimensions on the unified mesh.
            source_mesh, source_placements = self._storage_source_layout
            self._spmd_mesh = DeviceMesh.concatenate([self.mesh_info.mesh, source_mesh])
            dp_prefix_placements = tuple(Replicate() for _ in range(self.mesh_info.mesh.ndim))
            return dp_prefix_placements + source_placements

        self._spmd_mesh = self.mesh_info.mesh
        return tuple(Replicate() for _ in range(self._spmd_mesh.ndim))

    def _build_storage_source_layout(self) -> tuple[Optional[DeviceMesh], tuple]:
        """Build the immutable source layout used by FSDP storage and reduction.

        Native DTensor parameters may already describe data-parallel axes that
        are also covered by ``mesh_info.mesh``. Exclude those axes from the
        concatenated storage mesh without changing ``source_shard_info``, whose
        mesh and placements always retain the original compute-layout meaning.
        Explicit metadata for plain production-mode parameters already contains
        only its TP/EP source layout and must remain unchanged.

        Ownership is derived from rank topology rather than dimension names:
        a source axis is redundant exactly when varying it at this rank's own
        coordinate never leaves the FSDP domain's rank set. Name matching
        cannot express this because trainer meshes rename flattened data
        axes (e.g. ``dp``/``cp`` become ``fsdp_replicate``/``fsdp_shard``).

        Returns:
            Source mesh and placements to append to the FSDP mesh, or an empty
            layout when this parameter has no source-layout metadata.
        """
        if self.source_shard_info is None:
            return None, ()
        source_mesh = self.source_shard_info.mesh
        source_placements = tuple(self.source_shard_info.placements)
        if not self.source_shard_info.origin_is_dtensor:
            return source_mesh, source_placements

        source_mesh_dim_names = source_mesh.mesh_dim_names or ()
        fsdp_ranks = self._fsdp_domain_ranks()
        coordinate = source_mesh.get_coordinate() if fsdp_ranks is not None else None
        if coordinate is None:
            # Rank topology is unavailable (e.g. a topology-only mesh), so no
            # axis can be proven redundant. Keep the full layout, matching the
            # pre-dedup behavior.
            return source_mesh, source_placements

        storage_dim_names = []
        for dim_index, dim_name in enumerate(source_mesh_dim_names):
            if not self._source_dim_covered_by_fsdp(
                source_mesh, dim_index, coordinate, fsdp_ranks
            ):
                storage_dim_names.append(dim_name)
        storage_dim_names = tuple(storage_dim_names)
        if not storage_dim_names or storage_dim_names == source_mesh_dim_names:
            return source_mesh, source_placements

        placement_by_dim = dict(zip(source_mesh_dim_names, source_placements))
        return (
            source_mesh[storage_dim_names],
            tuple(placement_by_dim[dim_name] for dim_name in storage_dim_names),
        )

    def _fsdp_domain_ranks(self) -> Optional[frozenset]:
        """Ranks owned by this FSDP unit's data-parallel domain.

        Returns ``None`` when the mesh carries no usable rank topology, in
        which case no source axis can be proven redundant.
        """
        mesh = getattr(self.mesh_info, "mesh", None)
        mesh_tensor = getattr(mesh, "mesh", None)
        if not isinstance(mesh_tensor, torch.Tensor):
            return None
        return frozenset(int(rank) for rank in mesh_tensor.flatten().tolist())

    @staticmethod
    def _source_dim_covered_by_fsdp(source_mesh, dim_index, coordinate, fsdp_ranks) -> bool:
        """Whether varying one source dim stays inside the FSDP rank domain.

        The fiber is taken at this rank's own coordinate: peer ranks reached
        by varying a data-parallel axis share this rank's other coordinates
        (e.g. its TP slot), which is exactly the population FSDP reduces over.
        """
        index = list(coordinate)
        mesh_tensor = source_mesh.mesh
        for extent in range(source_mesh.size(dim_index)):
            index[dim_index] = extent
            if int(mesh_tensor[tuple(index)]) not in fsdp_ranks:
                return False
        return True

    def _apply_data_parallel_placements(self, placements: list, shard_placement: Shard) -> tuple:
        if len(placements) != self._spmd_mesh.ndim:
            raise AssertionError(
                f"Expected {self._spmd_mesh.ndim} unified placements, got {len(placements)}: {placements}"
            )
        if (
            isinstance(self.mesh_info, DDPMeshInfo)
            and self._spmd_replicate_mesh_dim is not None
            and not self._orig_param_is_dtensor
        ):
            placements[self._spmd_replicate_mesh_dim] = Replicate()
        if (
            isinstance(self.mesh_info, FSDPMeshInfo)
            and self._spmd_shard_mesh_dim is not None
        ):
            # If TP/EP already shards the same tensor dimension, fully_shard must
            # use StridedShard so the unified placement preserves the intended
            # shard order on the concatenated mesh.
            split_factor = 1
            for mesh_idx, placement in enumerate(placements):
                if mesh_idx == self._spmd_shard_mesh_dim:
                    continue
                if placement.is_shard(shard_placement.dim):
                    split_factor *= self._spmd_mesh.mesh_shape[mesh_idx]
            placements[self._spmd_shard_mesh_dim] = (
                StridedShard(shard_placement.dim, split_factor=split_factor)
                if split_factor > 1
                else shard_placement
            )
        return tuple(placements)

    def _build_sharding_spec(
        self,
        source_param: nn.Parameter,
        source_local_tensor: torch.Tensor,
    ) -> Layout:
        """Build the final layout after data and model parallel sharding.

        A dual-mode parameter is a plain tensor containing only its TP/EP-local
        shard, so its local shape cannot represent the final logical shape.
        Source distribution metadata restores that shape before the FSDP
        placements are applied. This method only constructs the layout and has
        no parameter lifecycle side effects.

        Args:
            source_param: Parameter received before FSDP partitioning.
            source_local_tensor: Local tensor partitioned by FSDP.

        Returns:
            Layout containing all FSDP, TP, and EP placements.
        """
        logical_global_stride = None
        if isinstance(source_param, DTensor):
            logical_global_size = source_param.size()
            logical_global_stride = source_param.layout.tensor_stride
        elif self.source_shard_info is not None:
            source_sharding_spec = Layout.from_device_mesh(self.source_shard_info.mesh)
            source_sharding_spec.set_placements(self.source_shard_info.placements)
            source_sharding_spec.placement_to_tensor_map(source_local_tensor.ndim)
            logical_global_size = source_sharding_spec.get_global_shape(
                source_local_tensor.size()
            )
        else:
            logical_global_size = source_local_tensor.size()

        if logical_global_stride is None:
            logical_global_stride = make_contiguous_strides_for(logical_global_size)

        sharding_spec = Layout.from_device_mesh(self._spmd_mesh)
        sharding_spec.set_placements(self._spmd_placements)
        sharding_spec.placement_to_tensor_map(source_local_tensor.ndim)
        sharding_spec.set_tensor_meta(
            logical_global_size,
            logical_global_stride,
            source_local_tensor.dtype,
        )
        return sharding_spec

    @property
    def reduce_partial_output(self) -> Optional[torch.Tensor]:
        """Return reduce-scatter results accumulated before the final micro-step."""
        return self._reduce_partial_output

    @reduce_partial_output.setter
    def reduce_partial_output(self, value: Optional[torch.Tensor]) -> None:
        self._reduce_partial_output = value

    def reduce_comm_dtype(self, grad: Optional[torch.Tensor] = None) -> torch.dtype:
        """Resolve the communication dtype owned by this parameter.

        Args:
            grad: Optional gradient used when no mixed-precision reduction dtype
                is configured.

        Returns:
            The dtype used by reduce-scatter and all-reduce buffers.
        """
        if self.reduce_dtype is not None:
            return self.reduce_dtype
        if grad is not None:
            return grad.dtype
        if self.unsharded_accumulated_grad is not None:
            return self.unsharded_accumulated_grad_data.dtype
        if self.unsharded_param.grad is not None:
            return self.unsharded_grad_data.dtype
        return self.param_dtype or self.orig_dtype

    def wait_reduce_scatter(self) -> None:
        """Wait before reading the result or releasing the transferred input.

        The current gradient slots belong to a later backward and must remain
        untouched. Results stay in ``reduce_scatter_comm_ctx`` until consumed.
        """
        if getattr(self.reduce_scatter_comm_ctx, "ready_event", None) is not None:
            torch.get_device_module(self.device).current_stream(self.device).wait_event(
                self.reduce_scatter_comm_ctx.ready_event)
            self.reduce_scatter_comm_ctx.ready_event = None
        if self.reduce_scatter_comm_ctx.reduce_scatter_handle is not None:
            self.reduce_scatter_comm_ctx.reduce_scatter_handle.wait()
            self._grad.untyped_storage().resize_(0)
            self._grad = None
            self.reduce_scatter_comm_ctx.reduce_scatter_handle = None

    def reduce_scatter_output(self) -> Optional[torch.Tensor]:
        """Return the sharded gradient after waiting for its reduction."""
        self.wait_reduce_scatter()
        return self.reduce_scatter_comm_ctx.reduce_scatter_output

    def clear_reduce_scatter_output(self) -> None:
        """Clear the reduce-scatter output tensor to free memory."""
        self.wait_reduce_scatter()
        self.reduce_scatter_comm_ctx.reduce_scatter_output = None
        self._grad = None

    def all_reduce_output(self) -> Optional[torch.Tensor]:
        """
        Get the all-reduce output tensor and wait for asynchronous operation to complete.

        Returns:
            torch.Tensor: The reduced gradient tensor after all-reduce operation.
        """
        if self.all_reduce_comm_ctx.all_reduce_handle is not None:
            self.all_reduce_comm_ctx.all_reduce_handle.wait()
            self.all_reduce_comm_ctx.all_reduce_handle = None
        return self.all_reduce_comm_ctx.all_reduce_output

    def clear_all_reduce_output(self) -> None:
        """Clear the all-reduce output tensor to free memory."""
        self.all_reduce_comm_ctx.all_reduce_output = None

    def clear_unsharded_source_grad(self) -> None:
        """Clear the live unsharded gradient or its accumulated buffer."""
        if self.unsharded_accumulated_grad_data is not None:
            self.unsharded_accumulated_grad = None
        elif self.unsharded_param.grad is not None:
            self.unsharded_param.grad = None

    def apply_reduced_grad(self, reduced_grad: torch.Tensor) -> bool:
        """
        Apply reduced gradient to the sharded parameter.

        Reshapes ``reduced_grad`` to match the local shard, optionally
        offloads to CPU, then accumulates or assigns onto
        ``hsdp_param.sharded_param.grad``.

        Args:
            reduced_grad (torch.Tensor): Gradient after reduce-scatter
                and/or all-reduce.

        Returns:
            Whether the current stream must synchronize for CPU offload.
        """
        sharded_grad = None
        if not self.apply_grad_on_fp32_main_grad:
            sharded_grad = self.sharded_param.grad
        else:
            if not hasattr(self.sharded_param, "main_grad"):
                self.sharded_param.main_grad = None
            sharded_grad = self.sharded_param.main_grad
        reduced_grad = (
            reduced_grad.reshape(-1)
            .narrow(0, 0, self.sharded_size.numel())
            .view(self.sharded_size)
        )
        if (
            not self.apply_grad_on_fp32_main_grad
            and reduced_grad.dtype != self.orig_dtype
        ):
            reduced_grad = reduced_grad.to(self.orig_dtype)
        to_accumulate_grad = sharded_grad is not None
        need_synchronize = False
        if self.offload_to_cpu:
            non_blocking = self.pin_memory and not to_accumulate_grad
            reduced_grad = reduced_grad.to(
                torch.device("cpu"), non_blocking=non_blocking
            )
            need_synchronize = True
        if sharded_grad is None:
            if not self.apply_grad_on_fp32_main_grad:
                self.sharded_param.grad = self.to_sharded_dtensor(reduced_grad)
            else:
                self.sharded_param.main_grad = self.to_sharded_dtensor(reduced_grad)
                self.sharded_param.grad = None
        else:
            if not self.apply_grad_on_fp32_main_grad:
                self.sharded_param.grad._local_tensor += reduced_grad
            else:
                self.sharded_param.main_grad._local_tensor += reduced_grad
                self.sharded_param.grad = None
        return need_synchronize

    def _resolve_hsdp_placement(
        self,
        param: nn.Parameter,
        shard_placement_fn: Optional[Callable],
    ) -> Shard:
        """Validate and normalize the fully_shard placement for one parameter."""
        if param.device != self.device and param.device.type != "meta":
            raise AssertionError(
                f"Expects the parameter to already be moved to device {self.device} but got {param.device}"
            )

        hsdp_placement = shard_placement_fn(param) if shard_placement_fn else None
        if hsdp_placement is None:
            hsdp_placement = Shard(0)
        elif hsdp_placement.dim < 0:
            # if dim is negative, add the number of dimensions of the parameter
            hsdp_placement = Shard(hsdp_placement.dim + param.ndim)

        if not isinstance(hsdp_placement, Shard):
            raise AssertionError(
                f"Expected Shard, got {type(hsdp_placement)}: {hsdp_placement}"
            )
        return hsdp_placement

    def _init_shard_placements(
        self,
        param_data: torch.Tensor,
        shard_dim: int,
        base_placements: list,
    ) -> None:
        """Build data-parallel placements for the local shard."""
        if shard_dim != 0 and param_data.size(shard_dim) % self.shard_world_size != 0:
            raise NotImplementedError(
                f"fully_shard only supports uneven sharding on dim=0, but parameter "
                f"{self._module_info.param_name} has shape {tuple(param_data.shape)}, "
                f"shard dim {shard_dim}, and world size {self.shard_world_size}"
            )
        spmd_placements = list(
            self._apply_data_parallel_placements(
                base_placements,
                self.hsdp_placement,
            )
        )
        if param_data.size(shard_dim) % self.shard_world_size != 0:
            if self._spmd_shard_mesh_dim is None:
                raise AssertionError("Uneven FSDP sharding requires a shard mesh dimension")
            fsdp_placement = spmd_placements[self._spmd_shard_mesh_dim]
            if isinstance(fsdp_placement, StridedShard):
                fsdp_placement = StridedShard(
                    fsdp_placement.dim,
                    fsdp_placement.split_factor,
                    uneven_shard=True,
                )
            else:
                fsdp_placement = Shard(fsdp_placement.dim, uneven_shard=True)
            spmd_placements[self._spmd_shard_mesh_dim] = fsdp_placement
        self._spmd_placements = tuple(spmd_placements)

    @torch.no_grad()
    def _init_sharded_param(
        self,
        param: nn.Parameter,
        shard_placement_fn: Optional[Callable],
    ) -> None:
        """Initialize the persistent sharded parameter and communication storage."""
        hsdp_placement = self._resolve_hsdp_placement(param, shard_placement_fn)
        self.hsdp_placement = hsdp_placement
        base_placements = list(self._get_base_spmd_placements())
        param_data = param.to_local() if self._orig_param_is_dtensor else param
        shard_dim = hsdp_placement.dim
        if param_data.ndim == 0:
            raise ValueError("fully_shard does not support scalar parameters")
        if shard_dim < 0 or shard_dim >= param_data.ndim:
            raise ValueError(
                f"Invalid fully_shard dim {shard_dim} for parameter "
                f"{self._module_info.param_name} with shape {tuple(param_data.shape)}"
            )
        self._orig_size = param_data.size()
        self._contiguous_orig_stride = make_contiguous_strides_for(self._orig_size)

        if isinstance(self.mesh_info, FSDPMeshInfo):
            self.shard_rank = self.mesh_info.shard_mesh_rank
            self.shard_world_size = self.mesh_info.shard_mesh_size
        else:
            self.shard_rank = 0
            self.shard_world_size = 1
        if isinstance(self.mesh_info, DDPMeshInfo):
            self.replicate_world_size = self.mesh_info.replicate_mesh_size
        else:
            self.replicate_world_size = 1
        self.is_replicate_param = isinstance(self.mesh_info, DDPMeshInfo) and not isinstance(
            self.mesh_info, HSDPMeshInfo
        )

        self._init_shard_placements(
            param_data,
            shard_dim,
            base_placements,
        )

        chunks = torch.chunk(param_data, self.shard_world_size, dim=shard_dim)
        if self.shard_rank < len(chunks):
            local_shard = chunks[self.shard_rank]
        else:
            empty_slice = [slice(None)] * param_data.ndim
            empty_slice[shard_dim] = slice(param_data.size(shard_dim), None)
            local_shard = param_data[tuple(empty_slice)]
        sharded_param = local_shard.clone().contiguous()
        self._init_extensions(sharded_param)
        original_hooks = any(
            callable(getattr(param_data, name, None)) for name in ("fsdp_pre_all_gather", "fsdp_post_all_gather")
        )
        if original_hooks and not self.has_all_gather_extension:
            raise ValueError("parameter sharding lost its Tensor all-gather hook representation")
        self.sharded_size = sharded_param.size()
        self.contiguous_sharded_stride = make_contiguous_strides_for(self.sharded_size)
        self.padded_sharded_param_size = chunks[0].size()
        if self.offload_to_cpu and not sharded_param.is_meta:
            sharded_param = sharded_param.cpu()
            if self.pin_memory:
                sharded_param = sharded_param.pin_memory()

        if self.sharded_size == self.padded_sharded_param_size:
            self._sharded_param_data = sharded_param.view(-1)
        else:
            padded_sharded_param = sharded_param.new_zeros(self.padded_sharded_param_size)
            if self.pin_memory and not padded_sharded_param.is_meta:
                padded_sharded_param = padded_sharded_param.pin_memory()
            if sharded_param.numel() > 0:
                padded_sharded_param.narrow(
                    shard_dim,
                    0,
                    self.sharded_size[shard_dim],
                ).copy_(sharded_param)
            self._sharded_param_data = padded_sharded_param.view(-1)
            sharded_param = padded_sharded_param.narrow(
                shard_dim,
                0,
                self.sharded_size[shard_dim],
            )

        self._sharding_spec = self._build_sharding_spec(param, param_data)

        self.sharded_param = nn.Parameter(self.to_sharded_dtensor(sharded_param))
        local_tensor = self.sharded_param._local_tensor
        self._init_extensions(local_tensor)
        self.sharded_param._layout = self._sharding_spec
        self.sharded_param._placements = tuple(self._sharding_spec.placements)
        self.sharded_param.requires_grad_(param.requires_grad)
        self._setattr_on_modules(self.sharded_param)
        # after init, self.sharded_param replaces original param, gradients must accumulate to this Parameter's grad
        self.sharded_param._hsdp_param_initialized = True
        self.sharded_state = ShardedState.SHARDED
        self.param_dtype = None
        self.reduce_dtype = None

    def init_dtype_attrs(self, mp_policy: MixedPrecisionPolicy) -> None:
        """Initialize dtype attributes, applying source-parameter overrides before policy defaults."""
        custom_dtypes = (mp_policy.custom_params or {}).get(self._src_parameter_id, {})
        param_dtype = custom_dtypes.get("param_dtype", mp_policy.param_dtype)
        reduce_dtype = custom_dtypes.get("reduce_dtype", mp_policy.reduce_dtype)
        self.orig_dtype = self.sharded_param.dtype
        if reduce_dtype == param_dtype:
            reduce_dtype = None
        if param_dtype == self.orig_dtype:
            param_dtype = None
        self.param_dtype = param_dtype
        self.reduce_dtype = reduce_dtype
        self.apply_grad_on_fp32_main_grad = mp_policy.apply_grad_on_fp32_main_grad

    def init_unsharded_param_buffers(
        self,
        all_gather_input_numels: list[int],
        all_gather_input_dtypes: list[torch.dtype],
        world_size: int,
        device: torch.device,
        force_recreate: bool = False,
    ):
        """
        Allocate buffers that hold unsharded parameter data.

        Args:
            all_gather_input_numels: Number of elements per input shard.
            all_gather_input_dtypes: Dtype of each input shard.
            world_size: Number of ranks in the shard process group.
            device: Device on which to allocate the output buffers.
            force_recreate: If True, always recreate buffers even if already initialized.
        """
        if self.has_all_gather_extension:
            buffers = self.unsharded_param_buffers
            self.unsharded_param_buffers = [
                (
                    buffers[index]
                    if index < len(buffers)
                    and buffers[index].numel() == numel * world_size
                    and buffers[index].dtype == dtype
                    and buffers[index].device == device
                    else torch.empty(numel * world_size, dtype=dtype, device=device)
                )
                for index, (numel, dtype) in enumerate(zip(all_gather_input_numels, all_gather_input_dtypes))
            ]
            return
        if not force_recreate and len(self.unsharded_param_buffers) > 0:
            return  # already initialized
        if force_recreate and hasattr(self, "_unsharded_param"):
            raise RuntimeError(
                "Cannot recreate unsharded_param_buffers after initializing the stable unsharded parameter."
            )
        self.unsharded_param_buffers = [
            torch.empty(torch.Size([numel * world_size]), dtype=dtype, device=device)
            for numel, dtype in zip(all_gather_input_numels, all_gather_input_dtypes)
        ]

    def init_unsharded_param(self) -> None:
        """Initialize the stable unsharded parameter from its final output storage."""
        if self.has_all_gather_extension:
            self._post_all_gather_extension()
            return
        if len(self.unsharded_param_buffers) != 1:
            raise AssertionError(f"Expected 1 unsharded_param_buffer, got {len(self.unsharded_param_buffers)}")

        if self.allgather_comm_ctx.allgather_output is not None:
            packed_shape = list(self.sharded_size)
            packed_shape[0] *= self.shard_world_size
            chunks = torch.chunk(
                self.allgather_comm_ctx.allgather_output.view(packed_shape),
                self.shard_world_size,
                dim=0,
            )
            # pylint: disable=W0212
            with torch.autograd._unsafe_preserve_version_counter(self.unsharded_param_buffers[0]):
                torch.cat(
                    chunks,
                    dim=self.hsdp_placement.dim,
                    out=self.unsharded_param_buffers[0].view(self._orig_size),
                )
            self.allgather_comm_ctx.allgather_output.untyped_storage().resize_(0)
            self.allgather_comm_ctx.allgather_output = None

        if hasattr(self, "_unsharded_param"):
            # Autograd attaches gradients to the parameter object captured in forward.
            # Keep that Parameter and its .data binding for its lifetime. Refresh
            # values by writing into its existing storage at each unshard.
            return

        unsharded_param = torch.as_strided(
            self.unsharded_param_buffers[0],
            size=self._orig_size,
            stride=self._contiguous_orig_stride,
            storage_offset=0,
        )
        if self.source_shard_info is not None and self.source_shard_info.origin_is_dtensor:
            unsharded_param = DTensor.from_local(
                unsharded_param,
                self.source_shard_info.mesh,
                self.source_shard_info.placements,
            )
        self._unsharded_param = nn.Parameter(
            unsharded_param,
            requires_grad=self.sharded_param.requires_grad,
        )

    def to_sharded(self) -> None:
        """Install the sharded parameter on managed modules and update state."""
        self._setattr_on_modules(self.sharded_param)
        if self.has_all_gather_extension or self.unsharded_param_buffers[0] is not self._sharded_param_data:
            self.free_unsharded_param()
        self.sharded_state = ShardedState.SHARDED

    def to_unsharded(self) -> None:
        """Install the unsharded parameter on managed modules and update state."""
        set_requires_grad_if_needed(self.sharded_param, self._unsharded_param)
        self._setattr_on_modules(self._unsharded_param)
        self.sharded_state = ShardedState.UNSHARDED

    def _setattr_on_modules(self, param: nn.Parameter) -> None:
        """Set parameter on module and shared modules, preserving pointer consistency."""
        if getattr(self._module_info.module.__setattr__, "__func__", None) is nn.Module.__setattr__:
            # fast path
            self._module_info.module._parameters[self._module_info.param_name] = param
        else:
            # slow path
            setattr(self._module_info.module, self._module_info.param_name, param)
        self._parameter_hook_migrator._save_backward_hooks(self.sharded_param)
        self._parameter_hook_migrator._migrate_backward_hooks(param)
        # Iterate through all modules that share this parameter to prevent pointer desync.
        for shared_module, shared_param_name in zip(
            self._module_info.shared_modules, self._module_info.shared_param_names
        ):
            if getattr(shared_module.__setattr__, "__func__", None) is nn.Module.__setattr__:
                shared_module._parameters[shared_param_name] = param
            else:
                setattr(shared_module, shared_param_name, param)

    def to_sharded_dtensor(self, tensor: torch.Tensor) -> DTensor:
        """
        Converts a local tensor representing either the sharded parameter or
        sharded gradient to DTensor.

        The parameter-owned sharding specification already contains the
        logical shape, stride, dtype, and placements. Reusing it avoids the
        metadata deepcopy performed by ``DTensor.from_local`` when explicit
        shape and stride are supplied. The returned DTensor intentionally
        shares this layout with the sharded parameter.
        """
        return DTensor.from_local_with_layout(
            tensor,
            self._sharding_spec,
            shape=self._sharding_spec.tensor_shape,
        )

    def to_accumulated_grad_if_needed(self) -> None:
        """Move the current unsharded gradient into the accumulation buffer."""
        if not hasattr(self, "_unsharded_param") or self._unsharded_param.grad is None:
            return
        # Keep local gradients alive across no-sync / delayed-sync steps even
        # after the parameter transitions back to the sharded view.
        unsharded_grad = self._unsharded_param.grad
        self._unsharded_param.grad = None
        if self.reduce_dtype is not None and unsharded_grad.dtype != self.reduce_dtype:
            unsharded_grad = unsharded_grad.to(self.reduce_dtype)
        if self.unsharded_accumulated_grad is None:
            self.unsharded_accumulated_grad = unsharded_grad
        else:
            self.unsharded_accumulated_grad += unsharded_grad

    def accumulate_unsharded_grad_if_needed(self) -> None:
        """Add the current unsharded gradient to an existing accumulation buffer."""
        if not hasattr(self, "_unsharded_param"):
            return
        if (
            self.unsharded_accumulated_grad is not None
            and self.unsharded_param.grad is not None
        ):
            grad = self.unsharded_param.grad
            if self.reduce_dtype is not None and grad.dtype != self.reduce_dtype:
                grad = grad.to(self.reduce_dtype)
            self.unsharded_param.grad = None
            self.unsharded_accumulated_grad += grad

    def alloc_unsharded_param_buffers(self) -> None:
        """
        Restore unsharded parameter buffers to their full capacity.
        unsharded_param_buffer is the final storage which should be reffereced by self._unsharded_param
        """
        for tensor in self.unsharded_param_buffers:
            expected_size = tensor.numel() * tensor.itemsize
            storage = tensor.untyped_storage()
            if storage.size() != expected_size:
                storage.resize_(expected_size)

    def free_unsharded_param(self) -> None:
        """Release storage of the unsharded parameter buffers."""
        for tensor in (*self.unsharded_param_buffers, *getattr(self, "_unsharded_inner_tensors", ())):
            storage = tensor.untyped_storage()
            if storage.size() != 0:
                storage.resize_(0)
        self._representation_phase = None

    @property
    def all_gather_inputs(self) -> list[torch.Tensor]:
        """Return the local sharded tensor to use as input for all-gather, applying dtype cast if needed."""
        self._assert_in_states(ShardedState.SHARDED)
        if self.has_all_gather_extension:
            return self._extension_all_gather_inputs()
        sharded_param_data = self._sharded_param_data
        if self.offload_to_cpu:
            sharded_param_data = sharded_param_data.to(self.device, non_blocking=True)
        if self.param_dtype is not None and self.param_dtype != sharded_param_data.dtype:
            return [sharded_param_data.to(self.param_dtype)]
        return [sharded_param_data]

    @property
    def unsharded_param(self) -> nn.Parameter:
        """Return the full unsharded parameter after all-gather."""
        return self._unsharded_param

    @property
    def unsharded_grad_data(self) -> torch.Tensor:
        """
        Get the unsharded gradient data as a local tensor.
        """
        return self._unsharded_param.grad

    @property
    def unsharded_accumulated_grad_data(self) -> torch.Tensor:
        """
        Get the unsharded accumulated gradient data as a local tensor.
        """
        return self.unsharded_accumulated_grad

    def _assert_in_states(self, *states: ShardedState) -> None:
        """Assert current state is one of expected states."""
        if self.sharded_state not in states:
            raise AssertionError(
                f"Expected sharded_state in {states}, got {self.sharded_state}"
            )

    def _resolve_reset_param(self):
        """Resolve the (possibly swapped) module param for ``reset_sharded_param``.

        Refreshes ``self.sharded_param`` for the DTensor case and returns the
        current module parameter for the caller to re-shard.
        """
        module_info = self._module_info
        new_param = getattr(module_info.module, module_info.param_name)
        if new_param is self.sharded_param:
            return new_param
        # Ensure object identity is preserved after parameter conversion.
        if torch.__future__.get_swap_module_params_on_conversion():
            raise AssertionError(
                f"Expects swap_tensors to preserve object but got {new_param} "
                f"instead of {self.sharded_param}"
            )
        if isinstance(new_param, DTensor):
            self.sharded_param = new_param
            if not getattr(self.sharded_param, "_hsdp_param_initialized", None):
                # reset _hsdp_param_initialized flag.
                self.sharded_param._hsdp_param_initialized = True
        # If new_param is a plain Tensor, keep the existing 'self.sharded_param' ref;
        # only its _local_tensor / _sharded_param_data are refreshed below.
        return new_param

    def _is_same_sharded_local_tensor(self, local_tensor: torch.Tensor) -> bool:
        """Return whether communication storage already aliases the local tensor."""
        if not isinstance(self._sharded_param_data, torch.Tensor):
            return False
        sharded_data_ptr = self._sharded_param_data.untyped_storage().data_ptr()
        return (
            # Empty shards may have a zero data pointer and must still be rebuilt.
            sharded_data_ptr > 0
            and sharded_data_ptr == local_tensor.untyped_storage().data_ptr()
        )

    def _validate_reset_local_tensor(
        self,
        local_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """Validate the actual local shape after parameter conversion."""
        if local_tensor.size() != self.sharded_size:
            raise AssertionError(
                f"Expected sharded_size to be {self.sharded_size}, got {local_tensor.size()}"
            )
        return local_tensor

    def _pin_reset_local_tensor_if_needed(
        self,
        local_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, bool]:
        """Move reset storage to pinned CPU memory when the policy requires it."""
        if self.pin_memory and not local_tensor.is_pinned():
            return local_tensor.cpu().pin_memory(), True
        return local_tensor, False

    def _refresh_sharded_local_tensor(
        self,
        local_tensor: torch.Tensor,
        shard_dim: int,
    ) -> None:
        """Rebuild padded communication storage and refresh the DTensor local view."""
        # A converted parameter may still reference the forward graph through
        # DTensor's local TensorImpl.  Storage owned by HSDP must be an
        # off-graph leaf so this reference cannot retain the previous device
        # allocation after an offload or parameter conversion.
        local_tensor = local_tensor.detach()
        actual_shard_length = self.sharded_size[shard_dim]
        if self.sharded_size == self.padded_sharded_param_size:
            local_tensor = local_tensor.contiguous()
            self._sharded_param_data = local_tensor.view(-1)
            # Keep the communication view's base non-trainable while the
            # local shard has its own requires_grad flag and shared storage.
            local_view = local_tensor.detach()
        else:
            padded_local_tensor = local_tensor.new_zeros(self.padded_sharded_param_size)
            if self.pin_memory:
                padded_local_tensor = padded_local_tensor.pin_memory()
            if local_tensor.numel() > 0:
                padded_local_tensor.narrow(
                    shard_dim,
                    0,
                    actual_shard_length,
                ).copy_(local_tensor)
            self._sharded_param_data = padded_local_tensor.view(-1)
            local_view = padded_local_tensor.narrow(
                shard_dim,
                0,
                actual_shard_length,
            ).detach()
        set_requires_grad_if_needed(self.sharded_param, local_view)
        self.sharded_param._local_tensor = local_view
        self._update_shardedparam_storage_forcely()
        if not self.sharded_param._local_tensor.is_contiguous():
            raise AssertionError(
                "Expected sharded_param._local_tensor to be contiguous"
            )

    def reset_sharded_param(self) -> None:
        """Reset sharded param after load_state_dict.

        This method may replace the DTensor local storage.  It intentionally
        detaches the rebuilt persistent storage from autograd because it is
        not part of a forward computation.
        """
        reference = getattr(self, "_owning_scheduler_ref", None)
        scheduler = reference() if reference is not None else None
        if scheduler is not None and (
            getattr(scheduler.hsdp_state.param_group, "_extension_gathers", ())
            or (self.has_all_gather_extension and scheduler.hsdp_state._all_gather_started)
        ):
            scheduler.hsdp_state.discard_pending_gather()
        if getattr(self, "_extension_packet", None) is not None:
            self.discard_extension_request()
        new_param = self._resolve_reset_param()
        local_tensor = new_param._local_tensor if isinstance(new_param, DTensor) else new_param
        if local_tensor.is_meta:
            return
        # local_tensor can be padded twice
        # 1st time in fully_shard(model)
        # 2nd time in model(input) lazy_init
        # 2nd time should be no-op if parameters remain unchanged
        # 2nd time shouldn't be no-op if people call model.load_state_dict(...) before lazy_init
        # this makes it possible for trainer to call `sd = model.state_dict()` before the training loop
        # and use `sd` without calling .state_dict() per iteration
        same_local_tensor = self._is_same_sharded_local_tensor(local_tensor)
        shard_dim = self.hsdp_placement.dim
        if not same_local_tensor:
            local_tensor = self._validate_reset_local_tensor(local_tensor)
        local_tensor, pinned_local_tensor = self._pin_reset_local_tensor_if_needed(local_tensor)
        if not isinstance(self.sharded_param, DTensor):
            raise AssertionError(f"Expected DTensor, got {type(self.sharded_param)}")
        # A subclass replacement can change the hook receiver while sharing storage.
        # pylint: disable=unidiomatic-typecheck
        if not same_local_tensor or pinned_local_tensor or type(local_tensor) is not self._sharded_local_tensor_type:
            self._refresh_sharded_local_tensor(local_tensor, shard_dim)
        self._sharding_spec.set_tensor_meta(
            self._sharding_spec.tensor_shape,
            self._sharding_spec.tensor_stride,
            local_tensor.dtype,
        )
        self.sharded_param._layout = self._sharding_spec
        self.sharded_param._placements = tuple(self._sharding_spec.placements)
        self._init_extensions(self.sharded_param._local_tensor)
        if self.has_all_gather_extension:
            self.init_dtype_attrs(self._mp_policy)
            if hasattr(self, "_unsharded_param") and self._unsharded_param.dtype != (
                self.param_dtype or self.orig_dtype
            ):
                raise ValueError(
                    "changing the reconstructed all-gather parameter dtype requires rebuilding the FSDP unit"
                )
        # After ``to_empty`` replaces the module parameter with a plain tensor,
        # re-install the DTensor ``nn.Parameter`` so the optimizer and forward
        # hooks see the correct object.  Idempotent when the module already
        # holds ``self.sharded_param`` (same data_ptr → no-op in practice).
        self._setattr_on_modules(self.sharded_param)

    def _update_shardedparam_storage_forcely(self,):
        sharded_param_data = self.sharded_param.data
        local_tensor_data = self.sharded_param._local_tensor.data
        if (
            sharded_param_data.device != local_tensor_data.device
            or sharded_param_data.data_ptr() != local_tensor_data.data_ptr()
        ):
            local_tensor_data.requires_grad_(self.sharded_param.requires_grad)
            # TensorImpl keeps storage_ptr, storage_offset, sizes, strides, dtype and metadatas
            # so swap TensorImpl can make self.sharded_param ref the self.sharded_param._local_tensor's TensorImpl
            # local_tensor_data TensorImpl will deconstruct after this function finish.
            torch._C._swap_tensor_impl(self.sharded_param, local_tensor_data)  # pylint: disable=W0212

    @torch.no_grad()
    def _get_unsharded_param_data(self, async_op: bool = False) -> None:
        """
        Perform all-gather to get unsharded parameter data.

        Args:
            async_op: Whether to execute asynchronously.

        The output buffer and optional asynchronous handle are stored in the
        parameter communication context.
        """
        if self.has_all_gather_extension:
            inputs = tuple(self.all_gather_inputs)
            self._extension_packet = launch_all_gather(
                inputs,
                self.shard_world_size,
                self.shard_rank,
                getattr(self.mesh_info, "shard_process_group", None),
                async_op=async_op,
            )
            self.init_unsharded_param_buffers(
                [value.numel() for value in inputs],
                [value.dtype for value in inputs],
                self.shard_world_size,
                self.device,
            )
            return
        all_gather_input = self.all_gather_inputs[0]

        if self.shard_world_size <= 1 or self.mesh_info.shard_process_group is None:
            if len(self.unsharded_param_buffers) == 0:
                self.unsharded_param_buffers = [all_gather_input]
            elif self.unsharded_param_buffers[0] is not all_gather_input:
                # if param_dtype cast or tensor.to caused by cpu_offload
                self.alloc_unsharded_param_buffers()
                _copy_without_bumping_version(self.unsharded_param_buffers[0], all_gather_input)
            self.allgather_comm_ctx.allgather_output = None
            self.allgather_comm_ctx.allgather_handle = None
            return

        self.init_unsharded_param_buffers(
            all_gather_input_numels=[all_gather_input.numel()],
            all_gather_input_dtypes=[all_gather_input.dtype],
            world_size=self.shard_world_size,
            device=self.device,
        )
        self.alloc_unsharded_param_buffers()

        self.allgather_comm_ctx.allgather_input = all_gather_input
        self.allgather_comm_ctx.allgather_output = self.unsharded_param_buffers[0]
        if self.hsdp_placement.dim != 0:
            # Non-dim-0 sharding uses an extra all-gather buffer before
            # restoring the original dimension with chunk + cat.
            self.allgather_comm_ctx.allgather_output = torch.empty_like(self.unsharded_param_buffers[0])
        # pylint: disable=W0212
        with torch.autograd._unsafe_preserve_version_counter(self.allgather_comm_ctx.allgather_output):
            self.allgather_comm_ctx.allgather_handle = dist.all_gather_into_tensor(
                self.allgather_comm_ctx.allgather_output,
                all_gather_input,
                group=self.mesh_info.shard_process_group,
                async_op=async_op,
            )

        if self.allgather_comm_ctx.allgather_output is self.unsharded_param_buffers[0]:
            self.allgather_comm_ctx.allgather_output = None

    def unshard(self, async_op: bool = False) -> None:
        """Start gathering the full parameter when no gather is already pending.

        Args:
            async_op: Whether to launch the all-gather asynchronously.
        """
        if self.allgather_comm_ctx.allgather_handle is not None or getattr(self, "_extension_packet", None) is not None:
            # Already triggered by HSDPState.prefetch(), so return directly.
            return  # no-op
        self._get_unsharded_param_data(async_op=async_op)

    def wait_for_unshard(self) -> None:
        """Wait for the parameter all-gather and expose the unsharded parameter."""
        self._assert_in_states(ShardedState.SHARDED)

        if self.has_all_gather_extension:
            packet = self._extension_packet
            if packet is not None:
                wait_all_gather(packet)
                self.alloc_unsharded_param_buffers()
                copy_out_all_gather(packet, self.unsharded_param_buffers)
            self.init_unsharded_param()
            self.to_unsharded()
            return
        if self.allgather_comm_ctx.allgather_handle is not None:
            self.allgather_comm_ctx.allgather_handle.wait()
            self.allgather_comm_ctx.allgather_handle = None

        all_gather_input = self.allgather_comm_ctx.allgather_input
        if all_gather_input is not None and self.device.type != "cpu":
            # A prefetched gather may be waited on a different stream. Its input
            # must survive backend wait cleanup, which may release saved tensors.
            # Record afterwards so that cleanup cannot erase this dependency.
            stream = torch.get_device_module(self.device).current_stream(self.device)
            all_gather_input.record_stream(stream)
            self.unsharded_param_buffers[0].record_stream(stream)
            if self.allgather_comm_ctx.allgather_output is not None:
                self.allgather_comm_ctx.allgather_output.record_stream(stream)
        self.allgather_comm_ctx.allgather_input = None

        self.init_unsharded_param()
        self.to_unsharded()

    def shard(self) -> None:
        """
        Transition parameter from unsharded back to sharded state.
        """
        self._assert_in_states(ShardedState.UNSHARDED)
        self.to_sharded()

    def reduce_scatter_grad(
        self,
        async_op: bool = True,
        reduce_op: Optional[dist.ReduceOp] = dist.ReduceOp.AVG,
        output_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Perform reduce-scatter on gradient to reduce and shard the full gradient.

        Args:
            async_op: Whether to execute asynchronously.
            reduce_op: do reduce-scatter avg or sum.
            output_buffer: Optional pre-allocated output buffer for fused all-reduce.
                          When provided, reduce_scatter writes directly into this buffer,
                          enabling zero-copy fusion with subsequent all_reduce operations.
                          The buffer must have ``padded_sharded_param_size.numel()`` elements
                          and the reduction dtype.
        """
        if (
            self.reduce_scatter_comm_ctx.reduce_scatter_handle is not None
            or self.reduce_scatter_comm_ctx.reduce_scatter_output is not None
        ):
            raise RuntimeError("Consume the previous ReduceScatter before reusing its communication slot")
        if self.unsharded_accumulated_grad is not None:
            self._grad = self.unsharded_accumulated_grad_data
            self.unsharded_accumulated_grad = None
        else:
            self._grad = self.unsharded_grad_data
            self.unsharded_param.grad = None
        shard_dim = self.hsdp_placement.dim
        if getattr(self, "pack_reduce_input", False) and self.shard_world_size > 1 and shard_dim != 0:
            self._grad = pack_reduce_scatter_input(
                self._grad, self.reduce_comm_dtype(self._grad), self.shard_world_size, shard_dim)
        else:
            self._grad = self._grad.to(self.reduce_comm_dtype(self._grad))
            shard_dim = self.hsdp_placement.dim
            if self.shard_world_size <= 1:
                self._grad = self._grad.contiguous().view(-1)
            elif shard_dim != 0:
                grad_chunks = torch.chunk(self._grad, self.shard_world_size, dim=shard_dim)
                self._grad = torch.cat(grad_chunks, dim=0).contiguous().view(-1)
                grad_chunks = None
            else:
                padded_unsharded_dim0 = self.padded_sharded_param_size[0] * self.shard_world_size
                if self._grad.size(0) != padded_unsharded_dim0:
                    padded_unsharded_size = torch.Size((padded_unsharded_dim0, *self._grad.shape[1:]))
                    padded_grad = self._grad.new_zeros(padded_unsharded_size)
                    padded_grad.narrow(0, 0, self._grad.size(0)).copy_(self._grad)
                    self._grad = padded_grad
                self._grad = self._grad.contiguous().view(-1)
        apply_gradient_scaling_factor(self._grad, self.gradient_scaling_factor)

        shard_process_group = self.mesh_info.shard_process_group if isinstance(self.mesh_info, FSDPMeshInfo) else None
        if shard_process_group is None or self.shard_world_size <= 1:
            if output_buffer is not None:
                output_buffer.copy_(self._grad)
                self.reduce_scatter_comm_ctx.reduce_scatter_output = output_buffer
            else:
                self.reduce_scatter_comm_ctx.reduce_scatter_output = self._grad
            self.reduce_scatter_comm_ctx.reduce_scatter_handle = None
            self._grad = None
            return

        # Calculate output size
        output_numel = self._grad.numel() // self.shard_world_size
        # Use provided output buffer or allocate a new one
        if output_buffer is not None:
            if output_buffer.numel() != output_numel:
                raise ValueError(
                    f"output_buffer size mismatch: expected {output_numel}, got {output_buffer.numel()}"
                )
            if output_buffer.dtype != self._grad.dtype:
                raise ValueError(
                    f"output_buffer dtype mismatch: expected {self._grad.dtype}, got {output_buffer.dtype}"
                )
            self.reduce_scatter_comm_ctx.reduce_scatter_output = output_buffer
        else:
            self.reduce_scatter_comm_ctx.reduce_scatter_output = torch.empty(
                output_numel,
                dtype=self._grad.dtype,
                device=self._grad.device,
            )
        # Execute reduce_scatter_tensor
        self.reduce_scatter_comm_ctx.reduce_scatter_handle = dist.reduce_scatter_tensor(
            self.reduce_scatter_comm_ctx.reduce_scatter_output,
            self._grad,
            op=reduce_op,
            group=shard_process_group,
            async_op=async_op,
        )
        if not async_op:
            self._grad = None

    def all_reduce_grad(
        self,
        async_op: bool = True,
        reduce_op: Optional[dist.ReduceOp] = dist.ReduceOp.AVG,
    ) -> None:
        """
        All-reduce the current reduce-scatter output across the replicate mesh.

        Args:
            async_op: Whether to execute asynchronously.
            reduce_op: Reduction operation for the replicate dimension.

        The output and optional asynchronous work are stored in
        ``all_reduce_comm_ctx``.
        """
        grad = self.reduce_scatter_comm_ctx.reduce_scatter_output
        if grad is None:
            raise RuntimeError("all_reduce_grad requires a completed reduce-scatter output.")
        reduce_dtype = self.reduce_comm_dtype(grad)
        if grad.dtype != reduce_dtype:
            grad = grad.to(reduce_dtype)

        replicate_process_group = (
            self.mesh_info.replicate_process_group if isinstance(self.mesh_info, DDPMeshInfo) else None
        )
        if replicate_process_group is None or self.replicate_world_size <= 1:
            self.all_reduce_comm_ctx.all_reduce_output = grad
            self.all_reduce_comm_ctx.all_reduce_handle = None
            return

        self.all_reduce_comm_ctx.all_reduce_handle = dist.all_reduce(
            grad,
            op=reduce_op,
            group=replicate_process_group,
            async_op=async_op,
        )
        self.all_reduce_comm_ctx.all_reduce_output = grad

    def all_reduce_source_replicate_grad_inplace(
        self,
        reduced_grad: torch.Tensor,
        reduce_op: dist.ReduceOp,
    ) -> None:
        """All-reduce gradients over non-FSDP replicated axes, in place.

        ``reduced_grad`` is modified in place; the caller keeps using its own
        reference and must not expect a returned tensor. No-op when the source
        layout has no replicated mesh axis, so callers may invoke it
        unconditionally.

        The auto_models Trainer needs this reduction for FSDP+TP Norm/Gate
        gradients, which require SUM over TP regardless of FSDP's reduction.
        If a source axis needs AVG in the future, carry its reduce_op in
        source_shard_info instead of reusing the FSDP reduce_op.

        Args:
            reduced_grad: Gradient to reduce.
            reduce_op: Reduction operation for the non-FSDP source axes.
        """
        group = self.get_source_replicate_process_group()
        if group is not None:
            dist.all_reduce(reduced_grad, op=reduce_op, group=group, async_op=False)

    def get_source_replicate_process_group(self) -> Optional[dist.ProcessGroup]:
        """Return the group for replicated source axes outside the FSDP mesh."""
        if self.source_shard_info is None or not self.source_shard_info.placements:
            return None
        # Use the same deduplicated source layout as sharded storage. Native
        # DTensor compute metadata can include DP/CP axes already reduced by
        # FSDP; reducing those axes again would multiply validate-mode grads.
        source_mesh, source_placements = self._storage_source_layout
        replicate_mesh_dims = tuple(
            mesh_dim
            for mesh_dim, placement in enumerate(source_placements)
            if placement.is_replicate()
        )
        if not replicate_mesh_dims:
            return None
        mesh_dim_names = source_mesh.mesh_dim_names
        if mesh_dim_names is None:
            raise ValueError(
                "TP shard mesh must define mesh_dim_names to all-reduce replicated gradients."
            )
        replicate_mesh_dim_names = tuple(mesh_dim_names[mesh_dim] for mesh_dim in replicate_mesh_dims)
        replicate_mesh = source_mesh[replicate_mesh_dim_names].flatten()
        return replicate_mesh.get_group() if replicate_mesh.size() > 1 else None

    @property
    def has_all_gather_extension(self) -> bool:
        """Whether this parameter selected one module or native Tensor hook pair."""
        return getattr(self, "_extension_source", None) is not None

    def _init_extensions(self, local_tensor: torch.Tensor) -> None:
        """Cache a unique hook source, never the first local Tensor's bound methods."""
        info = self._module_info
        providers = {}
        for owner, name in zip((info.module, *info.shared_modules), (info.param_name, *info.shared_param_names)):
            selected = tuple(getattr(owner, "fsdp_all_gather_hook_params", ()))
            if len(selected) != len(set(selected)) or any(key not in owner._parameters for key in selected):
                raise ValueError("module all-gather selections must name unique registered local parameters")
            if name in selected:
                providers[id(owner)] = owner
        if len(providers) > 1:
            raise ValueError("shared all-gather parameter has conflicting module providers")
        source = None
        self._module_gather_owner = None
        self._tensor_pre_arg_count = None
        if providers:
            owner = next(iter(providers.values()))
            if owner is not info.module:
                raise ValueError("shared alias must select the canonical parameter owner for all-gather")
            pre, post = getattr(owner, "fsdp_pre_all_gather", None), getattr(owner, "fsdp_post_all_gather", None)
            if not callable(pre) or not callable(post):
                raise ValueError("module must define both fsdp_pre_all_gather and fsdp_post_all_gather")
            try:
                inspect.signature(pre).bind(
                    None,
                    self._orig_size,
                    self._contiguous_orig_stride,
                    owner,
                    self._mp_policy,
                    param_name=info.param_name,
                    local_tensor=local_tensor,
                    gather_info=None,
                )
                inspect.signature(post).bind(
                    (), None, None, out=None, param_name=info.param_name, local_tensor=local_tensor
                )
            except TypeError as error:
                raise ValueError("invalid HP module all-gather hook signature") from error
            self._module_gather_owner = weakref.ref(owner)
            source = "module"
        else:
            pre = getattr(local_tensor, "fsdp_pre_all_gather", None)
            post = getattr(local_tensor, "fsdp_post_all_gather", None)
            if callable(pre) != callable(post):
                raise ValueError("both fsdp_pre_all_gather and fsdp_post_all_gather must be defined")
            if callable(pre):
                signature = inspect.signature(pre)
                count = len(signature.parameters)
                if count not in (1, 5):
                    raise ValueError("Tensor pre-all-gather must accept mesh or the canonical five arguments")
                try:
                    inspect.signature(post).bind((), None, None, out=None)
                except TypeError as error:
                    raise ValueError("Tensor post-all-gather must implement the Torch dtype/out contract") from error
                self._tensor_pre_arg_count = count
                source = "tensor"
        previous = getattr(self, "_extension_source", None)
        if hasattr(self, "_unsharded_param") and previous != source:
            raise ValueError("changing all-gather representation requires rebuilding the FSDP unit")
        if source is not None:
            if self.hsdp_placement.dim != 0 or self._orig_size[0] % self.shard_world_size:
                raise ValueError("all-gather extensions currently require evenly divisible dim-0 sharding")
        self._extension_source = source
        self._sharded_local_tensor_type = type(local_tensor)
        # Ordinary fused shards are rebound to flat storage; retaining their old
        # Tensor here would keep every original allocation alive after rebasing.
        self._sharded_local_tensor = local_tensor if source is not None else None
        self._extensions_data = ExtensionsData() if source is not None else None

    def _extension_all_gather_inputs(self) -> list[torch.Tensor]:
        """Execute pre once and freeze this request's local Tensor and metadata."""
        if self._extension_inputs is not None:
            return list(self._extension_inputs)
        if self.orig_dtype is None:
            self.init_dtype_attrs(self._mp_policy)
        local = self._sharded_local_tensor
        if self.offload_to_cpu:
            local = local.to(self.device, non_blocking=True)
        phase = getattr(self, "_gather_phase", "forward")
        reshard = getattr(self, "_gather_reshard_after_forward", True)
        module = self._module_info.module
        mesh = self.mesh_info.mesh
        shard_dim = self.mesh_info.shard_mesh_dim
        if shard_dim is not None and mesh.ndim > 1:
            if mesh.mesh_dim_names:
                mesh = mesh[mesh.mesh_dim_names[shard_dim]]
            else:
                mesh = DeviceMesh.from_group(self.mesh_info.shard_process_group, mesh.device_type)
        arguments = (mesh, self._orig_size, self._contiguous_orig_stride, module, self._mp_policy)
        if self._extension_source == "module":
            owner = self._module_gather_owner()
            if owner is None:
                raise RuntimeError("all-gather module provider expired")
            fqn = self._param_fqn or f"{type(module).__name__}.{self._module_info.param_name}"
            inputs, metadata = owner.fsdp_pre_all_gather(
                *arguments,
                param_name=self._module_info.param_name,
                local_tensor=local,
                gather_info=FSDPGatherInfo(phase, reshard, fqn, self.param_dtype or self.orig_dtype),
            )
        else:
            pre = local.fsdp_pre_all_gather
            inputs, metadata = pre(*arguments) if self._tensor_pre_arg_count == 5 else pre(mesh)
        if not isinstance(inputs, tuple) or not inputs or not all(isinstance(value, torch.Tensor) for value in inputs):
            raise ValueError("pre-all-gather must return a nonempty tuple of physical Tensor payloads")
        self._extension_local = local
        self._extension_inputs = inputs
        self._extensions_data.all_gather_metadata = metadata
        self._extensions_data.all_gather_input_sizes = [value.size() for value in inputs]
        return list(inputs)

    def _post_all_gather_extension(self) -> None:
        """Run post once, preserving Torch's first pair and stable out/inner contract."""
        if self._extension_inputs is None:
            raise RuntimeError("post-all-gather requires a live pre-all-gather request")
        outputs = []
        for buffer, size in zip(self.unsharded_param_buffers, self._extensions_data.all_gather_input_sizes):
            shape = (size[0] * self.shard_world_size, *size[1:]) if size else (self.shard_world_size,)
            outputs.append(buffer.view(shape))
        if self._extension_source == "module":
            owner = self._module_gather_owner()
            if owner is None:
                raise RuntimeError("all-gather module provider expired")
            post = owner.fsdp_post_all_gather
            extra = {"param_name": self._module_info.param_name, "local_tensor": self._extension_local}
        else:
            post = self._extension_local.fsdp_post_all_gather
            extra = {}
        arguments = (tuple(outputs), self._extensions_data.all_gather_metadata, self.param_dtype or self.orig_dtype)
        if hasattr(self, "_unsharded_param"):
            for tensor in self._unsharded_inner_tensors:
                size = tensor.numel() * tensor.element_size()
                if tensor.untyped_storage().nbytes() != size:
                    tensor.untyped_storage().resize_(size)
            with torch.no_grad():
                post(*arguments, out=self._unsharded_param, **extra)
        else:
            result = post(*arguments, **extra)
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("first post-all-gather must return (unsharded_tensor, inner_tensors)")
            value, inner = result
            if not isinstance(value, torch.Tensor) or not all(isinstance(tensor, torch.Tensor) for tensor in inner):
                raise ValueError("post-all-gather returned invalid logical or inner tensors")
            self._unsharded_inner_tensors = list(inner)
            value = torch.as_strided(value, self._orig_size, self._contiguous_orig_stride, storage_offset=0)
            if self.source_shard_info is not None and self.source_shard_info.origin_is_dtensor:
                value = DTensor.from_local(value, self.source_shard_info.mesh, self.source_shard_info.placements)
            self._unsharded_param = nn.Parameter(value, requires_grad=self.sharded_param.requires_grad)
        if self.device.type != "cpu":
            stream = torch.get_device_module(self.device).current_stream(self.device)
            for value in (*self._extension_inputs, *self.unsharded_param_buffers, *self._unsharded_inner_tensors):
                value.record_stream(stream)
        self._representation_phase = getattr(self, "_gather_phase", "forward")
        self._representation_reshard = getattr(self, "_gather_reshard_after_forward", True)
        self._representation_consumed = False
        self._extensions_data.clear()
        self._extension_inputs = self._extension_local = None
        self._extension_packet = None

    def clear_extension_request(self) -> None:
        """Drop request-only references after successful completion or device abort."""
        if self.has_all_gather_extension:
            self._extensions_data.clear()
        self._extension_packet = self._extension_inputs = self._extension_local = None

    def discard_extension_request(self) -> None:
        """Discard unused payloads after successful wait, without running post."""
        if self._extension_packet is not None:
            wait_all_gather(self._extension_packet)
        if self.has_all_gather_extension:
            self.free_unsharded_param()
            self._extensions_data.clear()
        self.clear_extension_request()

    def requires_phase_refresh(self, phase: str) -> bool:
        """A forward-only representation cannot satisfy a true backward request."""
        if not self.has_all_gather_extension or phase != "backward":
            return False
        if self._extension_inputs is not None:
            return self._gather_phase == "forward" and self._gather_reshard_after_forward
        return (
            self.sharded_state == ShardedState.UNSHARDED
            and getattr(self, "_representation_phase", None) == "forward"
            and getattr(self, "_representation_reshard", True)
        )


def set_requires_grad_if_needed(
    src_tensor: torch.Tensor, dst_tensor: torch.Tensor
) -> None:
    """set dst_tensor requires_grads from src_tensor if needed."""
    if src_tensor.requires_grad != dst_tensor.requires_grad:
        dst_tensor.requires_grad_(src_tensor.requires_grad)
