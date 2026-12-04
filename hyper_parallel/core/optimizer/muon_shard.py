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

"""Shard function of muon."""

__all__ = [
    "build_param_shard_metadata_for_group",
    "build_pad_ns_inputs",
    "chunk_update_by_layout",
    "fused_allgather_dtensor_params",
    "get_or_alloc_buffer",
    "ShardExchange",
    "gather_ns_inputs_to_owners",
]

import math
import logging

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.utils import communication
from hyper_parallel.core.optimizer.sharding_category import (
    HSDPCommGroup,
    ParamLayoutSpec,
    ParamShardMeta,
    ParamShardStageMeta,
)

logger = logging.getLogger(__name__)


def make_param_shard_meta(
        param: torch.Tensor,
        stage_metas: List[ParamShardStageMeta],
) -> ParamShardMeta:
    """Construct shard metadata from real local-shape plans."""
    global_shape = tuple(param.shape)
    local_shape = tuple(to_local_if_dtensor(param.data).shape)
    return ParamShardMeta(
        global_shape=global_shape,
        global_numel=math.prod(global_shape),
        local_shape=local_shape,
        local_numel=math.prod(local_shape),
        stage_metas=tuple(stage_metas),
    )


def _get_mesh_shape(device_mesh) -> Tuple[int, ...]:
    """Get mesh shape."""
    mesh = getattr(device_mesh, "mesh", None)
    if mesh is not None:
        return tuple(mesh.shape)
    mesh_shape = getattr(device_mesh, "mesh_shape", None)
    if mesh_shape is not None:
        return tuple(mesh_shape)
    return ()


def _get_local_shape_kinds(global_shape: Tuple[int, ...], shard_meta: ParamShardMeta) -> List[Tuple[int, ...]]:
    """Collect all distinct local shapes implied by the shard metadata."""
    dim_size_options: Dict[int, List[int]] = {}
    for stage_meta in shard_meta.stage_metas:
        tensor_dim = stage_meta.tensor_dim
        seen_sizes = []
        for split_size in stage_meta.split_sizes:
            if split_size not in seen_sizes:
                seen_sizes.append(split_size)
        dim_size_options[tensor_dim] = seen_sizes

    shape_kinds = [list(global_shape)]
    for tensor_dim, size_options in sorted(dim_size_options.items()):
        next_shape_kinds = []
        for shape_kind in shape_kinds:
            for size in size_options:
                next_shape = list(shape_kind)
                next_shape[tensor_dim] = size
                next_shape_kinds.append(next_shape)
        shape_kinds = next_shape_kinds

    unique_shape_kinds = []
    seen = set()
    for shape_kind in shape_kinds:
        shape_kind = tuple(shape_kind)
        if shape_kind in seen:
            continue
        seen.add(shape_kind)
        unique_shape_kinds.append(shape_kind)
    return unique_shape_kinds


def _debug_param_shard_metadata(hsdp_group, param_to_meta: Dict[torch.nn.Parameter, ParamShardMeta]) -> None:
    """Log shard metadata for the group on rank 0 when distributed is ready."""
    if not dist.is_available() or not dist.is_initialized():
        return

    rank = dist.get_rank()
    if rank != 0:
        return

    for record in hsdp_group.records:
        param = record.param
        shard_meta = param_to_meta.get(param)
        if shard_meta is None:
            continue
        local_shape_kinds = _get_local_shape_kinds(shard_meta.global_shape, shard_meta)
        logger.debug_rank0(
            "name=%s, placements=%s, mesh_shape=%s, global_shape=%s, local_shapes=%s",
            getattr(param, "model_name", f"param_{record.index}"),
            [str(placement) for placement in param.placements],
            _get_mesh_shape(param.device_mesh),
            shard_meta.global_shape,
            local_shape_kinds,
        )


def _comm_device_for_group(
        shard_pg: Optional[dist.ProcessGroup],
        device: torch.device,
) -> torch.device:
    """Return a device the group's backend can run collectives on.

    With CPU offload the parameter locals live on host while the shard group
    is an accelerator backend (HCCL/NCCL) with no CPU path; the metadata
    gather must then run on the accelerator. Under logical simulation the
    group is a fake backend and the simulated accelerator plays that role, so
    the staging allocations land where a real run puts them.
    """
    if device.type != "cpu" or shard_pg is None:
        return device
    device_type = communication.comm_device_type(dist.get_backend(shard_pg))
    if device_type is None:
        return device
    return torch.device(device_type, torch.get_device_module(device_type).current_device())


def _allgather_shapes_for_group(
        local_shapes: List[Tuple[int, ...]],
        shard_pg: Optional[dist.ProcessGroup],
        shard_size: int,
        device: torch.device,
) -> List[List[Tuple[int, ...]]]:
    """All-gather per-parameter shapes within one shard process group."""
    if shard_pg is None or shard_size <= 1:
        return [[tuple(shape) for shape in local_shapes]]

    device = _comm_device_for_group(shard_pg, device)
    shape_tensor = torch.tensor(local_shapes, dtype=torch.int64, device=device)
    gathered = torch.empty((shard_size, *shape_tensor.shape), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered.view(-1), shape_tensor.contiguous().view(-1), group=shard_pg)
    gathered_cpu = gathered.cpu().tolist()
    return [
        [tuple(shape) for shape in rank_shapes]
        for rank_shapes in gathered_cpu
    ]


def build_param_shard_metadata_for_group(
        hsdp_group: HSDPCommGroup,
) -> Dict[torch.Tensor, ParamShardMeta]:
    """Build per-parameter shard metadata and refresh existing records in place."""
    # pylint: disable=too-many-locals
    layout_spec = hsdp_group.layout_spec
    shard_pgs = hsdp_group.shard_pgs
    if layout_spec is None or not layout_spec.shard_axes or not hsdp_group.records:
        return {}

    current_shapes = [tuple(to_local_if_dtensor(record.param.data).shape) for record in hsdp_group.records]
    stage_metas_per_param: List[List[ParamShardStageMeta]] = [[] for _ in hsdp_group.records]
    local_device = to_local_if_dtensor(hsdp_group.records[0].param.data).device

    for (_, tensor_dim), shard_pg in zip(layout_spec.shard_axes, shard_pgs):
        shard_size = dist.get_world_size(shard_pg) if shard_pg is not None else 1
        gathered_shapes = _allgather_shapes_for_group(current_shapes, shard_pg, shard_size, local_device)
        cur_rank = dist.get_rank(shard_pg) if shard_pg is not None and shard_size > 1 else 0
        next_shapes: List[Tuple[int, ...]] = []

        for record_idx, _ in enumerate(hsdp_group.records):
            rank_shapes = tuple(
                tuple(gathered_shapes[rank_idx][record_idx])
                for rank_idx in range(shard_size)
            )
            tensor_dim_norm = tensor_dim % len(rank_shapes[0])
            split_sizes = tuple(shape[tensor_dim_norm] for shape in rank_shapes)
            pad_shape = tuple(max(shape[dim] for shape in rank_shapes) for dim in range(len(rank_shapes[0])))
            stage_metas_per_param[record_idx].append(
                ParamShardStageMeta(
                    tensor_dim=tensor_dim_norm,
                    shard_size=shard_size,
                    cur_rank_in_shard_group=cur_rank,
                    rank_shapes=rank_shapes,
                    split_sizes=split_sizes,
                    pad_shape=pad_shape,
                )
            )

            output_shape = list(rank_shapes[cur_rank])
            if shard_size > 1:
                output_shape[tensor_dim_norm] = sum(split_sizes)
            next_shapes.append(tuple(output_shape))

        current_shapes = next_shapes

    param_to_meta: Dict[torch.Tensor, ParamShardMeta] = {}
    for record, stage_metas in zip(hsdp_group.records, stage_metas_per_param):
        shard_meta = make_param_shard_meta(record.param, stage_metas)
        record.shard_meta = shard_meta
        param_to_meta[record.param] = shard_meta
    return param_to_meta


def build_pad_ns_inputs(
        comm_params: List[torch.Tensor],
        param_to_ns_input: Dict[torch.Tensor, torch.Tensor],
        param_shard_metadata: Optional[Dict[torch.Tensor, ParamShardMeta]] = None,
        *,
        fallback_dtype: Optional[torch.dtype] = None,
) -> List[torch.Tensor]:
    """Build aligned local NS inputs for all communication params."""
    if not comm_params:
        return []

    ref_tensor = next(iter(param_to_ns_input.values()), None)
    default_dtype = ref_tensor.dtype if ref_tensor is not None else fallback_dtype
    if default_dtype is None:
        default_dtype = to_local_if_dtensor(comm_params[0].data).dtype
    local_inputs: List[torch.Tensor] = []

    for param in comm_params:
        ns_input = param_to_ns_input.get(param)
        if ns_input is not None:
            local_inputs.append(ns_input)
            continue

        shard_meta = None
        if param_shard_metadata is not None:
            shard_meta = param_shard_metadata.get(param)
        if shard_meta is None and hasattr(param, "shard_meta"):
            shard_meta = getattr(param, "shard_meta")
        if shard_meta is None:
            local_shape = tuple(to_local_if_dtensor(param.data).shape)
        else:
            local_shape = shard_meta.local_shape

        local_inputs.append(
            torch.zeros(
                local_shape,
                dtype=default_dtype,
                device=to_local_if_dtensor(param.data).device,
            )
        )

    return local_inputs


def chunk_update_by_layout(
        global_update: torch.Tensor,
        param: torch.Tensor,
        layout_spec: ParamLayoutSpec,
        param_shard_meta: Optional[ParamShardMeta] = None,
) -> torch.Tensor:
    """Slice a full update back to the local shard using narrow."""
    if not hasattr(param, "device_mesh") or layout_spec is None or not layout_spec.shard_axes:
        return global_update

    device_mesh = param.device_mesh
    mesh_coordinates = device_mesh.get_coordinate()

    shard_axes = layout_spec.shard_axes
    local_update = global_update

    # ``stage_metas`` are built while all-gathering local shards back to the
    # global tensor shape, so slicing a global update back to the local shard
    # must reverse that order.
    for axis_idx, (mesh_dim, tensor_dim) in reversed(list(enumerate(shard_axes))):
        num_chunks = device_mesh.size(mesh_dim)

        if num_chunks <= 1:
            continue

        local_rank = mesh_coordinates[mesh_dim]
        if param_shard_meta is not None and axis_idx < len(param_shard_meta.stage_metas):
            split_sizes = param_shard_meta.stage_metas[axis_idx].split_sizes
        else:
            full_chunk_size = (local_update.size(tensor_dim) + num_chunks - 1) // num_chunks
            split_sizes = tuple(
                min(full_chunk_size, max(local_update.size(tensor_dim) - rank * full_chunk_size, 0))
                for rank in range(num_chunks)
            )
        local_update = local_update.narrow(tensor_dim, sum(split_sizes[:local_rank]), split_sizes[local_rank])

    if not local_update.is_contiguous():
        local_update = local_update.contiguous()

    return local_update


def get_or_alloc_buffer(
        cache: Optional[Dict],
        key: Any,
        numel: int,
        dtype: torch.dtype,
        device: torch.device,
) -> torch.Tensor:
    """Return a cached buffer with at least `numel` elements."""
    if cache is not None and key in cache:
        buf = cache[key]
        if buf.numel() >= numel:
            return buf
        buf = torch.empty(numel, dtype=dtype, device=device)
        cache[key] = buf
        return buf

    buf = torch.empty(numel, dtype=dtype, device=device)
    if cache is not None:
        cache[key] = buf
    return buf


def _early_return_tensors(
        local_tensors: List[torch.Tensor],
        keep_indices: Optional[set],
) -> List[Optional[torch.Tensor]]:
    """Return tensors directly when no communication is needed."""
    if keep_indices is None:
        return list(local_tensors)
    return [t if i in keep_indices else None for i, t in enumerate(local_tensors)]


@dataclass(frozen=True)
class _GatherParamMeta:
    offset: int
    actual_numel: int
    padded_numel: int
    rest_shape: Tuple[int, ...]
    split_sizes: Tuple[int, ...]


def _prepare_gather_inputs(
        current_tensors: List[torch.Tensor],
        tensor_dim: int,
        alignment_elements: int,
        shard_size: int,
        stage_metas: Optional[List[Optional[ParamShardStageMeta]]] = None,
) -> Tuple[List[torch.Tensor], List[_GatherParamMeta], int]:
    """Move shard dim to dim0 and compute padding metadata."""
    gather_inputs: List[torch.Tensor] = []
    param_meta: List[_GatherParamMeta] = []
    total_padded_numel = 0

    for idx, gather_input in enumerate(current_tensors):
        normalized_dim = tensor_dim % gather_input.dim()
        if normalized_dim != 0 or not gather_input.is_contiguous():
            gather_input = gather_input.movedim(normalized_dim, 0).contiguous()
        stage_meta = stage_metas[idx] if stage_metas is not None else None
        if stage_meta is None:
            split_sizes = tuple(gather_input.shape[0] for _ in range(shard_size))
            padded_numel_raw = gather_input.numel()
        else:
            split_sizes = stage_meta.split_sizes
            pad_shape = list(stage_meta.pad_shape)
            if normalized_dim != 0:
                pad_shape[0], pad_shape[normalized_dim] = pad_shape[normalized_dim], pad_shape[0]
            padded_numel_raw = math.prod(pad_shape)
        param_meta.append(
            _GatherParamMeta(
                offset=total_padded_numel,
                actual_numel=gather_input.numel(),
                padded_numel=(
                    (padded_numel_raw + alignment_elements - 1) // alignment_elements * alignment_elements
                ),
                rest_shape=tuple(gather_input.shape[1:]),
                split_sizes=split_sizes,
            )
        )
        gather_inputs.append(gather_input)
        total_padded_numel += param_meta[-1].padded_numel

    return gather_inputs, param_meta, total_padded_numel


def _pack_and_allgather(
        gather_inputs: List[torch.Tensor],
        param_meta: List[_GatherParamMeta],
        total_padded_numel: int,
        axis_idx: int,
        dtype: torch.dtype,
        device: torch.device,
        shard_pg: dist.ProcessGroup,
        shard_size: int,
        buffer_cache: Optional[Dict],
        while_gathering: Optional[Callable[[], None]],
) -> torch.Tensor:
    """Pack local shards into one buffer, all-gather, return gathered view.

    The pack and gather buffers live on a device the group's backend supports:
    with CPU offload the shards live on host while the shard group is an
    accelerator backend, so the collective is staged there and the gathered
    view is brought back to the shards' device for the NS computation.
    """
    comm_device = _comm_device_for_group(shard_pg, device)
    pack_buffer = get_or_alloc_buffer(
        buffer_cache, ("fused_allgather", axis_idx, dtype, comm_device), total_padded_numel,
        dtype, comm_device,
    )[:total_padded_numel]

    destinations = []
    for gi, meta in zip(gather_inputs, param_meta):
        end = meta.offset + meta.actual_numel
        destinations.append(pack_buffer[meta.offset:end])
        if meta.actual_numel < meta.padded_numel:
            pack_buffer[end:meta.offset + meta.padded_numel].zero_()
    sources = [gi.view(-1) for gi in gather_inputs]
    if comm_device == device:
        # Keep one batched copy to avoid launching a copy per parameter.
        # pylint: disable-next=protected-access
        torch._foreach_copy_(destinations, sources)
    else:
        for destination, source in zip(destinations, sources):
            destination.copy_(source)

    gathered_buffer = get_or_alloc_buffer(
        buffer_cache,
        ("fused_allgather_out", axis_idx, dtype, comm_device),
        total_padded_numel * shard_size,
        dtype, comm_device,
    )[:total_padded_numel * shard_size]

    if while_gathering is None:
        dist.all_gather_into_tensor(gathered_buffer, pack_buffer, group=shard_pg)
    else:
        work = dist.all_gather_into_tensor(gathered_buffer, pack_buffer, group=shard_pg, async_op=True)
        try:
            while_gathering()
        finally:
            work.wait()
    if comm_device != device:
        gathered_buffer = gathered_buffer.to(device)
    return gathered_buffer.view(shard_size, total_padded_numel)


def _get_owner_buffer(
        gathered_view: torch.Tensor,
        param_meta: List[_GatherParamMeta],
        keep_indices: Optional[set],
        cache: Optional[Dict],
) -> Optional[torch.Tensor]:
    """Reserve storage for the gathered parameters this rank will update."""
    if cache is None:
        return None
    owner_numel = sum(
        sum(meta.split_sizes) * math.prod(meta.rest_shape)
        for idx, meta in enumerate(param_meta) if keep_indices is None or idx in keep_indices
    )
    if owner_numel == 0:
        return None
    dtype, device = gathered_view.dtype, gathered_view.device
    return get_or_alloc_buffer(cache, (dtype, device), owner_numel, dtype, device)


def _unpack_gathered_results(
        gathered_view: torch.Tensor,
        gather_inputs: List[torch.Tensor],
        param_meta: List[_GatherParamMeta],
        current_tensors: List[torch.Tensor],
        tensor_dim: int,
        is_last_axis: bool,
        keep_indices: Optional[set],
        owner_buffer_cache: Optional[Dict],
) -> List[Optional[torch.Tensor]]:
    """Slice gathered buffer back to per-parameter full tensors."""
    owner_buffer = None
    if is_last_axis:
        owner_buffer = _get_owner_buffer(gathered_view, param_meta, keep_indices, owner_buffer_cache)
    new_tensors: List[Optional[torch.Tensor]] = []
    owner_offset = 0
    for i, meta in enumerate(param_meta):
        if is_last_axis and keep_indices is not None and i not in keep_indices:
            new_tensors.append(None)
            continue

        rest_shape = meta.rest_shape
        rest_numel = math.prod(rest_shape)
        param_slice = gathered_view[:, meta.offset:meta.offset + meta.padded_numel]

        full_rows = sum(meta.split_sizes)
        count = full_rows * rest_numel
        if count == 0:
            param_data = gather_inputs[i].new_empty((0,))
        elif owner_buffer is not None:
            param_data = owner_buffer.narrow(0, owner_offset, count)
            _unpack_into_owner_buffer(param_data, param_slice, meta.split_sizes, rest_numel)
            owner_offset += count
        else:
            param_chunks = [param_slice[rank, :rows * rest_numel]
                            for rank, rows in enumerate(meta.split_sizes) if rows > 0]
            param_data = torch.cat(param_chunks, dim=0)

        result = param_data.view(full_rows, *rest_shape)
        tensor_dim_norm = tensor_dim % current_tensors[i].dim()
        if tensor_dim_norm == 0:
            new_tensors.append(result)
        else:
            new_tensors.append(result.movedim(0, tensor_dim_norm))

    return new_tensors


def _unpack_into_owner_buffer(
        output: torch.Tensor, gathered: torch.Tensor, split_sizes: Tuple[int, ...], rest_numel: int,
) -> None:
    """Copy even shards as one strided matrix, otherwise concatenate the valid rank slices."""
    rows = split_sizes[0]
    if split_sizes == (rows,) * len(split_sizes):
        cols = rows * rest_numel
        output.view(len(split_sizes), cols).copy_(gathered[:, :cols])
    else:
        chunks = [gathered[rank, :rows * rest_numel] for rank, rows in enumerate(split_sizes) if rows > 0]
        torch.cat(chunks, dim=0, out=output)


def fused_allgather_dtensor_params(
        local_tensors: List[torch.Tensor],
        shard_pgs: Sequence[dist.ProcessGroup],
        layout_spec: ParamLayoutSpec,
        param_shard_metadata: Optional[List[Optional[ParamShardMeta]]] = None,
        buffer_cache: Optional[Dict] = None,
        keep_indices: Optional[set] = None,
        *,
        while_gathering: Optional[Callable[[], None]] = None,
        owner_buffer_cache: Optional[Dict] = None,
) -> List[Optional[torch.Tensor]]:
    """Fuse many parameter shards into one all-gather per shard axis."""
    if not shard_pgs or not local_tensors:
        return _early_return_tensors(local_tensors, keep_indices)

    device = local_tensors[0].device
    dtype = local_tensors[0].dtype
    alignment_bytes = 512
    element_size = local_tensors[0].element_size()
    alignment_elements = max(1, alignment_bytes // element_size)

    active_axes = []
    for axis_idx, ((_, tensor_dim), shard_pg) in enumerate(zip(layout_spec.shard_axes, shard_pgs)):
        if shard_pg is None:
            continue
        shard_size = dist.get_world_size(shard_pg)
        if shard_size <= 1:
            continue
        active_axes.append((axis_idx, tensor_dim, shard_pg, shard_size))

    if not active_axes:
        return _early_return_tensors(local_tensors, keep_indices)

    current_tensors: List[torch.Tensor] = list(local_tensors)

    for active_pos, (axis_idx, tensor_dim, shard_pg, shard_size) in enumerate(active_axes):
        is_last_axis = active_pos == len(active_axes) - 1
        stage_metas: Optional[List[Optional[ParamShardStageMeta]]] = None
        if param_shard_metadata is not None:
            stage_metas = []
            for meta in param_shard_metadata:
                if meta is None or axis_idx >= len(meta.stage_metas):
                    stage_metas.append(None)
                else:
                    stage_metas.append(meta.stage_metas[axis_idx])

        gather_inputs, param_meta, total_padded_numel = _prepare_gather_inputs(
            current_tensors, tensor_dim, alignment_elements, shard_size, stage_metas,
        )

        gathered_view = _pack_and_allgather(
            gather_inputs, param_meta, total_padded_numel,
            axis_idx, dtype, device, shard_pg, shard_size, buffer_cache, while_gathering,
        )

        new_tensors = _unpack_gathered_results(
            gathered_view, gather_inputs, param_meta,
            current_tensors, tensor_dim, is_last_axis, keep_indices, owner_buffer_cache,
        )

        if is_last_axis:
            return new_tensors

        current_tensors = new_tensors  # type: ignore[assignment]

    return current_tensors


@dataclass
class ShardExchange:
    """One shard-axis exchange, with both layouts in process-group rank order."""

    group: dist.ProcessGroup
    by_owner: List[List[torch.Tensor]]
    owned: List[torch.Tensor]
    metadata: Dict[torch.Tensor, ParamShardStageMeta]
    shard_splits: List[int]
    owner_splits: List[int]
    device: torch.device

    def _exchange(
            self, pieces: List[torch.Tensor], send_splits: List[int], recv_splits: List[int],
            buffer_cache: Optional[Dict],
    ) -> Tuple[torch.Tensor, torch.Tensor, dist.Work]:
        """Retain both buffers until the caller joins the exchange."""
        size = sum(send_splits)
        comm_device = _comm_device_for_group(self.group, self.device)
        key = ("muon_a2av_send", comm_device)
        send = get_or_alloc_buffer(buffer_cache, key, size, torch.bfloat16, comm_device)[:size]
        if size:
            torch.cat([piece.reshape(-1).to(comm_device) for piece in pieces], out=send)
        recv = send.new_empty((sum(recv_splits),))
        work = dist.all_to_all_single(
            recv, send, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=self.group, async_op=True,
        )
        return send, recv, work

    def gather(
            self, inputs: Dict[torch.Tensor, torch.Tensor], buffer_cache: Optional[Dict],
            while_gathering: Optional[Callable[[], None]],
    ) -> Dict[torch.Tensor, torch.Tensor]:
        """Run independent work while peers route the input shards to their owners.

        Args:
            inputs: Parameter to input shard on the local compute device.
            buffer_cache: Reusable send buffers for this pipeline stage.
            while_gathering: Independent work to run before joining the collective.
        """
        pieces = [inputs[p] for params in self.by_owner for p in params]
        _, recv, work = self._exchange(pieces, self.shard_splits, self.owner_splits, buffer_cache)
        try:
            if while_gathering is not None:
                while_gathering()
        finally:
            work.wait()
        recv = recv.to(self.device)
        chunks = defaultdict(list)
        offset = 0
        for peer in range(len(self.by_owner)):
            for param in self.owned:
                shape = self.metadata[param].rank_shapes[peer]
                count = math.prod(shape)
                chunks[param].append(recv.narrow(0, offset, count).view(shape))
                offset += count
        return {p: torch.cat(chunks[p], dim=self.metadata[p].tensor_dim) for p in self.owned}

    def scatter(
            self, updates: Dict[torch.Tensor, torch.Tensor], buffer_cache: Optional[Dict],
    ) -> "PendingShardUpdates":
        """Submit the inverse exchange and defer reading its results.

        Args:
            updates: Full updates for this rank's compute assignments.
            buffer_cache: Reusable send buffers for the return exchange.
        """
        chunks = {
            p: updates[p].split(self.metadata[p].split_sizes, dim=self.metadata[p].tensor_dim) for p in self.owned
        }
        pieces = [chunks[p][peer] for peer in range(len(self.by_owner)) for p in self.owned]
        send, recv, work = self._exchange(pieces, self.owner_splits, self.shard_splits, buffer_cache)
        return PendingShardUpdates(self, send, recv, work)

    def unpack(self, recv: torch.Tensor) -> Dict[torch.Tensor, torch.Tensor]:
        """Restore each shard's local shape after the return exchange completes.

        Args:
            recv: Completed receive buffer in compute-owner rank order.
        """
        recv = recv.to(self.device)
        shards = {}
        offset = 0
        for params in self.by_owner:
            for param in params:
                meta = self.metadata[param]
                shape = meta.rank_shapes[meta.cur_rank_in_shard_group]
                count = math.prod(shape)
                shards[param] = recv.narrow(0, offset, count).view(shape)
                offset += count
        return shards


@dataclass
class PendingShardUpdates:
    """Keep the send and receive buffers alive until the update shards are consumed."""

    route: ShardExchange
    send: torch.Tensor
    recv: torch.Tensor
    work: dist.Work

    def wait(self, while_scattering: Optional[Callable[[], None]] = None) -> Dict[torch.Tensor, torch.Tensor]:
        """Join the collective before reading its output, including on callback failure.

        Args:
            while_scattering: Independent work to run before the wait.
        """
        try:
            if while_scattering is not None:
                while_scattering()
        finally:
            self.work.wait()
        return self.route.unpack(self.recv)


def gather_ns_inputs_to_owners(
        params: List[torch.Tensor], ns_inputs: Dict[torch.Tensor, torch.Tensor],
        owners: Dict[torch.Tensor, Tuple[int, ...]], shard_pgs: Sequence[dist.ProcessGroup],
        metadata: Dict[torch.Tensor, ParamShardMeta], buffer_cache: Optional[Dict],
        while_gathering: Optional[Callable[[], None]] = None,
) -> Tuple[Dict[torch.Tensor, torch.Tensor], List[ShardExchange]]:
    """Gather a sub-batch to its NS owners one shard axis at a time.

    Args:
        params: Ordered communication membership, including empty local shards.
        ns_inputs: Local BF16 inputs for parameters with gradients.
        owners: Shard coordinates of the NS compute owner for each parameter.
        shard_pgs: Process groups in layout reconstruction order.
        metadata: Per-axis shard shapes measured during optimizer initialization.
        buffer_cache: Reusable send buffers.
        while_gathering: Independent work to submit during a stage's exchange.

    Returns:
        Owner-local NS inputs and the stages to traverse in reverse after NS.
    """
    if not params:
        return {}, []
    device = to_local_if_dtensor(params[0].data).device
    current = {
        p: ns_inputs[p] if p in ns_inputs else torch.zeros(metadata[p].local_shape, device=device, dtype=torch.bfloat16)
        for p in params
    }
    stages = []
    for axis, pg in enumerate(shard_pgs):
        if pg is None or dist.get_world_size(pg) == 1 or not current:
            continue
        peers = dist.get_world_size(pg)
        rank = dist.get_rank(pg)
        by_owner = [[] for _ in range(peers)]
        stage_meta = {p: metadata[p].stage_metas[axis] for p in current}
        for param in current:
            by_owner[owners[param][axis]].append(param)
        owned = by_owner[rank]
        shard_splits = [sum(current[p].numel() for p in params_for_peer) for params_for_peer in by_owner]
        owner_splits = [sum(math.prod(stage_meta[p].rank_shapes[peer]) for p in owned) for peer in range(peers)]
        stage = ShardExchange(pg, by_owner, owned, stage_meta, shard_splits, owner_splits, device)
        current = stage.gather(current, buffer_cache, while_gathering)
        stages.append(stage)
    return current, stages
