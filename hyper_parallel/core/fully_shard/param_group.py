# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
#
# Adapted from https://github.com/pytorch/pytorch/blob/release/2.6/torch/distributed/fsdp/_fully_shard
# ==========================================================================
"""Fused parameter communication for Torch fully_shard.

Instead of issuing one collective per parameter, the managed parameters of a
fully_shard unit are packed into contiguous buckets and communicated with a
single collective each, which cuts kernel-launch overhead and improves
bandwidth utilization.

Bucketing: parameters are not fused into one global buffer. Each collective
splits its parameters into buckets keyed by the attributes that must be uniform
within one call -- ``(process group, dtype)`` -- because a collective cannot mix
communication groups or element types:

- ``AllGatherBucket``: one fused all-gather, keyed by (shard group, param dtype).
  Owns the optional zero-copy ``flat_param_buffer`` that parameter shards are
  rebased onto, so the gather reads parameter storage directly. Extension
  hooks supply their own communication dtype, device and size on each gather.
- ``ReduceScatterBucket``: one fused reduce-scatter, grouped by shard group,
  reduction dtype, device, and subsequent replica routes.
- ``AllReduceBucket``: the optional HSDP/replicate stage paired with one
  reduce-scatter bucket; it takes over the completed RS output and reduces it
  in place without per-parameter repacking.

Eager backward submits one record per unit to its scheduler's tree-wide queue.
Each record owns its buckets and buffers until their work has completed.
Collective rows have 512-byte tail padding in the communication dtype.
"""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import List, Optional

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import RaggedShard
from hyper_parallel.core.fully_shard.hsdp_utils import ShardedState, apply_gradient_scaling_factor
from hyper_parallel.core.fully_shard.hsdp_scheduler import ParamGroupCommCtx
from hyper_parallel.core.fully_shard.utils import DDPMeshInfo, FSDPMeshInfo
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2


_COMM_ALIGNMENT_BYTES = 512


def _accumulate_all_reduce_output(param: HSDPParamV2, grad: torch.Tensor) -> None:
    """Keep the first completed view and add later contributions from the same parameter."""
    context = param.all_reduce_comm_ctx
    if context.all_reduce_output is None:
        context.all_reduce_output = grad
    else:
        context.all_reduce_output.add_(grad)


def _aligned_numel(numel: int, dtype: torch.dtype, alignment_bytes: int = _COMM_ALIGNMENT_BYTES) -> int:
    """Round up the communication capacity, keeping parameter offsets compact."""
    itemsize = dtype.itemsize
    return ((numel * itemsize + alignment_bytes - 1) // alignment_bytes) * alignment_bytes // itemsize


@dataclass
class AllGatherMetadata:
    """Describe the rank-local layout of one fused all-gather bucket."""

    param_input_dtypes: list[list[torch.dtype]]
    param_input_numels: list[list[int]]
    dtype: torch.dtype
    inp_split_sizes: list[int]
    total_input_numel: int

    @classmethod
    def from_sizes(cls, sizes: list[int], dtype: torch.dtype) -> "AllGatherMetadata":
        """Describe one flat input per parameter in communication elements."""
        return cls(
            param_input_dtypes=[[dtype] for _ in sizes],
            param_input_numels=[[size] for size in sizes],
            dtype=dtype,
            inp_split_sizes=sizes,
            total_input_numel=sum(sizes),
        )

    @property
    def aligned_input_numel(self) -> int:
        """Return the communicated size of one rank row."""
        return _aligned_numel(self.total_input_numel, self.dtype)


@dataclass
class AllGatherResult:
    """Keep one all-gather input, output, and handle alive until copy-out."""

    all_gather_input: Optional[torch.Tensor]
    all_gather_output: Optional[torch.Tensor]
    handle: Optional[dist.Work]


class DenseLayerBuffer:
    """Each dense bucket is allocated, consumed, and resharded as one unit."""

    def __init__(self, x: torch.Tensor, sizes: list[int]) -> None:
        self.sizes = tuple(sizes)
        if x.size(1) < sum(sizes):
            raise ValueError("Bucket capacity mismatch")
        self.backing = torch.empty(x.numel(), device=x.device, dtype=x.dtype)
        self.storage = self.backing.untyped_storage()
        self.capacity = self.storage.nbytes()
        padding = x.size(1) - sum(sizes)
        self.split = (*sizes, padding) if padding else self.sizes
        self.rows = tuple(
            chunk.view(x.size(0), -1) for chunk in self.backing.split([x.size(0) * length for length in self.split])
        )

    def install(self, params: list[HSDPParamV2]) -> None:
        """Install views only on the first gather. The stable parameters share a version counter."""
        for p, row in zip(params, self.rows):
            if (
                p.uses_fsdp_extension
                or p.hsdp_placement.dim != 0
                or p._orig_param_is_dtensor
                or hasattr(p, "_unsharded_param")
                or p.unsharded_param_buffers
                or p._orig_size.numel() > row.numel()
                or p.shard_world_size != row.size(0)
            ):
                raise ValueError("Expected a new, leading-axis dense shard")
            p.unsharded_param_buffers = [row.view(-1)]
            value = row.as_strided(p._orig_size, p._contiguous_orig_stride)
            p._unsharded_param = torch.nn.Parameter(value, requires_grad=p.sharded_param.requires_grad)

    def unpack(self, x: torch.Tensor) -> None:
        """HP frees the buffer on reshard. Refill before any backward can use it."""
        if self.storage.nbytes() == 0:
            self.storage.resize_(self.capacity)
        with torch.autograd._unsafe_preserve_version_counter(self.backing):
            torch.split_with_sizes_copy(x, self.split, dim=1, out=self.rows)


@dataclass
class AllGatherBucket:
    """Own parameters and buffers sharing one all-gather group and dtype."""

    hsdp_params: list[HSDPParamV2]
    shard_group: dist.ProcessGroup
    shard_rank: int
    shard_world_size: int
    dtype: torch.dtype
    metadata: AllGatherMetadata
    all_gather_result: Optional[AllGatherResult] = None
    flat_param_buffer: Optional[torch.Tensor] = None
    batch_copy: bool = False
    _copy_out_cache: Optional[tuple] = None
    static_layout: bool = False
    layer_buffer: DenseLayerBuffer | None = None

    def init_flat_param_buffer(self, device: Optional[torch.device]) -> None:
        """Rebase this bucket's homogeneous shards into one persistent flat buffer.

        Side effect: rebinds every parameter's ``_sharded_param_data`` and
        ``sharded_param`` onto a view of the new buffer, so the original shard
        storages are dropped. Leaves ``flat_param_buffer`` as ``None`` when the
        bucket mixes storage dtypes or holds offloaded/meta parameters, which is
        the signal that the zero-copy path does not apply.
        """
        storage_dtype = self.hsdp_params[0]._sharded_param_data.dtype
        if any(
            hsdp_param._sharded_param_data.dtype != storage_dtype
            for hsdp_param in self.hsdp_params[1:]
        ):
            self.flat_param_buffer = None
            return
        if any(
            hsdp_param.offload_to_cpu or hsdp_param.sharded_param.device.type == "meta"
            for hsdp_param in self.hsdp_params
        ):
            self.flat_param_buffer = None
            return

        total_numel = sum(hsdp_param._sharded_param_data.numel() for hsdp_param in self.hsdp_params)
        aligned_numel = _aligned_numel(total_numel, self.dtype)
        flat_param_buffer = torch.empty(aligned_numel, dtype=storage_dtype, device=device)
        if aligned_numel > total_numel:
            # The cast to the communication dtype, when needed, also carries these zero elements.
            flat_param_buffer[total_numel:].zero_()
        flat_offset = 0
        for hsdp_param in self.hsdp_params:
            param_numel = hsdp_param._sharded_param_data.numel()
            flat_param_view = flat_param_buffer.narrow(0, flat_offset, param_numel)
            flat_param_view.copy_(hsdp_param._sharded_param_data)
            hsdp_param._sharded_param_data = flat_param_view
            padded_local_param = flat_param_view.view(hsdp_param.padded_sharded_param_size)
            local_param = padded_local_param.narrow(
                hsdp_param.hsdp_placement.dim,
                0,
                hsdp_param.sharded_size[hsdp_param.hsdp_placement.dim],
            )
            requires_grad = hsdp_param.sharded_param.requires_grad
            hsdp_param.sharded_param._local_tensor = local_param
            hsdp_param.sharded_param.data = local_param
            if requires_grad:
                local_param.requires_grad_(True)
                hsdp_param.sharded_param.requires_grad_(True)
            flat_offset += param_numel
        self.flat_param_buffer = flat_param_buffer

    def is_flat_buffer_valid(self) -> bool:
        """Return whether this bucket's parameter shards still use its flat storage.

        Parameter storage can be replaced behind this bucket's back (optimizer
        surgery, ``load_state_dict``), which silently invalidates the zero-copy
        rebase; comparing storage pointers is what detects that.
        """
        flat = self.flat_param_buffer
        if flat is None or flat.numel() != self.metadata.aligned_input_numel:
            return False
        # Storage identity also works for empty shards and FakeTensors.
        storage = flat.untyped_storage()
        offset = flat.storage_offset()
        for param, length in zip(self.hsdp_params, self.metadata.inp_split_sizes):
            local = param._sharded_param_data
            if (
                local.untyped_storage() is not storage
                or local.storage_offset() != offset
                or local.numel() != length
                or local.dtype != flat.dtype
                or local.device != flat.device
                or not local.is_contiguous()
            ):
                return False
            offset += length
        return True

    @torch.no_grad()
    def copy_out(self) -> None:
        """Wait this bucket's all-gather and copy it into stable unsharded buffers.

        Blocks on the in-flight handle, then releases the bucket's all-gather
        input/output references so the fused communication buffers can be freed
        before the next bucket runs. No-op when the bucket has no pending result.
        """
        all_gather_result = self.all_gather_result
        if all_gather_result is None or all_gather_result.all_gather_output is None:
            return
        if all_gather_result.handle is not None:
            all_gather_result.handle.wait()
            all_gather_result.handle = None
        all_gather_output = all_gather_result.all_gather_output
        metadata = self.metadata
        if self.static_layout:
            rows = all_gather_output.view(self.shard_world_size, -1)
            if self.layer_buffer is None:
                self.layer_buffer = DenseLayerBuffer(rows, metadata.inp_split_sizes)
                self.layer_buffer.install(self.hsdp_params)
            self.layer_buffer.unpack(rows)
            all_gather_result.all_gather_input = all_gather_result.all_gather_output = None
            self.all_gather_result = None
            return
        if self.batch_copy and self._copy_out_cache is not None:
            buffers, rows, counters, sizes = self._copy_out_cache
            if len(buffers) == len(self.hsdp_params) and all(
                len(param.unsharded_param_buffers) == 1 and param.unsharded_param_buffers[0] is buffer
                for param, buffer in zip(self.hsdp_params, buffers)
            ):
                for param in self.hsdp_params:
                    param.alloc_unsharded_param_buffers()
                with torch.autograd._unsafe_preserve_version_counter(counters):
                    torch.split_with_sizes_copy(
                        all_gather_output.view(self.shard_world_size, -1), sizes, dim=1, out=rows,
                    )
                all_gather_result.all_gather_input = None
                all_gather_result.all_gather_output = None
                self.all_gather_result = None
                return
            self._copy_out_cache = None
        split_with_sizes_out = []
        for input_numels, input_dtypes, hsdp_param in zip(
            metadata.param_input_numels,
            metadata.param_input_dtypes,
            self.hsdp_params,
        ):
            hsdp_param.init_unsharded_param_buffers(
                input_numels,
                input_dtypes,
                self.shard_world_size,
                all_gather_output.device,
            )
            hsdp_param.alloc_unsharded_param_buffers()
            split_with_sizes_out.extend(hsdp_param.unsharded_param_buffers)

        gathered_rows = all_gather_output.view(self.shard_world_size, -1)
        output_rows = [
            output_buffer.view(self.shard_world_size, -1)
            for output_buffer in split_with_sizes_out
        ]
        non_inference_outputs = [output for output in output_rows if not output.is_inference()]
        # PyTorch 2.6 accepts only one tensor per context manager. no_grad does
        # not suppress version-counter bumps from the copy-out operations.
        # pylint: disable=W0212
        with ExitStack() as stack:
            for output in non_inference_outputs:
                stack.enter_context(torch.autograd._unsafe_preserve_version_counter(output))
            # Extension post-hooks consume rank-major payloads, regardless of the
            # logical shard dimension. Only ordinary shards need layout restoration.
            if self.hsdp_params[0].uses_fsdp_extension or all(
                param.hsdp_placement.dim == 0 for param in self.hsdp_params
            ):
                input_split_sizes = metadata.inp_split_sizes
                padding = gathered_rows.size(1) - metadata.total_input_numel
                if padding:
                    # Keep the input rows contiguous for the fused copy-out kernel.
                    input_split_sizes = [*input_split_sizes, padding]
                    output_rows.append(gathered_rows.new_empty((self.shard_world_size, padding)))
                if (self.batch_copy and self.flat_param_buffer is not None and non_inference_outputs
                        and all(not p.uses_fsdp_extension and p.hsdp_placement.dim == 0 for p in self.hsdp_params)
                        and all(len(n) == 1 for n in metadata.param_input_numels)):
                    counters = tuple(non_inference_outputs)
                    try:
                        with torch.autograd._unsafe_preserve_version_counter(counters):
                            pass
                    except (AssertionError, TypeError, AttributeError):
                        self.batch_copy = False
                    else:
                        self._copy_out_cache = (
                            tuple(split_with_sizes_out), tuple(output_rows), counters, tuple(input_split_sizes),
                        )
                torch.split_with_sizes_copy(
                    gathered_rows,
                    input_split_sizes,
                    dim=1,
                    out=output_rows,
                )
            else:
                self._copy_out_mixed_placements(gathered_rows)
        all_gather_result.all_gather_input = None
        all_gather_result.all_gather_output = None
        self.all_gather_result = None

    def _copy_out_mixed_placements(self, gathered_rows: torch.Tensor) -> None:
        """Restore the original parameter order for non-leading shard dimensions."""
        metadata = self.metadata
        column_offset = 0
        for input_numels, hsdp_param in zip(
            metadata.param_input_numels,
            self.hsdp_params,
        ):
            if hsdp_param.hsdp_placement.dim != 0 and len(input_numels) != 1:
                raise NotImplementedError(
                    "Fused non-dim-0 all-gather expects one local shard tensor per parameter."
                )
            for input_numel, output_buffer in zip(
                input_numels,
                hsdp_param.unsharded_param_buffers,
            ):
                gathered_param = gathered_rows.narrow(1, column_offset, input_numel)
                if hsdp_param.hsdp_placement.dim == 0:
                    output_buffer.view(self.shard_world_size, -1).copy_(gathered_param)
                else:
                    packed_shape = list(hsdp_param.sharded_size)
                    packed_shape[0] *= self.shard_world_size
                    packed_param = gathered_param.contiguous().view(packed_shape)
                    param_chunks = torch.chunk(
                        packed_param,
                        self.shard_world_size,
                        dim=0,
                    )
                    torch.cat(
                        param_chunks,
                        dim=hsdp_param.hsdp_placement.dim,
                        out=output_buffer.view(hsdp_param._orig_size),
                    )
                column_offset += input_numel
        if column_offset != metadata.total_input_numel:
            raise AssertionError(
                "Fused all-gather copy-out consumed an unexpected number of elements: "
                f"{column_offset} != {metadata.total_input_numel}"
            )


@dataclass
class GradientBucketLayout:
    """Describe the compact parameter ranges and aligned capacity shared by RS and AR."""

    hsdp_params: list[HSDPParamV2]
    param_offsets: list[int]
    param_numels: list[int]
    total_numel: int


@dataclass
class ReduceScatterBucket:
    """Own one fused reduce-scatter operation and its temporary buffers.

    Bucket construction records only communication metadata and the source
    gradients. Buffer preparation, gradient scaling, collective launch, and
    final result placement are separate execution phases on ``HSDPParamGroup``.

    Parked partials are keyed by the ordered layout and reduction semantics.
    """

    layout: GradientBucketLayout
    unsharded_grads: list[torch.Tensor]
    shard_group: Optional[dist.ProcessGroup]
    shard_world_size: int
    dtype: torch.dtype
    reduce_op: dist.ReduceOp
    needs_avg_div: bool
    source_group: Optional[dist.ProcessGroup] = None
    reduce_scatter_input: Optional[torch.Tensor] = None
    reduce_scatter_output: Optional[torch.Tensor] = None
    handle: Optional[dist.Work] = None

    @property
    def hsdp_params(self) -> list[HSDPParamV2]:
        """Return parameters in their fused-buffer order."""
        return self.layout.hsdp_params

    @property
    def param_offsets(self) -> list[int]:
        """Return parameter offsets in the reduce-scatter output."""
        return self.layout.param_offsets

    @property
    def bucket_key(self) -> tuple:
        """Identity of this bucket's reduce-scatter fusion class."""
        return (
            tuple(id(param) for param in self.hsdp_params),
            tuple(self.param_offsets),
            tuple(self.layout.param_numels),
            id(self.shard_group),
            id(self.source_group),
            self.dtype,
            self.reduce_op,
            self.needs_avg_div,
        )

    @property
    def uses_collective(self) -> bool:
        """Return whether this bucket needs an actual reduce-scatter call."""
        return self.shard_group is not None and self.shard_world_size > 1

    def move_reducescatter_output(self) -> torch.Tensor:
        """Transfer exclusive ownership of the completed output to the next stage."""
        if self.reduce_scatter_output is None:
            raise RuntimeError("Reduce-scatter output has already been released.")
        reduce_scatter_output = self.reduce_scatter_output
        self.reduce_scatter_output = None
        return reduce_scatter_output


@dataclass
class AllReduceBucket:
    """Own the final stage of one fused RS-to-AR bucket chain.

    The bucket shares its parameter layout with exactly one source
    reduce-scatter bucket. Once RS completes, it takes over that bucket's whole
    output tensor and all-reduces it in place without per-parameter repacking.
    """

    layout: GradientBucketLayout
    source_reduce_scatter_bucket: ReduceScatterBucket
    replicate_group: dist.ProcessGroup
    replicate_world_size: int
    dtype: torch.dtype
    reduce_op: dist.ReduceOp
    needs_avg_div: bool
    all_reduce_output: Optional[torch.Tensor] = None
    handle: Optional[dist.Work] = None

    @property
    def hsdp_params(self) -> list[HSDPParamV2]:
        """Return parameters in their fused-buffer order."""
        return self.layout.hsdp_params

    @property
    def param_numels(self) -> list[int]:
        """Return padded parameter sizes in the all-reduce output."""
        return self.layout.param_numels

    @property
    def param_offsets(self) -> list[int]:
        """Return parameter offsets in the all-reduce output."""
        return self.layout.param_offsets

    @property
    def uses_collective(self) -> bool:
        """Return whether this bucket needs an actual all-reduce call."""
        return self.replicate_world_size > 1


def get_all_gather_metadata(hsdp_params: list[HSDPParamV2]) -> AllGatherMetadata:
    """Build metadata for parameters with one all-gather communication dtype."""
    param_input_dtypes = []
    param_input_numels = []
    inp_split_sizes = []
    total_input_numel = 0
    dtype = None
    for hsdp_param in hsdp_params:
        inputs = hsdp_param.all_gather_inputs
        if dtype is None:
            dtype = inputs[0].dtype
        if any(tensor.dtype != dtype for tensor in inputs):
            raise ValueError("All parameters in an all-gather bucket must have the same dtype.")
        input_dtypes = [tensor.dtype for tensor in inputs]
        input_numels = [tensor.numel() for tensor in inputs]
        param_input_dtypes.append(input_dtypes)
        param_input_numels.append(input_numels)
        inp_split_sizes.extend(input_numels)
        total_input_numel += sum(input_numels)
    if dtype is None:
        raise ValueError("Cannot build all-gather metadata for an empty parameter bucket.")
    return AllGatherMetadata(
        param_input_dtypes=param_input_dtypes,
        param_input_numels=param_input_numels,
        dtype=dtype,
        inp_split_sizes=inp_split_sizes,
        total_input_numel=total_input_numel,
    )


def all_gather_copy_in(
    all_gather_inputs: list[torch.Tensor],
    all_gather_output: torch.Tensor,
    inp_split_sizes: list[int],
    all_gather_input_numel: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy local parameter shards and zero the tail of this rank's output row."""
    all_gather_input = all_gather_output.narrow(
        0,
        all_gather_input_numel * rank,
        all_gather_input_numel,
    )
    payload_numel = sum(inp_split_sizes)
    copy_destinations = all_gather_input.narrow(0, 0, payload_numel).split(inp_split_sizes)
    with torch.no_grad():
        # pylint: disable=W0212
        torch._foreach_copy_(copy_destinations, all_gather_inputs)
        if payload_numel < all_gather_input_numel:
            all_gather_input[payload_numel:].zero_()
    return all_gather_input, all_gather_output


def reduce_scatter_copy_in(
    hsdp_params: list[HSDPParamV2],
    unsharded_grads: list[torch.Tensor],
    reduce_scatter_input: torch.Tensor,
    world_size: int,
) -> None:
    """Pack gradients into the rank rows of a fused reduce-scatter input.

    Args:
        hsdp_params: Parameters in bucket order.
        unsharded_grads: Local source gradients in the same order.
        reduce_scatter_input: Flat communication buffer sized by the bucket layout.
        world_size: Number of shards in the reduce-scatter group.
    """
    if len(hsdp_params) != len(unsharded_grads):
        raise AssertionError(
            "reduce_scatter_copy_in expects one hsdp_param per unsharded_grad, but got "
            f"{len(hsdp_params)} params and {len(unsharded_grads)} grads"
        )
    packed_rows = reduce_scatter_input.view(world_size, -1)
    expected_width = sum(param.padded_sharded_param_size.numel() for param in hsdp_params)
    aligned_width = _aligned_numel(expected_width, packed_rows.dtype)
    if packed_rows.size(1) not in (expected_width, aligned_width):
        raise AssertionError(
            f"reduce_scatter_copy_in expected {expected_width} elements per rank "
            f"({aligned_width} with alignment), got {packed_rows.size(1)}"
        )
    padding = packed_rows.size(1) - expected_width
    # A block-aligned weight can have a wider shard than ceil(rows / world_size).
    # Pad before chunking so gradients follow the same boundaries as the weights.
    unsharded_grads = list(unsharded_grads)
    for index, param in enumerate(hsdp_params):
        if isinstance(param.hsdp_placement, RaggedShard):
            grad = unsharded_grads[index]
            rows = param.padded_sharded_param_size[0] * world_size
            if rows != grad.size(0):
                padded = grad.new_zeros((rows, *grad.shape[1:]))
                padded[:grad.size(0)].copy_(grad)
                unsharded_grads[index] = padded
    # The first chunk of each parameter defines its padded shard size. A single
    # ChunkCat can pack dense dim-0 inputs of one source dtype and widen into out.
    enable_chunkcat_cast_fused = len(unsharded_grads) > 1 and all(
        param.hsdp_placement.dim == 0 and grad.dtype == unsharded_grads[0].dtype and grad.is_contiguous()
        for param, grad in zip(hsdp_params, unsharded_grads)
    )
    if enable_chunkcat_cast_fused:
        with torch.no_grad():
            grad_inputs = unsharded_grads
            if padding:
                # Include the tail in the bulk pack so its destination remains contiguous.
                tail = unsharded_grads[0].new_zeros((world_size, padding))
                grad_inputs = [*unsharded_grads, tail]
            torch._chunk_cat(grad_inputs, dim=0, num_chunks=world_size, out=packed_rows)
        return
    column_offset = 0
    with torch.no_grad():
        if padding:
            packed_rows[:, expected_width:].zero_()
        for hsdp_param, unsharded_grad in zip(hsdp_params, unsharded_grads):
            padded_shard_numel = hsdp_param.padded_sharded_param_size.numel()
            packed_grad_slot = packed_rows.narrow(1, column_offset, padded_shard_numel)
            shard_dim = hsdp_param.hsdp_placement.dim
            if shard_dim == 0:
                # pylint: disable=W0212
                torch._chunk_cat(
                    [unsharded_grad],
                    dim=0,
                    num_chunks=world_size,
                    out=packed_grad_slot,
                )
            else:
                grad_chunks = torch.chunk(unsharded_grad, world_size, dim=shard_dim)
                packed_grad = torch.cat(grad_chunks, dim=0).contiguous().view(world_size, -1)
                packed_grad_slot.copy_(packed_grad)
            column_offset += padded_shard_numel


class HSDPParamGroup:
    """Fuse communication for the managed parameters in one fully_shard unit.

    Packs parameter shards into contiguous buckets so communication is issued
    once per compatible route and dtype instead of once per parameter.

    Lifecycle within one training iteration:
        1. Forward -- ``unshard()`` builds the all-gather buckets on first use
           and issues one ``all_gather_into_tensor`` per bucket.
        2. Forward (wait) -- ``wait_for_unshard()`` waits each bucket and copies
           the gathered data out into the per-parameter unsharded buffers.
        3. Backward -- ``launch_reduce_scatter()`` packs gradients, launches
           one reduce-scatter per bucket, and returns a per-submission record.
        4. Backward (finalize) -- the tree queues finish RS, launch replica AR
           in place on the shard buffers, and finish AR before gradient writeback.

    Gradient accumulation is held at bucket granularity in
    ``reduce_partial_outputs``, keyed by the reduce-scatter bucket key. A
    micro-step with ``requires_all_reduce=False`` keeps its whole reduce-scatter
    output there and skips the all-reduce entirely; the next synchronizing
    micro-step adds it back with a single whole-buffer ``add_`` and lets the
    fused all-reduce see the total. The dict lives on the group rather than on
    the bucket because each submission rebuilds the buckets every micro-step,
    and holds whole buffers rather than per-parameter views so accumulation
    costs one kernel per bucket instead of one per parameter.
    """

    def __init__(
        self,
        hsdp_params: list[HSDPParamV2],
        device: Optional[torch.device] = None,
        enable_zero_copy: bool = True,
        comm_ctx: Optional[ParamGroupCommCtx] = None,
    ) -> None:
        self.device = device
        self.hsdp_params = hsdp_params
        self.comm_ctx = comm_ctx or ParamGroupCommCtx()
        self.coalesce_grad_casts = False
        self.static_layout = False
        self._bindings = []
        self._reduce_template = None
        self._grad_splits = None
        self.enable_zero_copy = enable_zero_copy
        self.gradient_scaling_factor = None
        self.requires_all_reduce = True
        self.all_gather_buckets: list[AllGatherBucket] = []
        self._gather_plan: list[AllGatherBucket | HSDPParamV2] = []
        self.reduce_scatter_buckets: list[ReduceScatterBucket] = []
        self.all_reduce_buckets: list[AllReduceBucket] = []
        self.reduce_partial_outputs: dict[tuple, torch.Tensor] = {}

    def enable_static_layout(self) -> None:
        """Share storage across a fixed group of dense, zero-copy leading-axis shards."""
        if not self.enable_zero_copy or self.all_gather_buckets or not self.hsdp_params:
            raise ValueError("Static layout requires a new zero-copy FSDP group")
        self.static_layout = True

    def _cache_bindings(self) -> None:
        # The optimizer can reorder the shards before the first gather.
        for param in self.hsdp_params:
            info = param._module_info
            if (
                info.shared_modules or param._parameter_hook_migrator._orig_param_hooks
                or getattr(info.module.__setattr__, "__func__", None) is not torch.nn.Module.__setattr__
                or info.module._parameters[info.param_name] is not param._unsharded_param
            ):
                raise ValueError("Static FSDP layout requires unshared parameters without hooks")
            self._bindings.append((
                param, info.module._parameters, info.param_name, param._unsharded_param, param.sharded_param,
            ))

    def reshard_static_layout(self) -> None:
        """Release the single dense buffer once all its parameter slots hold local shards."""
        for param, table, key, full, local in self._bindings:
            if table[key] is not full:
                raise RuntimeError("Parameter replaced during compute")
            table[key] = local
            param.sharded_state = ShardedState.SHARDED
        self.all_gather_buckets[0].layer_buffer.storage.resize_(0)

    @staticmethod
    def _make_gather_bucket(params: list[HSDPParamV2], dtype: torch.dtype, sizes: list[int]) -> AllGatherBucket:
        """Create a bucket using the actual communication sizes in elements."""
        group = params[0].mesh_info.shard_process_group
        return AllGatherBucket(
            hsdp_params=params,
            shard_group=group,
            shard_rank=group.rank(),
            shard_world_size=group.size(),
            dtype=dtype,
            metadata=AllGatherMetadata.from_sizes(sizes, dtype),
        )

    def _init_all_gather_buckets(self) -> None:
        """Cache ordinary buckets, leaving extension slots in first-use order."""
        dense = {}
        plan = []
        for param in self.hsdp_params:
            if param.shard_world_size <= 1:
                continue
            if not isinstance(param.mesh_info, FSDPMeshInfo):
                raise ValueError(f"Fused all-gather expects FSDPMeshInfo, got {type(param.mesh_info)}")
            if param.uses_fsdp_extension:
                plan.append(param)
                continue
            key = (id(param.mesh_info.shard_process_group), param.param_dtype or param.orig_dtype)
            if key not in dense:
                dense[key] = []
                plan.append(key)
            dense[key].append(param)

        buckets = {
            key: self._make_gather_bucket(params, key[1], [p._sharded_param_data.numel() for p in params])
            for key, params in dense.items()
        }
        self.all_gather_buckets = list(buckets.values())
        if self.static_layout:
            if (not self.coalesce_grad_casts or len(plan) != 1 or len(buckets) != 1
                    or self.all_gather_buckets[0].hsdp_params != self.hsdp_params
                    or self.all_gather_buckets[0].dtype != torch.bfloat16):
                raise ValueError("Static FSDP layout requires one coalesced BF16 bucket")
            self.all_gather_buckets[0].static_layout = True
        if self.coalesce_grad_casts:
            for bucket in self.all_gather_buckets:
                bucket.batch_copy = True
        self._gather_plan = []
        if len(plan) > len(buckets):
            self._gather_plan = [buckets[item] if isinstance(item, tuple) else item for item in plan]

    def _prepare_extension_gathers(self) -> dict[int, list[torch.Tensor]]:
        """Run each pre-hook once and regroup its payload for this gather only."""
        # Dict insertion order preserves the first occurrence of each collective,
        # even if ordinary and extension parameters are interleaved.
        groups = {}
        for item in self._gather_plan:
            if isinstance(item, AllGatherBucket):
                groups[id(item)] = item
                continue
            tensor = item.all_gather_inputs[0]
            key = (id(item.mesh_info.shard_process_group), tensor.dtype, tensor.device)
            params, tensors = groups.setdefault(key, ([], []))
            params.append(item)
            tensors.append(tensor)

        buckets = []
        inputs = {}
        for group in groups.values():
            if isinstance(group, AllGatherBucket):
                buckets.append(group)
                continue
            params, tensors = group
            bucket = self._make_gather_bucket(params, tensors[0].dtype, [t.numel() for t in tensors])
            buckets.append(bucket)
            inputs[id(bucket)] = tensors
        self.all_gather_buckets = buckets
        return inputs

    def unshard(self, async_op: bool = False) -> None:
        """Launch fused all-gathers for every communication bucket."""
        self.foreach_all_gather(async_op)

    @torch.no_grad()
    def foreach_all_gather(self, async_op: bool = False) -> None:
        """Initialize ordered buckets and launch their all-gathers."""
        if self._bindings:
            bucket = self.all_gather_buckets[0]
            if bucket.all_gather_result is not None:
                return
            if not bucket.is_flat_buffer_valid():
                raise RuntimeError("FSDP shard storage changed")
            src = bucket.flat_param_buffer.to(bucket.dtype)
            dst = torch.empty(src.numel() * bucket.shard_world_size, dtype=src.dtype, device=src.device)
            work = dist.all_gather_into_tensor(dst, src, group=bucket.shard_group, async_op=async_op)
            bucket.all_gather_result = AllGatherResult(src, dst, work)
            return
        # A prefetched gather already owns the hook metadata and communication buffers.
        if any(bucket.all_gather_result is not None for bucket in self.all_gather_buckets):
            return
        if not self.all_gather_buckets and not self._gather_plan:
            self._init_all_gather_buckets()
        extension_inputs = self._prepare_extension_gathers() if self._gather_plan else {}
        for hsdp_param in self.hsdp_params:
            if hsdp_param.shard_world_size <= 1:
                # fast path, skip copy_in process.
                hsdp_param.unshard(async_op)
        for all_gather_bucket in self.all_gather_buckets:
            inputs = extension_inputs.get(id(all_gather_bucket))
            zero_copy = self.enable_zero_copy and inputs is None
            if zero_copy and not all_gather_bucket.is_flat_buffer_valid():
                all_gather_bucket.init_flat_param_buffer(self.device)

            use_flat = zero_copy and all_gather_bucket.is_flat_buffer_valid()
            if not use_flat and inputs is None:
                inputs = [param.all_gather_inputs[0] for param in all_gather_bucket.hsdp_params]
            metadata = all_gather_bucket.metadata
            all_gather_output = torch.empty(
                metadata.aligned_input_numel * all_gather_bucket.shard_world_size,
                dtype=all_gather_bucket.dtype,
                device=self.device if use_flat else inputs[0].device,
            )
            if use_flat:
                if all_gather_bucket.flat_param_buffer.dtype == all_gather_bucket.dtype:
                    all_gather_input = all_gather_bucket.flat_param_buffer
                else:
                    all_gather_input = all_gather_bucket.flat_param_buffer.to(all_gather_bucket.dtype)
            else:
                all_gather_input, all_gather_output = all_gather_copy_in(
                    inputs,
                    all_gather_output,
                    metadata.inp_split_sizes,
                    metadata.aligned_input_numel,
                    all_gather_bucket.shard_rank,
                )

            handle = dist.all_gather_into_tensor(
                all_gather_output,
                all_gather_input,
                group=all_gather_bucket.shard_group,
                async_op=async_op,
            )
            all_gather_bucket.all_gather_result = AllGatherResult(
                all_gather_input=all_gather_input,
                all_gather_output=all_gather_output,
                handle=handle,
            )

    def wait_for_unshard(self) -> None:
        """Wait all fused all-gathers and install stable unsharded parameters."""
        for all_gather_bucket in self.all_gather_buckets:
            all_gather_bucket.copy_out()
        if self._bindings:
            for param, table, key, full, local in self._bindings:
                if table[key] is not local or local.requires_grad != full.requires_grad:
                    raise RuntimeError("Unexpected parameter binding")
                table[key] = full
                param.sharded_state = ShardedState.UNSHARDED
            return
        for hsdp_param in self.hsdp_params:
            hsdp_param.wait_for_unshard()
        if self.static_layout:
            self._cache_bindings()

    def _build_reduce_scatter_buckets(
        self,
        reduce_scatter_reduce_op: dist.ReduceOp,
    ) -> list[ReduceScatterBucket]:
        """Build ordered reduce-scatter metadata for active gradients.

        This method deliberately has no tensor or communication side effects:
        it does not allocate buffers, pack gradients, apply scaling, clear
        source gradients, or launch collectives.
        """
        if self._reduce_template is not None:
            operation, template = self._reduce_template
            if reduce_scatter_reduce_op != operation:
                raise RuntimeError("Static FSDP reduction operation changed")
            grads = [p._unsharded_param.grad for p in self.hsdp_params]
            if all(g is not None and g.dtype == torch.bfloat16 and p.unsharded_accumulated_grad is None
                   and p.sharded_param.requires_grad for g, p in zip(grads, self.hsdp_params)):
                return [replace(template, unsharded_grads=grads)]
        params_by_bucket = {}
        grads_by_bucket = {}
        bucket_groups = {}
        for hsdp_param in self.hsdp_params:
            if not hasattr(hsdp_param, "_unsharded_param") or not hsdp_param.sharded_param.requires_grad:
                continue
            if hsdp_param.unsharded_accumulated_grad is not None:
                unsharded_grad = hsdp_param.unsharded_accumulated_grad_data
            elif hsdp_param.unsharded_param.grad is not None:
                unsharded_grad = hsdp_param.unsharded_grad_data
            else:
                param = hsdp_param.unsharded_param
                local_param = param.to_local() if isinstance(param, DTensor) else param
                unsharded_grad = torch.zeros(
                    local_param.shape, dtype=local_param.dtype, device=local_param.device
                )
            shard_group = (
                hsdp_param.mesh_info.shard_process_group
                if isinstance(hsdp_param.mesh_info, FSDPMeshInfo)
                else None
            )
            reduce_dtype = hsdp_param.reduce_comm_dtype(unsharded_grad)
            replicate_group = (
                hsdp_param.mesh_info.replicate_process_group
                if isinstance(hsdp_param.mesh_info, DDPMeshInfo)
                else None
            )
            source_group = hsdp_param.get_source_replicate_process_group()
            bucket_key = (
                id(shard_group), reduce_dtype, unsharded_grad.device, id(replicate_group),
                hsdp_param.replicate_world_size, isinstance(hsdp_param.mesh_info, DDPMeshInfo), id(source_group),
            )
            if bucket_key not in params_by_bucket:
                params_by_bucket[bucket_key] = []
                grads_by_bucket[bucket_key] = []
                bucket_groups[bucket_key] = (shard_group, source_group)
            params_by_bucket[bucket_key].append(hsdp_param)
            grads_by_bucket[bucket_key].append(unsharded_grad)

        reduce_scatter_buckets = []
        for bucket_key, hsdp_params in params_by_bucket.items():
            shard_group, source_group = bucket_groups[bucket_key]
            shard_world_size = hsdp_params[0].shard_world_size
            if any(
                hsdp_param.shard_world_size != shard_world_size
                for hsdp_param in hsdp_params
            ):
                raise ValueError("A reduce-scatter bucket must use one shard world size.")
            needs_avg_div = reduce_scatter_reduce_op == dist.ReduceOp.AVG
            communication_op = dist.ReduceOp.SUM if needs_avg_div else reduce_scatter_reduce_op
            reduce_scatter_buckets.append(
                ReduceScatterBucket(
                    layout=self._build_gradient_bucket_layout_from(hsdp_params, bucket_key[1]),
                    unsharded_grads=grads_by_bucket[bucket_key],
                    shard_group=shard_group,
                    shard_world_size=shard_world_size,
                    dtype=bucket_key[1],
                    reduce_op=communication_op,
                    needs_avg_div=needs_avg_div,
                    source_group=source_group,
                )
            )
        if self.static_layout and self._reduce_template is None:
            if len(reduce_scatter_buckets) != 1:
                raise ValueError("Static FSDP layout requires a single gradient bucket")
            first = reduce_scatter_buckets[0]
            if (first.hsdp_params != self.hsdp_params or first.dtype != torch.float32
                    or first.source_group is not None or any(
                        p.offload_to_cpu or p.apply_grad_on_fp32_main_grad or p.orig_dtype != torch.bfloat16
                        for p in self.hsdp_params)):
                raise ValueError("Expected dense BF16 parameters with FP32 reduction")
            # Cache metadata only, never autograd tensors or in-flight collectives.
            self._reduce_template = reduce_scatter_reduce_op, replace(first, unsharded_grads=[])
            lengths = list(first.layout.param_numels)
            tail = first.layout.total_numel - sum(lengths)
            self._grad_splits = lengths + ([tail] if tail else [])
        return reduce_scatter_buckets

    @staticmethod
    def _build_gradient_bucket_layout_from(
        hsdp_params: list[HSDPParamV2], dtype: torch.dtype
    ) -> GradientBucketLayout:
        param_offsets = []
        param_numels = []
        flat_offset = 0
        for hsdp_param in hsdp_params:
            param_numel = hsdp_param.padded_sharded_param_size.numel()
            param_offsets.append(flat_offset)
            param_numels.append(param_numel)
            flat_offset += param_numel
        return GradientBucketLayout(hsdp_params, param_offsets, param_numels, _aligned_numel(flat_offset, dtype))

    @staticmethod
    def _build_all_reduce_buckets(
        reduce_scatter_buckets: list[ReduceScatterBucket],
    ) -> list[AllReduceBucket]:
        """Build one optional all-reduce stage for each RS bucket."""
        all_reduce_buckets = []
        for reduce_scatter_bucket in reduce_scatter_buckets:
            representative_param = reduce_scatter_bucket.hsdp_params[0]
            if not isinstance(representative_param.mesh_info, DDPMeshInfo):
                # FSDP, no need allreduce on replicate mesh dim. skip build relative allreduce-bucket.
                if any(
                    isinstance(hsdp_param.mesh_info, DDPMeshInfo)
                    for hsdp_param in reduce_scatter_bucket.hsdp_params[1:]
                ):
                    raise ValueError(
                        "A reduce-scatter bucket cannot mix parameters with and without "
                        "a subsequent all-reduce."
                    )
                continue
            replicate_group = representative_param.mesh_info.replicate_process_group
            replicate_world_size = representative_param.replicate_world_size
            for hsdp_param in reduce_scatter_bucket.hsdp_params[1:]:
                if (
                    not isinstance(hsdp_param.mesh_info, DDPMeshInfo)
                    or hsdp_param.mesh_info.replicate_process_group is not replicate_group
                    or hsdp_param.replicate_world_size != replicate_world_size
                ):
                    raise ValueError(
                        "All parameters in a reduce-scatter bucket must share one "
                        "subsequent all-reduce group."
                    )
            all_reduce_buckets.append(
                AllReduceBucket(
                    layout=reduce_scatter_bucket.layout,
                    source_reduce_scatter_bucket=reduce_scatter_bucket,
                    replicate_group=replicate_group,
                    replicate_world_size=replicate_world_size,
                    dtype=reduce_scatter_bucket.dtype,
                    reduce_op=reduce_scatter_bucket.reduce_op,
                    needs_avg_div=reduce_scatter_bucket.needs_avg_div,
                )
            )
        return all_reduce_buckets

    def _issue_reduce_scatter_buckets(self, buckets: list[ReduceScatterBucket], async_op: bool) -> None:
        """Prepare RS buffers, release source gradients, and launch communication."""
        for reduce_scatter_bucket in buckets:
            reduce_scatter_input = torch.empty(
                reduce_scatter_bucket.layout.total_numel * reduce_scatter_bucket.shard_world_size,
                dtype=reduce_scatter_bucket.dtype,
                device=reduce_scatter_bucket.unsharded_grads[0].device,
            )
            reduce_scatter_copy_in(
                reduce_scatter_bucket.hsdp_params,
                reduce_scatter_bucket.unsharded_grads,
                reduce_scatter_input,
                reduce_scatter_bucket.shard_world_size,
            )
            factor = self.gradient_scaling_factor
            if not isinstance(factor, (int, float)) or factor != 1:
                apply_gradient_scaling_factor(reduce_scatter_input, factor)
            reduce_scatter_bucket.reduce_scatter_input = reduce_scatter_input
            if not reduce_scatter_bucket.uses_collective:
                reduce_scatter_bucket.reduce_scatter_output = reduce_scatter_input
            else:
                reduce_scatter_bucket.reduce_scatter_output = reduce_scatter_input.new_empty(
                    reduce_scatter_bucket.layout.total_numel
                )

            for hsdp_param in reduce_scatter_bucket.hsdp_params:
                if hsdp_param.unsharded_accumulated_grad is not None:
                    hsdp_param.unsharded_accumulated_grad = None
                else:
                    hsdp_param.unsharded_param.grad = None
            reduce_scatter_bucket.unsharded_grads = []
            if not reduce_scatter_bucket.uses_collective:
                reduce_scatter_bucket.handle = None
                continue
            reduce_scatter_bucket.handle = dist.reduce_scatter_tensor(
                output=reduce_scatter_bucket.reduce_scatter_output,
                input=reduce_scatter_bucket.reduce_scatter_input,
                group=reduce_scatter_bucket.shard_group,
                op=reduce_scatter_bucket.reduce_op,
                async_op=async_op,
            )

    @torch.no_grad()
    def launch_reduce_scatter(
        self, reduce_op: dist.ReduceOp, async_op: bool = True,
    ) -> "FusedGradientReduction":
        """Submit RS and return a record owned by this backward submission."""
        buckets = self._build_reduce_scatter_buckets(reduce_op)
        replica_buckets = self._build_all_reduce_buckets(buckets)
        self._issue_reduce_scatter_buckets(buckets, async_op)
        return FusedGradientReduction(self, buckets, replica_buckets, self.requires_all_reduce)

    @torch.no_grad()
    def foreach_reducescatter(
        self,
        reduce_scatter_reduce_op: dist.ReduceOp = dist.ReduceOp.AVG,
        async_op: bool = True,
    ) -> None:
        """Launch fused RS through the standalone parameter-group interface."""
        reduction = self.launch_reduce_scatter(reduce_scatter_reduce_op, async_op)
        self.reduce_scatter_buckets = reduction.shard_buckets
        self.all_reduce_buckets = reduction.replica_buckets
        if not self.reduce_scatter_buckets:
            return
        if async_op:
            self.comm_ctx.pre_param_group = self
        else:
            self.wait_reduce_scatter_and_issue_all_reduce(async_op=False)
            self.wait_all_reduce_and_save_grad()

    @staticmethod
    def _wait_reduce_scatter_buckets(buckets: list[ReduceScatterBucket]) -> None:
        """Wait prepared RS buckets and finish shard-dimension averaging."""
        for reduce_scatter_bucket in buckets:
            if reduce_scatter_bucket.handle is not None:
                reduce_scatter_bucket.handle.wait()
                reduce_scatter_bucket.handle = None
            reduce_scatter_bucket.reduce_scatter_input = None
            if reduce_scatter_bucket.reduce_scatter_output is None:
                raise RuntimeError("Reduce-scatter bucket has not been prepared.")
            if reduce_scatter_bucket.needs_avg_div and reduce_scatter_bucket.shard_world_size > 1:
                reduce_scatter_bucket.reduce_scatter_output.div_(
                    reduce_scatter_bucket.shard_world_size
                )


    @staticmethod
    def _issue_all_reduce_buckets(
        all_reduce_buckets: list[AllReduceBucket],
        async_op: bool,
    ) -> None:
        """Launch in-place AR for bucket outputs transferred from RS."""
        for all_reduce_bucket in all_reduce_buckets:
            if all_reduce_bucket.all_reduce_output is None:
                raise RuntimeError("All-reduce bucket has not received its reduce-scatter output.")
            if not all_reduce_bucket.uses_collective:
                all_reduce_bucket.handle = None
                continue
            all_reduce_bucket.handle = dist.all_reduce(
                all_reduce_bucket.all_reduce_output,
                group=all_reduce_bucket.replicate_group,
                op=all_reduce_bucket.reduce_op,
                async_op=async_op,
            )

    @staticmethod
    def _sum_source_replica_gradients(buckets: list[ReduceScatterBucket]) -> None:
        """Sum completed shard gradients over replicated source axes."""
        views_by_group = {}
        for bucket in buckets:
            if bucket.source_group is not None:
                output = bucket.reduce_scatter_output
                key = (bucket.source_group, output.dtype, output.device)
                views_by_group.setdefault(key, []).append(output)

        for (group, _, _), views in views_by_group.items():
            if len(views) == 1:
                dist.all_reduce(views[0], op=dist.ReduceOp.SUM, group=group, async_op=False)
            else:
                packed = torch.cat(views)
                dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=group, async_op=False)
                for view, reduced in zip(views, packed.split([view.numel() for view in views])):
                    view.copy_(reduced)

    @torch.no_grad()
    def finish_reduce_scatter(self, reduction: "FusedGradientReduction") -> None:
        """Wait RS, merge partials and move completed buffers to replica buckets."""
        self._wait_reduce_scatter_buckets(reduction.shard_buckets)
        self._sum_source_replica_gradients(reduction.shard_buckets)
        replica_by_source = {
            id(bucket.source_reduce_scatter_bucket): bucket for bucket in reduction.replica_buckets
        }
        ready = []
        for bucket in reduction.shard_buckets:
            replica_bucket = replica_by_source.get(id(bucket))
            key = bucket.bucket_key
            if replica_bucket is not None and replica_bucket.uses_collective and not reduction.requires_all_reduce:
                output = bucket.move_reducescatter_output()
                partial = self.reduce_partial_outputs.get(key)
                if partial is None:
                    self.reduce_partial_outputs[key] = output
                else:
                    partial.add_(output)
                continue

            partial = self.reduce_partial_outputs.pop(key, None)
            if partial is not None:
                bucket.reduce_scatter_output.add_(partial)
            if replica_bucket is not None and replica_bucket.uses_collective:
                replica_bucket.all_reduce_output = bucket.move_reducescatter_output()
                ready.append(replica_bucket)
            else:
                self._apply_final_reduce_scatter_bucket(bucket)
        reduction.shard_buckets = []
        reduction.replica_buckets = ready

    def wait_reduce_scatter_and_issue_all_reduce(self, async_op: bool = True) -> None:
        """Finish standalone fused RS and launch its replica reductions."""
        reduction = FusedGradientReduction(
            self, self.reduce_scatter_buckets, self.all_reduce_buckets, self.requires_all_reduce,
        )
        reduction.finish_reduce_scatter()
        reduction.issue_async_allreduce(async_op)
        self.reduce_scatter_buckets = reduction.shard_buckets
        self.all_reduce_buckets = reduction.replica_buckets
        if self.all_reduce_buckets:
            self.comm_ctx.all_reduce_param_group = self

    def _apply_final_reduce_scatter_bucket(self, bucket: ReduceScatterBucket) -> None:
        """Apply final FSDP gradients and finish any copies to the host."""
        # Take ownership of the output before releasing the bucket. Each gradient below is a view of it.
        output = bucket.move_reducescatter_output()
        if (self._grad_splits is not None and bucket.layout is self._reduce_template[1].layout
                and all(p.sharded_param.grad is None for p in bucket.hsdp_params)):
            views = output.bfloat16().split(self._grad_splits)
            for param, view in zip(bucket.hsdp_params, views):
                if param.source_shard_info is None:
                    param.publish_shard_view(view)
                else:
                    param.reduce_scatter_comm_ctx.reduce_scatter_output = view
            return
        if (self.coalesce_grad_casts
                and output.dtype == torch.float32
                and all(p.get_source_replicate_process_group() is None
                        and not p.apply_grad_on_fp32_main_grad
                        and not p.offload_to_cpu
                        and p.orig_dtype == torch.bfloat16
                        for p in bucket.hsdp_params)):
            output = output.bfloat16()
        need_synchronize = False
        for param, offset, numel in zip(bucket.hsdp_params, bucket.param_offsets, bucket.layout.param_numels):
            grad_view = output.narrow(0, offset, numel)
            if param.source_shard_info is None:
                need_synchronize = param.apply_reduced_grad(grad_view) or need_synchronize
            else:
                # Keep the view for the root to finish the source-layout reduction before writeback.
                param.reduce_scatter_comm_ctx.reduce_scatter_output = grad_view
        if need_synchronize:
            # Finish first-bind nonblocking copies before a later backward can
            # accumulate into the CPU gradient, including an FP32 main_grad.
            torch.get_device_module(output.device).current_stream(output.device).synchronize()

    @staticmethod
    @torch.no_grad()
    def finish_all_reduce(buckets: list[AllReduceBucket]) -> None:
        """Wait replica all-reduces and expose their per-parameter output views."""
        for all_reduce_bucket in buckets:
            if all_reduce_bucket.handle is not None:
                all_reduce_bucket.handle.wait()
                all_reduce_bucket.handle = None
            if all_reduce_bucket.all_reduce_output is None:
                raise RuntimeError("All-reduce output has already been released.")
            if all_reduce_bucket.needs_avg_div and all_reduce_bucket.replicate_world_size > 1:
                all_reduce_bucket.all_reduce_output.div_(all_reduce_bucket.replicate_world_size)
            for hsdp_param, param_numel, param_offset in zip(
                all_reduce_bucket.hsdp_params,
                all_reduce_bucket.param_numels,
                all_reduce_bucket.param_offsets,
            ):
                grad = all_reduce_bucket.all_reduce_output.narrow(0, param_offset, param_numel)
                _accumulate_all_reduce_output(hsdp_param, grad)
            all_reduce_bucket.all_reduce_output = None

    def wait_all_reduce_and_save_grad(self) -> None:
        """Finish replica reductions from the standalone parameter-group interface."""
        self.finish_all_reduce(self.all_reduce_buckets)
        self.all_reduce_buckets = []
        if self.comm_ctx.all_reduce_param_group is self:
            self.comm_ctx.all_reduce_param_group = None

    def reset_iter_state(self) -> None:
        """Drop communication references after a completed iteration."""
        for all_gather_bucket in self.all_gather_buckets:
            if all_gather_bucket.all_gather_result is not None:
                all_gather_bucket.all_gather_result.all_gather_input = None
                all_gather_bucket.all_gather_result.all_gather_output = None
                all_gather_bucket.all_gather_result.handle = None
                all_gather_bucket.all_gather_result = None
        for reduce_scatter_bucket in self.reduce_scatter_buckets:
            reduce_scatter_bucket.unsharded_grads = []
            reduce_scatter_bucket.reduce_scatter_input = None
            reduce_scatter_bucket.reduce_scatter_output = None
            reduce_scatter_bucket.handle = None
        for all_reduce_bucket in self.all_reduce_buckets:
            all_reduce_bucket.all_reduce_output = None
            all_reduce_bucket.handle = None
        self.reduce_scatter_buckets = []
        self.all_reduce_buckets = []
        self.reduce_partial_outputs.clear()
        if self.comm_ctx.pre_param_group is self:
            self.comm_ctx.pre_param_group = None
        if self.comm_ctx.all_reduce_param_group is self:
            self.comm_ctx.all_reduce_param_group = None


@dataclass
class FusedGradientReduction:
    """Communication buffers and replica-sync policy for one unit submission."""

    group: HSDPParamGroup
    shard_buckets: list[ReduceScatterBucket]
    replica_buckets: list[AllReduceBucket]
    requires_all_reduce: bool
    defer_all_reduce: bool = False

    def replica_key(self) -> int:
        """Identify the owning fused unit across submissions."""
        return id(self.group)

    def accumulate_shards(self, previous: "FusedGradientReduction") -> None:
        """Sum matching replica buffers before launching the collective."""
        for current, prior in zip(self.replica_buckets, previous.replica_buckets, strict=True):
            if current.source_reduce_scatter_bucket.bucket_key != prior.source_reduce_scatter_bucket.bucket_key:
                raise RuntimeError("Replica bucket layout changed between repeated backward calls")
            current.all_reduce_output.add_(prior.all_reduce_output)

    def finish_reduce_scatter(self) -> None:
        """Finish shard reductions and identify replica work to launch."""
        self.group.finish_reduce_scatter(self)

    def issue_async_allreduce(self, async_op: bool = True) -> None:
        """Submit ready replica buckets in their original order."""
        self.group._issue_all_reduce_buckets(self.replica_buckets, async_op)  # pylint: disable=protected-access

    def wait_and_split_grads(self) -> None:
        """Finish replica reductions and publish gradient views."""
        self.group.finish_all_reduce(self.replica_buckets)
        self.replica_buckets.clear()


class AllReduceParamGroup:
    """Group HSDP parameters by replicate group for one fused async all-reduce.

    Used by the ``comm_fusion=False`` path only: there each parameter issues its
    own reduce-scatter, and this class re-fuses the resulting shards so the
    replicate-dimension all-reduce is still a single collective. The
    ``comm_fusion=True`` path never builds this group -- it fuses at the bucket
    level via ``AllReduceBucket``.

    Zero-copy is achieved by pre-allocating one contiguous buffer with 512-byte
    alignment, having each ``reduce_scatter_grad`` write straight into an aligned
    view of it, all-reducing the whole buffer once, and slicing gradients back
    out of those views.

    Numerical-correctness constraints (each is load-bearing, do not "simplify"):

    - The all-reduce uses SUM. For AVG, ``wait_and_split_grads`` divides the
      fused buffer by ``replicate_world_size`` before exposing parameter views.
    - The buffer is zero-initialized so the padding regions contribute nothing
      to the SUM.

    Attributes:
        replicate_group: Process group for the replicate dimension.
        hsdp_params: Parameters sharing that replicate group.
        reduce_dtype: Uniform element type of the fused buffer.
        reduce_op: Caller-requested op (AVG or SUM); decides the final scaling.
        replicate_world_size: Size of the replicate group.
        fused_buffer: Contiguous aligned buffer for all parameters; released
            once ``wait_and_split_grads`` has handed out its views.
        param_offsets: Element offset of each parameter inside the buffer.
        param_numels: Padded element count of each parameter.
        all_reduce_handle: In-flight async all-reduce work, or None.
    """

    ALIGNMENT_BYTES = _COMM_ALIGNMENT_BYTES

    def __init__(
        self,
        replicate_group: dist.ProcessGroup,
        hsdp_params: List[HSDPParamV2],
        reduce_op: dist.ReduceOp,
    ) -> None:
        self.defer_all_reduce = False
        self.replicate_group = replicate_group
        self.hsdp_params = hsdp_params
        self.reduce_dtype = hsdp_params[0].reduce_comm_dtype()
        self.reduce_op = reduce_op
        self.replicate_world_size = replicate_group.size() if replicate_group else 1
        self.fused_buffer: Optional[torch.Tensor] = None
        self.param_offsets: List[int] = []
        self.param_numels: List[int] = []
        self.all_reduce_handle: Optional[dist.Work] = None

    def compute_aligned_layout(self) -> int:
        """Compute packed parameter offsets and align the total buffer size."""
        self.param_offsets = []
        self.param_numels = []
        current_offset = 0
        for hsdp_param in self.hsdp_params:
            numel = hsdp_param.padded_sharded_param_size.numel()
            self.param_numels.append(numel)
            self.param_offsets.append(current_offset)
            current_offset += numel
        return _aligned_numel(current_offset, self.reduce_dtype, self.ALIGNMENT_BYTES)

    def replica_key(self) -> int:
        """The first parameter uniquely identifies this unit's replica group."""
        return id(self.hsdp_params[0])

    def accumulate_shards(self, previous: "AllReduceParamGroup") -> None:
        """Sum the aligned shard buffers before replica synchronization."""
        if self.hsdp_params != previous.hsdp_params:
            raise RuntimeError("Replica group layout changed between repeated backward calls")
        self.fused_buffer.add_(previous.fused_buffer)

    def allocate_fused_buffer(self, device: torch.device) -> None:
        """Allocate and zero the fused all-reduce buffer."""
        self.fused_buffer = torch.zeros(
            self.compute_aligned_layout(),
            dtype=self.reduce_dtype,
            device=device,
        )

    def get_param_buffer_view(self, index: int) -> torch.Tensor:
        """Return one parameter's padded communication view."""
        if self.fused_buffer is None:
            raise RuntimeError("Fused buffer not allocated. Call allocate_fused_buffer first.")
        return self.fused_buffer.narrow(
            0,
            self.param_offsets[index],
            self.param_numels[index],
        )

    def get_param_grad_view(self, index: int, target_shape: torch.Size) -> torch.Tensor:
        """Return one parameter's actual-shard gradient view."""
        return self.get_param_buffer_view(index).narrow(0, 0, target_shape.numel()).view(target_shape)

    def accumulate_reduce_partial_outputs(self) -> None:
        """Merge no-all-reduce micro-step outputs into the current buffer."""
        if self.fused_buffer is None:
            return
        for index, hsdp_param in enumerate(self.hsdp_params):
            if hsdp_param.reduce_partial_output is None:
                continue
            partial_output = hsdp_param.reduce_partial_output
            if partial_output.dtype != self.reduce_dtype:
                partial_output = partial_output.to(self.reduce_dtype)
            self.get_param_buffer_view(index).add_(partial_output.view(-1))
            hsdp_param.reduce_partial_output = None

    def issue_async_allreduce(self) -> None:
        """Launch SUM all-reduce and leave AVG scaling to the wait path."""
        if self.fused_buffer is None:
            raise RuntimeError("Fused buffer not allocated.")
        self.all_reduce_handle = dist.all_reduce(
            self.fused_buffer,
            op=dist.ReduceOp.SUM,
            group=self.replicate_group,
            async_op=True,
        )

    def wait_and_split_grads(self) -> None:
        """Wait all-reduce, apply AVG scaling if needed, and expose parameter views."""
        if self.all_reduce_handle is not None:
            self.all_reduce_handle.wait()
            self.all_reduce_handle = None
        if self.fused_buffer is not None and self.reduce_op == dist.ReduceOp.AVG and self.replicate_world_size > 1:
            self.fused_buffer.div_(self.replicate_world_size)
        for index, hsdp_param in enumerate(self.hsdp_params):
            reduced_grad = self.get_param_grad_view(index, hsdp_param.sharded_size)
            _accumulate_all_reduce_output(hsdp_param, reduced_grad)
        self.fused_buffer = None
