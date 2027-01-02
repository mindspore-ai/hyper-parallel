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
"""Runtime patches installed for the duration of a level-1 dry run.

A dry run keeps the real training path and replaces only steps whose input
value cannot be produced without peers: collectives the fake backend leaves
unwritten, rank-0 filesystem duties no other process will perform, and expert
IDs whose rows never left this rank. Control flow, barriers and dataset cache
build ordering run unchanged against the fake backend.
:func:`dry_run_patches` installs those replacements around trainer
construction and training and restores them on exit, so production modules
carry no dry-run branches and keep looking up their normal helpers.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import wraps
import logging
import os
import sys

logger = logging.getLogger(__name__)

_MISSING = object()


def _dry_run_discover_indexed_paths(
    current_path: str,
    rank: int,
    world_size: int,
    distributed_walk: bool,
    file_suffix: str,
) -> list[str]:
    """Walk every shard in rank order instead of gathering per-rank layouts."""
    del rank
    # Imported lazily so importing this module stays torch-free.
    from hyper_parallel.data.offline import build_dataset  # pylint: disable=C0415

    if not distributed_walk:
        return build_dataset._walk_data_directories(
            [current_path], file_suffix)

    subdirectories = []
    top_files = []
    for name in os.listdir(current_path):
        path = os.path.join(current_path, name)
        if os.path.isdir(path):
            subdirectories.append(path)
        elif name.endswith(file_suffix):
            top_files.append(os.path.splitext(path)[0] if file_suffix == ".bin" else path)
    file_paths = list(top_files)
    for shard_rank in range(world_size):
        file_paths.extend(
            build_dataset._walk_data_directories(
                subdirectories[shard_rank::world_size], file_suffix)
        )
    return file_paths


def _make_dry_run_create_dataloader_context(original):
    """Force every dry-run rank to read its own input instead of broadcasting."""

    def create_dataloader_parallel_context(
        mesh_context,
        *,
        data_index_cache: bool = False,
        tp_source_rank: int | None = 0,
        shared_storage: bool = True,
        barrier=None,
    ):
        """Force every dry-run rank to read its own DataLoader input."""
        tp_size = int(getattr(mesh_context, "tp_size", 1))
        if tp_source_rank is not None and tp_size > 1 and 0 <= tp_source_rank < tp_size:
            logger.info(
                "Dry run: this process owns its DataLoader input; "
                "the TP batch broadcast (tp_source_rank=%d) is skipped.",
                tp_source_rank,
            )
            tp_source_rank = None
        return original(
            mesh_context,
            data_index_cache=data_index_cache,
            tp_source_rank=tp_source_rank,
            shared_storage=shared_storage,
            barrier=barrier,
        )

    return create_dataloader_parallel_context


def _dry_run_is_index_cache_owner(rank: int) -> bool:
    """The single dry-run process fetches a missing shared index cache."""
    del rank
    return True


def _dry_run_build_norm_shard_plan(model, excluded_params, mesh_context):
    """Check local shard geometry and count each local dense gradient once."""
    del mesh_context
    # Keep this module torch-free until the trainer runs.
    import torch.distributed as dist  # pylint: disable=C0415
    from hyper_parallel.core.utils.clip_grad import NormShardPlan, _norm_coverage  # pylint: disable=C0415

    rank = dist.get_rank() if dist.is_initialized() else 0
    excluded_ids = {id(param) for param in excluded_params}
    representatives = {}
    replica_ranks = {}
    for fqn, param in model.named_parameters():
        if param.requires_grad and id(param) not in excluded_ids:
            _norm_coverage(param)
            representatives[fqn] = True
            replica_ranks[fqn] = (rank,)
    return NormShardPlan(representatives, replica_ranks)


def _dry_run_check_dense_grad_presence(present, replica_ranks):
    """Keep the local stale-plan check without exchanging masks with absent peers."""
    if present.keys() != replica_ranks.keys():
        raise ValueError("Dense parameter names changed after norm shard planning")


def _dry_run_all_gather_object(local_object, world_size: int, use_collectives: bool):
    """Return this rank's own object as a one-element gather list.

    A single dry-run process has only its own plan/write results, matching the
    non-collective gather path. Callers handle a one-element list: the planner's
    ``_own_plan_index`` and ``_build_load_plan`` fall back to index 0, and other
    consumers (broadcast groups, finalize results) only iterate the entries.
    Returning ``world_size`` copies would tell the planner every peer holds this
    rank's shards and change ownership/redundancy decisions.
    """
    del world_size, use_collectives
    return [local_object]


def _dry_run_ep_exchange_counts(counts, group=None):
    """Every peer sends back the counts this rank sent it."""
    del group
    return counts.clone()


def _dry_run_all_to_all(x, send_counts: list[int], recv_counts: list[int], group=None):
    """Return the payload unchanged after checking the caller's counts add up."""
    del group
    if sum(send_counts) != x.shape[0]:
        raise ValueError(
            f"dry-run all_to_all: send counts sum to {sum(send_counts)} "
            f"but the payload has {x.shape[0]} rows")
    if sum(recv_counts) != sum(send_counts):
        raise ValueError(
            "dry-run all_to_all: receive counts must sum to the send total "
            f"({sum(recv_counts)} != {sum(send_counts)})")
    return x


def _make_dry_run_halo_exchange(original, get_backend):
    """Keep one-way convolution halos differentiable without reading an absent peer."""
    def exchange(input_tensor, input_splits, output_splits, group=None):
        """Use the native exchange for real groups and two-way transfers."""
        recv_rows = sum(output_splits)
        if (input_tensor.shape[0] and recv_rows) or get_backend(group) != "fake":
            return original(input_tensor, input_splits, output_splits, group=group)

        # At the first CP rank backward receives without sending, and at the
        # last rank forward does. FakeProcessGroup cannot copy from zero rows.
        # An empty reduction retains the gradient edge without reading tail values.
        zero = input_tensor[:0].sum()
        return zero.expand(recv_rows, *input_tensor.shape[1:]).clone()

    return exchange


def _normalize_one_way_splits(splits, rows, size):
    """Validate explicit splits or infer the native equal-split default."""
    if size <= 0:
        raise ValueError("all-to-all requires a non-empty process group")
    if splits is None or len(splits) == 0:
        if rows % size:
            raise ValueError("equal all-to-all splits require divisible tensor rows")
        return (rows // size,) * size
    if len(splits) != size or any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0 for count in splits):
        raise ValueError(f"all-to-all splits must have {size} non-negative integer entries")
    if sum(splits) != rows:
        raise ValueError("all-to-all splits must sum to the tensor row count")
    return tuple(splits)


def _validate_one_way_splits(input_rows, output_rows, input_splits, output_splits, group, dist):
    """Reject malformed local geometry rather than hiding it in a placeholder."""
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    sends = _normalize_one_way_splits(input_splits, input_rows, size)
    receives = _normalize_one_way_splits(output_splits, output_rows, size)
    if not 0 <= rank < size or sends[rank] != receives[rank]:
        raise ValueError("one-way all-to-all has inconsistent local rank or self split")
    return size


def _make_dry_run_eager_all_to_all(original, dist, is_tracing_or_compiling):
    """Patch the public Torch collective only for valid eager fake receive-only calls."""
    # The patch module must remain importable without torch.
    import torch  # pylint: disable=C0415

    @wraps(original)
    def exchange(output, input, output_split_sizes=None, input_split_sizes=None,  # pylint: disable=redefined-builtin
                 group=None, async_op=False):
        """Fill absent peer rows while preserving the native work handle and API."""
        # A reference imported by another module during the scope must not
        # continue substituting peer values after the public interface is restored.
        if (dist.all_to_all_single is not exchange or is_tracing_or_compiling()
                or not torch.is_tensor(input) or not torch.is_tensor(output)
                or torch.overrides.has_torch_function((input, output))  # pylint: disable=not-callable
                or input.ndim == 0 or output.ndim == 0 or input.shape[0] or not output.shape[0]
                or group == dist.GroupMember.NON_GROUP_MEMBER or dist.get_backend(group) != "fake"):
            return original(output, input, output_split_sizes=output_split_sizes,
                            input_split_sizes=input_split_sizes, group=group, async_op=async_op)
        size = _validate_one_way_splits(input.shape[0], output.shape[0],
                                       input_split_sizes, output_split_sizes, group, dist)
        if (output.shape[1:] != input.shape[1:] or output.dtype != input.dtype
                or output.device != input.device):
            raise ValueError("all-to-all receive buffer does not match input shape, dtype and device")
        # Preserve the real destination. A zero-row view performs no peer transfer
        # but gives async callers a native FakeWork without allocating a padded send.
        with torch.no_grad():
            output.zero_()
        zeros = [0] * size
        return original(output[:0], input, output_split_sizes=zeros,
                        input_split_sizes=zeros, group=group, async_op=async_op)

    return exchange


def _make_dry_run_differentiable_all_to_all(original, dist, is_tracing_or_compiling):
    """Preserve both directions of one-way variable-split autograd exchanges."""
    # The patch module must remain importable without torch.
    import torch  # pylint: disable=C0415

    class _OneWayAllToAll(torch.autograd.Function):
        """Allocate independent output and inverse-gradient buffers, with no peer values."""

        @staticmethod
        def forward(ctx, input_tensor, recv_rows):  # pylint: disable=arguments-differ
            """Materialize the output without retaining the input storage."""
            ctx.input_shape = input_tensor.shape
            return input_tensor.new_zeros((recv_rows, *input_tensor.shape[1:]))

        @staticmethod
        def backward(ctx, grad_output):
            """The inverse exchange cannot supply real peer gradients."""
            return grad_output.new_zeros(ctx.input_shape), None

    def exchange(input_tensor, input_splits, output_splits, group):
        """Handle one-way traffic before the native autograd inverse can fail."""
        recv_rows = sum(output_splits)
        if (is_tracing_or_compiling() or input_tensor.ndim == 0
                or bool(input_tensor.shape[0]) == bool(recv_rows) or dist.get_backend(group) != "fake"):
            return original(input_tensor, input_splits, output_splits, group)
        _validate_one_way_splits(input_tensor.shape[0], recv_rows, input_splits, output_splits, group, dist)
        return _OneWayAllToAll.apply(input_tensor, recv_rows)

    return exchange


def _make_dry_run_all_to_all():
    """Return a distinct all-to-all replacement for one patched attribute.

    ``ep_all_to_all`` and ``ep_all_to_all_async`` get separate function objects
    so restore can tell which production original each late-imported alias
    belongs to.
    """

    def ep_all_to_all(x, send_counts: list[int], recv_counts: list[int], group=None):
        """Return the payload unchanged after checking the caller's counts add up."""
        return _dry_run_all_to_all(x, send_counts, recv_counts, group)

    return ep_all_to_all


def _dry_run_ep_local_expert_ids(self, global_ids):
    """Fold slots that never left this rank onto its local expert range."""
    return global_ids % self.local_experts


def _dry_run_local_expert_indices(
    indices, expert_offset: int, local_expert_count: int
):
    """Fold received rows that never left this rank onto its local experts."""
    del expert_offset
    return indices % local_expert_count


def _dry_run_variable_all_gather(input_tensor, output_splits, group):
    """Fill this rank's shard slot locally and zero the peer slots.

    The output keeps the real total row count (``sum(output_splits)``), so
    downstream shapes and the ``ceil(sequence_length / encoder_cp_size)``
    padding stay identical. Allocate each receive buffer (including the local
    one) and a separate backward destination like the real path. Only this
    rank's rows are real; peer rows are zeros, so values are not a real run's.
    """
    # Keep the level-1 patch module importable without torch.
    import torch  # pylint: disable=C0415
    import torch.distributed as dist  # pylint: disable=C0415

    if input_tensor.ndim == 0:
        raise ValueError("variable all-gather input must have at least one dimension")
    splits = tuple(output_splits)
    if not splits:
        raise ValueError("output_splits must contain at least one group rank")
    if any(not isinstance(rows, int) or isinstance(rows, bool) or rows < 0 for rows in splits):
        raise ValueError(f"output_splits must contain non-negative integers, got {splits!r}")
    group_rank = int(dist.get_rank(group=group))
    if group_rank < 0 or group_rank >= len(splits):
        raise ValueError(f"group rank must be in [0, {len(splits)}), got {group_rank}")
    if input_tensor.shape[0] != splits[group_rank]:
        raise ValueError(
            "variable all-gather local rows must match output_splits at the group rank, "
            f"got local_rows={input_tensor.shape[0]}, group_rank={group_rank}, "
            f"output_splits={splits!r}"
        )

    class _DryRunVariableAllGather(torch.autograd.Function):
        """Mirror the real destination allocations without peer communication."""

        @staticmethod
        def forward(ctx, tensor):  # pylint: disable=arguments-differ
            """Allocate all receive slots, including the local slot, before concatenation."""
            tensor = tensor.contiguous()
            feature_shape = tuple(tensor.shape[1:])
            ctx.output_splits = splits
            ctx.group_rank = group_rank
            if tensor.device.type == "npu":
                gathered = [tensor.new_zeros((rows, *feature_shape)) for rows in splits]
                gathered[group_rank].copy_(tensor)
            else:
                # The real non-NPU path gathers equal-size padded destinations.
                max_rows = max(splits)
                if max_rows == 0:
                    gathered = [tensor.new_empty((0, *feature_shape)) for _ in splits]
                else:
                    padded = tensor.new_zeros((max_rows, *feature_shape))
                    padded[:tensor.shape[0]].copy_(tensor)
                    padded_outputs = [torch.zeros_like(padded) for _ in splits]
                    padded_outputs[group_rank].copy_(padded)
                    gathered = [output[:rows].contiguous()
                                for output, rows in zip(padded_outputs, splits)]
            return torch.cat(gathered, dim=0)

        @staticmethod
        def backward(ctx, grad_output):
            """Materialize the local gradient destination as real uneven reduce-scatter does."""
            output_rows = ctx.output_splits[ctx.group_rank]
            output = grad_output.new_empty((output_rows, *grad_output.shape[1:]))
            if sum(ctx.output_splits) == 0:
                return output
            grad_output = grad_output.contiguous()
            if grad_output.device.type != "npu":
                # Real non-NPU backward also allocates the all-reduce input clone.
                grad_output = grad_output.clone()
            start = sum(ctx.output_splits[:ctx.group_rank])
            output.copy_(grad_output.narrow(0, start, output_rows))
            return output

    return _DryRunVariableAllGather.apply(input_tensor)


def _dry_run_transport_staging_elements(runtime, plan, context, local, chunk_bytes):
    """Compute the real TP staging size from non-source targets."""
    # Keep the level-1 patch module importable without torch.
    from hyper_parallel.distributed.encoder_parallel.planning import build_segments  # pylint: disable=C0415

    config = runtime.config
    chunk_elements = max(1, chunk_bytes // local.element_size())
    patch_elements = local[0].numel()
    max_elements = 0
    for target in range(1, context.tp_world_size):
        parent_rank = context.cp_rank * context.tp_world_size + target
        bucket, cp_rank = divmod(parent_rank, config.encoder_cp_size)
        segments = build_segments(
            plan.buckets[bucket], cp_rank, config.encoder_cp_size, packed=config.packed_attention)
        max_elements = max(max_elements, sum(segment.local_padded_length for segment in segments) * patch_elements)
    return min(chunk_elements, max_elements)


def _dry_run_transport_patches(self, batch, plan, dtype, broadcaster):
    """Pack local CPU patches while preserving the real TP staging allocation."""
    if batch is None:
        raise ValueError(
            "dry-run encoder transport requires a local batch on every rank; "
            "the data pipeline must read the batch on this rank"
        )
    # Keep the level-1 patch module importable without torch.
    import torch  # pylint: disable=C0415

    bridge = self.runtime.bridge
    local_count = sum(segment.local_padded_length for segment in plan.local_segments)
    local = torch.empty((local_count, *bridge.empty_payload_shape),
                        dtype=dtype, device=broadcaster.device)
    staging_elements = _dry_run_transport_staging_elements(
        self.runtime, plan, broadcaster.parallel_context, local, self.chunk_bytes)
    # Reserve the same bounded device staging buffer as the true TP transport,
    # even though the fake backend never needs to broadcast it.
    staging = torch.empty(staging_elements, dtype=dtype, device=broadcaster.device)
    local.copy_(bridge.pack_payload(batch, plan.local_segments))
    del staging
    return local


def _dry_run_projector_call_count(self, buckets, device):
    """Approximate the global maximum with this decoder parent group's buckets."""
    del device
    if self.config.projector_mode != "leader":
        return 1
    return max(1, max((len(bucket) for bucket in buckets), default=0))


class _Patcher:
    """Record and restore attribute replacements, including imported aliases."""

    def __init__(self) -> None:
        self._saved: list[tuple[object, str, object]] = []
        self._replacements: list[tuple[object, object]] = []

    def patch(self, obj: object, name: str, value: object, *, aliases: bool = False) -> object:
        """Replace ``obj.name`` and optionally every loaded hyper_parallel alias."""
        original = getattr(obj, name)
        self._set(obj, name, value)
        self._replacements.append((value, original))
        if aliases:
            for module in list(sys.modules.values()):
                module_name = getattr(module, "__name__", "")
                if not isinstance(module_name, str):
                    continue
                if not (module_name == "hyper_parallel" or module_name.startswith("hyper_parallel.")):
                    continue
                if module is obj:
                    continue
                for attr, candidate in list(vars(module).items()):
                    if candidate is original:
                        self._set(module, attr, value)
        return original

    def _set(self, obj: object, name: str, value: object) -> None:
        self._saved.append((obj, name, getattr(obj, name, _MISSING)))
        setattr(obj, name, value)

    def restore(self) -> None:
        """Restore every replaced attribute in reverse order.

        Modules imported while the patches were active can bind a patched
        function into their namespace after ``patch(aliases=True)`` scanned the
        already-loaded modules. After rolling back recorded attributes, scan
        the hyper_parallel modules again and restore any attribute still
        pointing at a patched function.
        """
        while self._saved:
            obj, name, original = self._saved.pop()
            if original is _MISSING:
                delattr(obj, name)
            else:
                setattr(obj, name, original)
        replacements = {
            id(value): original
            for value, original in self._replacements
            if value is not original
        }
        if not replacements:
            return
        for module in list(sys.modules.values()):
            module_name = getattr(module, "__name__", "")
            if not isinstance(module_name, str) or module_name == __name__:
                # Skip this module: its own helper definitions are the patched
                # values, not late-imported aliases.
                continue
            if not (module_name == "hyper_parallel" or module_name.startswith("hyper_parallel.")):
                continue
            for attr, candidate in list(vars(module).items()):
                original = replacements.get(id(candidate))
                if original is not None and candidate is not original:
                    setattr(module, attr, original)


def _install(patcher: _Patcher) -> None:
    """Queue every level-1 simulation-only patch on ``patcher``.

    Patch only helpers whose value cannot be derived without peers.

    Args:
        patcher: Patch stack collecting replacements for the ``with`` scope.
    """
    # Imported lazily so importing this module stays torch-free.
    from hyper_parallel.components.modules.attention.linear_attention_utils import (  # pylint: disable=C0415
        cp_convolution,
    )
    from hyper_parallel.core.distributed_checkpoint import utils as dcp_utils  # pylint: disable=C0415
    from hyper_parallel.core.utils import clip_grad, communication  # pylint: disable=C0415
    from hyper_parallel.data.offline import build_dataset  # pylint: disable=C0415
    from hyper_parallel.data.parallel import dataloader_parallel  # pylint: disable=C0415
    from hyper_parallel.data.tools import io  # pylint: disable=C0415
    from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime  # pylint: disable=C0415
    from hyper_parallel.distributed.encoder_parallel.transport import (  # pylint: disable=C0415
        EncoderParallelBatchTransport,
    )
    from hyper_parallel.distributed.expert_parallel import collectives, ep_context, experts  # pylint: disable=C0415

    # Patch the halo call site, leaving other variable-split collectives untouched.
    patcher.patch(
        cp_convolution,
        "differentiable_all_to_all_single",
        _make_dry_run_halo_exchange(
            cp_convolution.differentiable_all_to_all_single, cp_convolution.dist.get_backend),
    )
    # The public eager collective also backs the synchronous autograd wrapper.
    # Functional async collectives bypass it, so handle their inverse separately.
    patcher.patch(
        communication.dist, "all_to_all_single",
        _make_dry_run_eager_all_to_all(
            communication.dist.all_to_all_single, communication.dist, communication._is_tracing_or_compiling),
        aliases=True,
    )
    patcher.patch(
        communication, "differentiable_all_to_all_single_async",
        _make_dry_run_differentiable_all_to_all(
            communication.differentiable_all_to_all_single_async,
            communication.dist, communication._is_tracing_or_compiling),
        aliases=True,
    )
    patcher.patch(
        build_dataset, "_discover_indexed_paths", _dry_run_discover_indexed_paths, aliases=True)
    patcher.patch(
        dataloader_parallel,
        "create_dataloader_parallel_context",
        _make_dry_run_create_dataloader_context(dataloader_parallel.create_dataloader_parallel_context),
        aliases=True,
    )
    patcher.patch(io, "_is_index_cache_owner", _dry_run_is_index_cache_owner)
    # Fake all-gather repeats one local shard for every peer, so it cannot establish global coverage.
    patcher.patch(clip_grad, "build_norm_shard_plan", _dry_run_build_norm_shard_plan, aliases=True)
    patcher.patch(clip_grad, "_check_dense_grad_presence", _dry_run_check_dense_grad_presence)
    patcher.patch(dcp_utils, "all_gather_object", _dry_run_all_gather_object, aliases=True)
    patcher.patch(collectives, "ep_exchange_counts", _dry_run_ep_exchange_counts, aliases=True)
    patcher.patch(collectives, "ep_all_to_all", _make_dry_run_all_to_all(), aliases=True)
    patcher.patch(collectives, "ep_all_to_all_async", _make_dry_run_all_to_all(), aliases=True)
    patcher.patch(ep_context.EPContext, "_local_expert_ids", _dry_run_ep_local_expert_ids)
    patcher.patch(experts, "_local_expert_indices", _dry_run_local_expert_indices, aliases=True)
    patcher.patch(
        communication,
        "differentiable_variable_all_gather",
        _dry_run_variable_all_gather,
        aliases=True,
    )
    patcher.patch(
        EncoderParallelBatchTransport, "_transport_patches", _dry_run_transport_patches)
    patcher.patch(
        EncoderParallelRuntime, "_projector_call_count", _dry_run_projector_call_count)


@contextmanager
def dry_run_patches() -> Iterator[None]:
    """Install the dry-run replacements for the lifetime of one training run.

    Yields:
        None. The patches are active only inside the ``with`` block.
    """
    patcher = _Patcher()
    try:
        _install(patcher)
        yield
    finally:
        patcher.restore()


__all__ = ["dry_run_patches"]
