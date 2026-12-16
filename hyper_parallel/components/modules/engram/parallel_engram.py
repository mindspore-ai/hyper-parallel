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
"""Engram sequence alignment, Host row staging and sparse gradient synchronization."""
from __future__ import annotations

from typing import Any
import torch
import torch.distributed as dist
from torch import _assert_async
from hyper_parallel.distributed.parallel_tracing import parallel_region
from hyper_parallel.distributed.vocab_parallel import vocab_lookup
from hyper_parallel.distributed.vocab_parallel.validation import communication_device, stage_reduce_scalar

from .ngram_hash_mapping import NgramHashMapping


def local_token_mask(token_mask: torch.Tensor | None, hidden_states: torch.Tensor,
                     *, tp_rank: int, tp_size: int) -> torch.Tensor | None:
    """Match a CP-local token mask to the current TP/SP hidden interval.

    Args:
        token_mask: CP-local mask replicated before the embedding boundary.
        hidden_states: Current TP-local hidden tensor.
        tp_rank: Local TP rank.
        tp_size: Number of TP ranks.

    Returns:
        Mask aligned to the hidden sequence, or ``None``.
    """
    if token_mask is None or token_mask.shape[1] == hidden_states.shape[1]:
        return token_mask
    local_length = hidden_states.shape[1]
    if token_mask.shape[1] != local_length * tp_size:
        raise ValueError("Engram token mask is incompatible with TP/SP hidden")
    return token_mask[:, tp_rank * local_length:(tp_rank + 1) * local_length]


def _all_gather_sequence(value: torch.Tensor, group: Any, group_size: int) -> torch.Tensor:
    """Gather equal-size sequence chunks and concatenate along dimension one."""
    gathered = [torch.empty_like(value) for _ in range(group_size)]
    dist.all_gather(gathered, value.contiguous(), group=group)
    return torch.cat(gathered, dim=1)


def aligned_hash_ids(
    hash_mapping: NgramHashMapping,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    segment_starts: torch.Tensor | None,
    token_mask: torch.Tensor | None = None,
    *,
    cp_group: Any = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> torch.Tensor:
    """Hash the local sequence plus the left halo required by n-grams."""
    cp_local_ids = input_ids
    if cp_size > 1:
        input_ids = _all_gather_sequence(input_ids, cp_group, cp_size)
        if segment_starts is not None:
            segment_starts = _all_gather_sequence(segment_starts, cp_group, cp_size)
        if token_mask is not None:
            token_mask = _all_gather_sequence(token_mask, cp_group, cp_size)
    local_sequence = hidden_states.shape[1]
    cp_sequence = cp_local_ids.shape[1]
    if cp_sequence == local_sequence:
        local_tp_rank = 0
    elif cp_sequence % local_sequence == 0 and cp_sequence // local_sequence == tp_size:
        local_tp_rank = tp_rank
    else:
        raise ValueError(
            "Engram input_ids length is incompatible with the local hidden sequence: "
            f"ids={cp_sequence}, hidden={local_sequence}, tp_size={tp_size}"
        )
    start = cp_rank * cp_sequence + local_tp_rank * local_sequence
    end = start + local_sequence
    context_start = max(0, start - hash_mapping.max_ngram_size + 1)
    ids_window = input_ids[:, context_start:end]
    starts_window = None if segment_starts is None else segment_starts[:, context_start:end]
    mask_window = None if token_mask is None else token_mask[:, context_start:end]
    hashes = hash_mapping(ids_window, starts_window, mask_window)
    target_offset = start - context_start
    return hashes[:, target_offset:target_offset + local_sequence]


class HostRowsFn(torch.autograd.Function):
    """Fetch CPU rows and accumulate their backward values as sparse chunks."""

    @staticmethod

    def forward(ctx: Any, weight: torch.Tensor, local_ids: torch.Tensor, table: Any) -> torch.Tensor:
        """Gather touched CPU rows and retain their local IDs for backward.

        Args:
            ctx: Autograd context for the row lookup.
            weight: CPU owner-local table parameter.
            local_ids: Owner-local row IDs.
            table: Owner-local Host Engram table.
        """
        ctx.table = table
        ctx.save_for_backward(local_ids)
        return weight.index_select(0, local_ids)

    @staticmethod

    def backward(ctx: Any, grad_rows: torch.Tensor) -> tuple[None, None, None]:
        """Append touched row gradients without constructing a dense weight grad.

        Args:
            ctx: Autograd context for the row lookup.
            grad_rows: Gradient values for requested rows.
        """
        (local_ids,) = ctx.saved_tensors
        rows = (local_ids, grad_rows.float().contiguous())
        if ctx.table.graph_rows is None:
            ctx.table.append_rows(*rows)
        else:
            ctx.table.graph_rows.gradients.append(rows)
        return None, None, None


def host_lookup(table: Any, global_ids: torch.Tensor) -> torch.Tensor:
    """Deduplicate requests, route by VP owner, and restore input order.

    Args:
        table: Owner-local Host Engram table.
        global_ids: Global Engram row IDs to look up.
    """
    partition = table.partition
    if partition is None:
        raise RuntimeError("Host Engram table is not bound")
    if table.weight.device.type != "cpu" or table.weight.dtype != torch.float32:
        raise RuntimeError("Host Engram weight must remain CPU FP32")
    flat_ids = global_ids.reshape(-1).long()
    unique_ids, inverse = torch.unique(flat_ids, sorted=True, return_inverse=True)
    capture = table.graph_rows

    def lookup_owner_rows(local_ids: torch.Tensor) -> torch.Tensor:
        owner_values = HostRowsFn.apply(table.weight, local_ids.to("cpu"), table)
        transfer_values = owner_values.to(table.lookup_compute_dtype)
        value_bytes = transfer_values.numel() * transfer_values.element_size()
        if capture is None:
            table.host_to_device_bytes += value_bytes
        if partition.vp_size > 1:
            table.forward_a2a_bytes += unique_ids.numel() * unique_ids.element_size() + value_bytes
        return transfer_values.to(global_ids.device)

    if capture is not None:
        # VP=1: keep the stage-wide bounds check in the graph without reading
        # a data-dependent scalar in Python during tracing.
        invalid = ((flat_ids < 0) | (flat_ids >= partition.logical_rows)).any().int()
        invalid = stage_reduce_scalar(invalid, partition.mesh_context, dist.ReduceOp.MAX, functional=True)
        _assert_async(invalid.cpu() == 0, "Host Engram row outside the logical table")
        with parallel_region("host_lookup", (capture.name, len(capture.lookups))):
            unique_values = lookup_owner_rows(unique_ids)
        capture.lookups.append((flat_ids.numel(), unique_ids.numel()))
    else:
        table.lookup_requests += flat_ids.numel()
        table.lookup_unique_ids += unique_ids.numel()
        unique_values = vocab_lookup(unique_ids, lookup_owner_rows, partition=partition, sorted_ids=True)
    return unique_values.index_select(0, inverse).reshape(*global_ids.shape, table.width)


def gather_sparse_along_axis(coo_cpu: torch.Tensor, axis_mesh: Any, width: int) -> torch.Tensor:
    """Gather variable COO rows and coalesce them without a dense table grad.

    Args:
        coo_cpu: Owner-local sparse COO gradient on CPU.
        axis_mesh: Mesh axis used to synchronize sparse rows.
        width: Number of values in each table row.
    """
    if axis_mesh is None or axis_mesh.size() == 1:
        return coo_cpu
    group = axis_mesh.get_group()
    device = communication_device(axis_mesh)
    coo_cpu = coo_cpu.coalesce()
    nnz = coo_cpu._nnz()  # pylint: disable=protected-access
    local_count = torch.tensor([nnz], dtype=torch.long, device=device)
    count_parts = [torch.empty_like(local_count) for _ in range(axis_mesh.size())]
    dist.all_gather(count_parts, local_count, group=group)
    counts = [int(part.item()) for part in count_parts]
    max_count = max(counts)
    if max_count == 0:
        return coo_cpu
    ids = torch.zeros(max_count, dtype=torch.long, device=device)
    values = torch.zeros((max_count, width), dtype=torch.float32, device=device)
    if nnz:
        ids[:nnz] = coo_cpu.indices()[0].to(device)
        values[:nnz] = coo_cpu.values().to(device)
    id_parts = [torch.empty_like(ids) for _ in counts]
    value_parts = [torch.empty_like(values) for _ in counts]
    dist.all_gather(id_parts, ids, group=group)
    dist.all_gather(value_parts, values, group=group)
    gathered_ids = torch.cat([part[:count].cpu() for part, count in zip(id_parts, counts)])
    gathered_values = torch.cat([part[:count].cpu() for part, count in zip(value_parts, counts)])
    return torch.sparse_coo_tensor(
        gathered_ids.unsqueeze(0), gathered_values, coo_cpu.shape,
    ).coalesce()


def sparse_sum_same_vp(coo_cpu: torch.Tensor, mesh_context: Any, width: int) -> torch.Tensor:
    """Sum row contributions over every existing same-owner replica axis.

    Args:
        coo_cpu: Owner-local sparse COO gradient on CPU.
        mesh_context: Parallel mesh and loss-domain configuration.
        width: Number of values in each table row.
    """
    if mesh_context is None or mesh_context.device_mesh is None:
        return coo_cpu
    vocab = mesh_context.fsdp_vocab_mesh
    if vocab is None:
        for name in ("dp", "cp", "tp"):
            if name in (mesh_context.device_mesh.mesh_dim_names or ()):
                coo_cpu = gather_sparse_along_axis(coo_cpu, mesh_context.device_mesh[name], width)
    else:
        for name in ("vdp_shard", "vdp_replicate"):
            if name in (vocab.mesh_dim_names or ()):
                coo_cpu = gather_sparse_along_axis(coo_cpu, vocab[name], width)
    return coo_cpu
