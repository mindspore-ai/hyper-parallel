# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Checkpoint replica consistency, shard geometry and cross-rank verification."""

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
from math import prod
from pathlib import Path
import pickle
from typing import Any, Optional, Union

import torch
import torch.distributed as dist

from hyper_parallel.core.distributed_checkpoint import shared_storage_comm
from hyper_parallel.core.distributed_checkpoint.metadata import (
    TensorStorageMetadata,
)
from hyper_parallel.core.distributed_checkpoint.planner import SavePlanner, WriteItem, WriteItemType
from hyper_parallel.core.distributed_checkpoint.utils import all_gather_object


@dataclass
class ConsistencyReport:
    """Per-save items and digests, exchanged independently of cached save plans."""

    entries: list[tuple[WriteItem, str]] = field(default_factory=list)
    error: Optional[str] = None
    rank: Optional[int] = None


def build_consistency_report(items: list[WriteItem], get_data: Callable, rank: int) -> ConsistencyReport:
    """Hash current payloads without skipping the exchange on failure."""
    entries = []
    active_item = None
    try:
        for item in items:
            active_item = item
            data = get_data(item)
            if item.type is WriteItemType.TENSOR:
                data = data.contiguous().reshape(-1).view(torch.uint8).numpy()
            elif not isinstance(data, bytes):
                data = pickle.dumps(data)
            entries.append((item, hashlib.sha256(data).hexdigest()))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # All ranks must reach the exchange even when one local tensor cannot be read.
        location = (f"fqn={active_item.index.fqn}, type={active_item.type.value}, "
                    f"offsets={active_item.index.offset}"
                    if active_item is not None else "checkpoint payload")
        return ConsistencyReport(error=f"{location}: {type(exc).__name__}: {exc}", rank=rank)
    return ConsistencyReport(entries=entries, rank=rank)


def _describe_chunk(offsets: tuple, sizes: tuple, chunk_ranks: Optional[dict]) -> str:
    ranks = (chunk_ranks or {}).get((tuple(offsets), tuple(sizes)))
    owner = f"ranks={tuple(sorted(ranks))}" if ranks is not None else ""
    return f"offsets={tuple(offsets)}, sizes={tuple(sizes)}， {owner}"


def _validate_chunk_bounds(fqn: str, shape: tuple, chunks: list, chunk_ranks: Optional[dict]) -> None:
    """Check dimensionality, nonnegative coordinates and global bounds."""
    if any(size < 0 for size in shape):
        raise ValueError(f"Checkpoint global shape is invalid: {fqn}, type=tensor, global_shape={shape}")
    for chunk in chunks:
        description = _describe_chunk(chunk.offsets, chunk.sizes, chunk_ranks)
        if len(chunk.offsets) != len(shape) or len(chunk.sizes) != len(shape):
            raise ValueError(f"Checkpoint chunk dimensionality mismatch: {fqn}, type=tensor, "
                             f"global_shape={shape}, {description}")
        if any(size < 0 for size in chunk.sizes) or any(offset < 0 for offset in chunk.offsets):
            raise ValueError(f"Checkpoint chunk has negative offsets or sizes: {fqn}, "
                             f"type=tensor, global_shape={shape}, {description}")
        if prod(chunk.sizes) and any(offset + size > limit
                                    for offset, size, limit in zip(chunk.offsets, chunk.sizes, shape)):
            raise ValueError(f"Checkpoint chunk is out of bounds: {fqn}, type=tensor, "
                             f"global_shape={shape}, {description}")


def _validate_chunk_overlap(fqn: str, shape: tuple, boxes: set, chunk_ranks: Optional[dict]) -> None:
    """Reject intersecting nonempty boxes after removing exact replicas."""
    active = []
    for offsets, sizes in sorted(boxes):
        if offsets:
            active = [(left, extent) for left, extent in active if left[0] + extent[0] > offsets[0]]
        for left, extent in active:
            if all(max(a, b) < min(a + x, b + y) for a, x, b, y in zip(left, extent, offsets, sizes)):
                raise ValueError(f"Checkpoint chunks overlap: {fqn}, type=tensor, global_shape={shape}, "
                                 f"first=({_describe_chunk(left, extent, chunk_ranks)}), "
                                 f"second=({_describe_chunk(offsets, sizes, chunk_ranks)})")
        active.append((offsets, sizes))


def _validate_chunk_coverage(fqn: str, shape: tuple, boxes: set) -> None:
    """Check full volume once bounds and absence of overlap have been established."""
    volume = sum(prod(sizes) for _, sizes in boxes)
    if volume != prod(shape):
        raise ValueError(f"Checkpoint chunk coverage incomplete: {fqn}, type=tensor, global_shape={shape}, "
                         f"covered_elements={volume}, expected_elements={prod(shape)}, "
                         f"missing_elements={prod(shape) - volume}, unique_chunks={len(boxes)}")


def _validate_tensor_chunks(fqn: str, shape: tuple, chunks: list,
                           *, require_complete: bool = True, chunk_ranks: Optional[dict] = None) -> None:
    """Validate bounds, overlap and optionally complete N-D tensor coverage."""
    _validate_chunk_bounds(fqn, shape, chunks, chunk_ranks)
    boxes = {(tuple(chunk.offsets), tuple(chunk.sizes)) for chunk in chunks if prod(chunk.sizes)}
    _validate_chunk_overlap(fqn, shape, boxes, chunk_ranks)
    if require_complete:
        _validate_chunk_coverage(fqn, shape, boxes)


_RankedEntries = list[tuple[int, WriteItem, str]]


def _validate_report_errors(reports: list[ConsistencyReport]) -> None:
    """Surface local read/hash failures before inspecting any payload metadata."""
    for index, report in enumerate(reports):
        if report.error:
            rank = report.rank if report.rank is not None else index
            raise ValueError(f"Checkpoint consistency check failed on rank {rank}: {report.error}")


def _group_report_entries(reports: list[ConsistencyReport]) -> dict[str, _RankedEntries]:
    grouped = {}
    for index, report in enumerate(reports):
        rank = report.rank if report.rank is not None else index
        for item, checksum in report.entries:
            grouped.setdefault(item.index.fqn, []).append((rank, item, checksum))
    return grouped


def _validate_item_types(fqn: str, entries: _RankedEntries) -> None:
    """Require one payload kind for a shared checkpoint FQN."""
    reference_rank, first, _ = entries[0]
    for rank, item, _ in entries:
        if item.type != first.type:
            raise ValueError(f"Checkpoint item types differ across ranks: {fqn}, "
                             f"reference_rank={reference_rank}, rank={rank}, "
                             f"expected_type={first.type.value}, actual_type={item.type.value}")


def _validate_tensor_metadata(fqn: str, entries: _RankedEntries) -> None:
    """Require consistent global shapes and tensor properties across ranks."""
    reference_rank, first, _ = entries[0]
    properties, shape = first.tensor_data["properties"], tuple(first.tensor_data["size"])
    for rank, item, _ in entries[1:]:
        data = item.tensor_data
        if (properties, shape) != (data["properties"], tuple(data["size"])):
            raise ValueError(f"Checkpoint global tensor metadata differs across ranks: {fqn}, "
                             f"type=tensor, reference_rank={reference_rank}, rank={rank}, "
                             f"expected_shape={shape}, actual_shape={tuple(data['size'])}, "
                             f"expected_properties={properties}, actual_properties={data['properties']}")


def _group_replicas(entries: _RankedEntries) -> dict[Any, _RankedEntries]:
    grouped = {}
    for rank, item, checksum in entries:
        grouped.setdefault(item.index, []).append((rank, item, checksum))
    return grouped


def _validate_replica_layouts(fqn: str, replicas: dict[Any, _RankedEntries], *, require_complete: bool) -> None:
    """Check that copies of the same shard describe the same local layout."""
    for entries in replicas.values():
        reference_rank, first, _ = entries[0]
        # Other replicated mesh axes can contribute additional full sets of HSDP copies.
        copies = (first.tensor_data or {}).get("hsdp_state_copies", 1)
        if require_complete and copies > 1 and first.tensor_storage_size() and len(entries) % copies:
            raise ValueError(f"Checkpoint replica count mismatch: {fqn}, offset={first.index.offset}, "
                             f"expected a multiple of {copies}, got {len(entries)}")
        for rank, item, _ in entries[1:]:
            if first.tensor_data != item.tensor_data:
                raise ValueError(f"Checkpoint replica layouts differ: {fqn}, offset={item.index.offset}, "
                                 f"type={item.type.value}, reference_rank={reference_rank}, rank={rank}, "
                                 f"expected_metadata={first.tensor_data}, actual_metadata={item.tensor_data}")


def _validate_replica_contents(fqn: str, replicas: dict[Any, _RankedEntries]) -> None:
    """Compare per-shard digests for every payload type."""
    for entries in replicas.values():
        reference_rank, _, expected_checksum = entries[0]
        for rank, item, checksum in entries:
            if checksum is None:
                raise ValueError(f"Checkpoint payload checksum is missing: {fqn}, "
                                 f"type={item.type.value}, rank={rank}, offsets={item.index.offset}")
            if expected_checksum != checksum:
                raise ValueError(f"Checkpoint replica contents differ: {fqn}, offset={item.index.offset}, "
                                 f"type={item.type.value}, reference_rank={reference_rank}, rank={rank}, "
                                 f"expected_sha256={expected_checksum}, actual_sha256={checksum}")


def _tensor_chunk_origins(entries: _RankedEntries) -> dict:
    origins = {}
    for rank, item, _ in entries:
        chunk = item.tensor_data["chunk"]
        origins.setdefault((tuple(chunk.offsets), tuple(chunk.sizes)), set()).add(rank)
    return origins


def validate_consistency_reports(reports: list[ConsistencyReport], *, require_complete: bool = True) -> None:
    """Run each independent payload consistency check on rank zero."""
    _validate_report_errors(reports)
    for fqn, entries in _group_report_entries(reports).items():
        _validate_item_types(fqn, entries)
        if entries[0][1].type is WriteItemType.TENSOR:
            _validate_tensor_metadata(fqn, entries)
        replicas = _group_replicas(entries)
        _validate_replica_layouts(fqn, replicas, require_complete=require_complete)
        _validate_replica_contents(fqn, replicas)
        if entries[0][1].type is WriteItemType.TENSOR:
            _validate_tensor_chunks(
                fqn,
                tuple(entries[0][1].tensor_data["size"]),
                chunks=[item.tensor_data["chunk"] for _, item, _ in entries],
                require_complete=require_complete,
                chunk_ranks=_tensor_chunk_origins(entries)
            )


def validate_checkpoint_metadata(metadata: Any, *, require_complete: bool = True) -> None:
    """Check persisted tensor layouts independently of any model or optimizer module."""
    for fqn, entry in metadata.state_dict_metadata.items():
        if isinstance(entry, TensorStorageMetadata):
            _validate_tensor_chunks(
                fqn,
                tuple(entry.size),
                chunks=entry.chunks,
                require_complete=require_complete
            )


def _check_save_consistency(
    planner: SavePlanner,
    *,
    checkpoint_id: Optional[Union[Path, str]],
    rank: int,
    world_size: int,
    use_collectives: bool,
    use_storage_comm: bool,
) -> None:
    """Check fresh local reports on rank zero; raise the same failure on every rank."""
    is_coordinator = rank == 0
    report = planner.build_consistency_report()
    reports = shared_storage_comm.gather_all_results_from_storage(checkpoint_id,
                                              is_coordinator,
                                              world_size,
                                              report,
                                              shared_storage_comm.FileType.CONSISTENCY,
                                              rank) if use_storage_comm \
        else all_gather_object(report, world_size, use_collectives)
    decision = None
    if is_coordinator or not use_collectives:
        try:
            validate_consistency_reports(reports, require_complete=use_collectives or world_size == 1)
            decision = {"error": None}
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Publish the same failure so peers never continue or wait for an absent decision.
            decision = {"error": f"{type(exc).__name__}: {exc}"}
    if use_storage_comm:
        decision = shared_storage_comm.exchange_consistency_result(checkpoint_id, is_coordinator, decision)
    elif use_collectives and world_size > 1:
        decisions = [decision]
        dist.broadcast_object_list(decisions, src=0)
        decision = decisions[0]
    if decision["error"]:
        raise ValueError(f"Checkpoint consistency check failed: {decision['error']}")
