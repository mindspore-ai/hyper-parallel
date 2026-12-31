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
"""Plan image computation independently of the final decoder sample owners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import count
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from hyper_parallel.core.utils.communication import differentiable_all_to_all_single
from hyper_parallel.data.distributed.schema import SampleKey
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderWorkItem
from hyper_parallel.distributed.encoder_parallel.planning import assign_lpt


@dataclass(frozen=True)
class VisionBalanceConfig:
    """Enable per-microbatch image routing for an external step source.

    Args:
        spatial_merge_size: Number of spatial patches per merged side.
        min_balance_gain: Required relative reduction of peak vision work.
        cost_fn: Optional deterministic CPU cost per (T, H, W) grid. Defaults
            to the sum of squared spatial attention lengths across frames.
    """

    spatial_merge_size: int = 2
    min_balance_gain: float = 0.0
    cost_fn: Callable[[int, int, int], float] | None = None

    def __post_init__(self) -> None:
        """Validate image geometry and policy options before iteration."""
        merge = self.spatial_merge_size
        if not isinstance(merge, int) or isinstance(merge, bool) or merge < 1:
            raise ValueError("spatial_merge_size must be a positive integer.")
        gain = self.min_balance_gain
        if not isinstance(gain, (int, float)) or isinstance(gain, bool) or not 0 <= gain < 1:
            raise ValueError("Vision min_balance_gain must be in [0, 1).")
        if self.cost_fn is not None and not callable(self.cost_fn):
            raise ValueError("Vision cost_fn must be callable.")


@dataclass(frozen=True)
class VisionRoute:
    """Return packed, merged ViT rows to the final LLM owners in sample order."""

    ranks: tuple[int, ...]
    rank: int
    send_rows: tuple[int, ...]
    recv_rows: tuple[int, ...]
    image_rows: tuple[int, ...]
    restore_order: tuple[int, ...]
    needs_exchange: bool

    def restore(self, features: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
        """Restore one merged output or intermediate feature tensor with autograd.

        Args:
            features: Rows in local encoder order. Empty ranks must participate
                with a connected [0, hidden] tensor when training the encoder.
            group: Training group in loader rank order. Defaults to WORLD.
        """
        if features.ndim < 2 or features.size(0) != sum(self.send_rows):
            raise ValueError(f"Expected {sum(self.send_rows)} merged vision rows, got {tuple(features.shape)}.")
        if not self.needs_exchange:
            return features
        if group is None:
            group = dist.group.WORLD
        if tuple(dist.get_process_group_ranks(group)) != self.ranks or dist.get_rank(group) != self.rank:
            raise ValueError("Vision restore requires the training group in loader.group_ranks order.")
        received = differentiable_all_to_all_single(
            features.contiguous(), input_splits=list(self.send_rows), output_splits=list(self.recv_rows), group=group,
        )
        if self.restore_order == tuple(range(len(self.restore_order))):
            return received
        chunks = received.split(self.image_rows, dim=0)
        return torch.cat([chunks[index] for index in self.restore_order], dim=0)


class VisionBatch(NamedTuple):
    """Raw patches in compute order and the inverse route for one microbatch."""

    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    route: VisionRoute


class VisionStep(NamedTuple):
    """Collated decoder batch and one independently routed vision batch per bin."""

    batch: Any
    vision: tuple[VisionBatch, ...]


def _validate_image_tensors(pixels: Any, grid: Any) -> None:
    """Check the flattened patches and integer grid descriptors on the host."""
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 2 or pixels.device.type != "cpu":
        raise ValueError("pixel_values must be a CPU tensor of shape [patches, width].")
    if (not isinstance(grid, torch.Tensor) or grid.ndim != 2 or grid.size(1) != 3
            or grid.device.type != "cpu" or grid.dtype not in (torch.int32, torch.int64)):
        raise ValueError("image_grid_thw must be an integer CPU tensor of shape [images, 3].")


def split_images(payloads: dict[SampleKey, Any], config: VisionBalanceConfig) -> dict[SampleKey, tuple[int, int, int]]:
    """Separate raw patches from copied decoder records without mutating source samples.

    Args:
        payloads: Private per-step cache, keyed by external sample occurrence.
        config: Geometry of the vision merger.

    Returns:
        CPU grid descriptors keyed by occurrence and one-based image index.
        External decoder keys always have sequence_index zero.
    """
    grids = {}
    merge = config.spatial_merge_size
    for key, sample in list(payloads.items()):
        if not isinstance(sample, Mapping):
            raise ValueError("Vision balancing requires mapping samples.")
        pixels, grid = sample.get("pixel_values"), sample.get("image_grid_thw")
        if pixels is None and grid is None:
            continue
        _validate_image_tensors(pixels, grid)
        decoder = dict(sample)
        del decoder["pixel_values"]
        payloads[key] = decoder
        offset = 0
        for index, (frames, height, width) in enumerate(grid.tolist(), start=1):
            if min(frames, height, width) < 1 or height % merge or width % merge:
                raise ValueError("Positive image dimensions must align to the spatial merge size.")
            stop = offset + frames * height * width
            image_key = replace(key, sequence_index=index)
            grids[image_key] = (frames, height, width)
            payloads[image_key] = pixels[offset:stop]
            offset = stop
        if offset != pixels.size(0):
            raise ValueError("Image grids must account for every pixel_values row.")
    return grids


@dataclass(frozen=True)
class VisionPlan:
    """One synchronized round. Each bucket is ordered by destination then occurrence."""

    buckets: tuple[tuple[EncoderWorkItem, ...], ...]
    before: float
    after: float
    moved: int

    def local_batch(self, payloads: Mapping[SampleKey, Any], rank: int, ranks: tuple[int, ...]) -> VisionBatch:
        """Build local encoder inputs and the variable-size inverse exchange.

        Args:
            payloads: Local and remotely received raw records.
            rank: Local rank index in the balancing group.
            ranks: Global ranks in transport order.
        """
        local = self.buckets[rank]
        send = [0] * len(ranks)
        recv = [0] * len(ranks)
        for item in local:
            send[item.batch_index] += item.output_rows
        incoming = []
        for source, bucket in enumerate(self.buckets):
            for item in bucket:
                if item.batch_index == rank:
                    recv[source] += item.output_rows
                    incoming.append(item)
        order = sorted(range(len(incoming)), key=lambda i: incoming[i].item_id)
        route = VisionRoute(ranks, rank, tuple(send), tuple(recv), tuple(item.output_rows for item in incoming),
                            tuple(order), self.moved > 0)
        if not local:
            return VisionBatch(None, None, route)
        pixels = torch.cat([payloads[item.metadata["key"]] for item in local])
        grids = torch.tensor([item.metadata["grid"] for item in local], dtype=torch.long)
        return VisionBatch(pixels, grids, route)


def _reference_items(
        owners: Sequence[Sequence[SampleKey]],
        grids: Mapping[SampleKey, tuple[int, int, int]],
        config: VisionBalanceConfig,
) -> tuple[tuple[tuple[EncoderWorkItem, ...], ...], dict[int, float]]:
    """Number images in final decoder order and compute their independent weights."""
    reference = [[] for _ in owners]
    costs = {}
    for owner, keys in enumerate(owners):
        start = 0
        for key in keys:
            for index in count(1):
                image_key = replace(key, sequence_index=index)
                if image_key not in grids:
                    break
                frames, height, width = grids[image_key]
                patches = frames * height * width
                rows = patches // config.spatial_merge_size ** 2
                item_id = len(costs)
                costs[item_id] = (config.cost_fn(frames, height, width) if config.cost_fn is not None
                                  else frames * (height * width) ** 2)
                reference[owner].append(EncoderWorkItem(
                    item_id=item_id, batch_index=owner, sequence_length=patches, output_rows=rows,
                    decoder_token_start=start, decoder_token_length=rows, payload_start=0, payload_stop=patches,
                    metadata={"key": image_key, "grid": grids[image_key]},
                ))
                start += rows
    return tuple(tuple(bucket) for bucket in reference), costs


def plan_vision(
        owners: Sequence[Sequence[SampleKey]],
        grids: Mapping[SampleKey, tuple[int, int, int]],
        config: VisionBalanceConfig,
) -> VisionPlan:
    """Plan one image round after the LLM gain gate has finalized sample ownership.

    Args:
        owners: Ordered decoder sample keys for each rank in this microbatch.
        grids: Per-image CPU grid descriptors for the step.
        config: Merge geometry, scoring callback and independent vision gate.
    """
    original, costs = _reference_items(owners, grids, config)
    candidate = assign_lpt([item for bucket in original for item in bucket], len(owners), 1, costs=costs)
    before = max(sum(costs[item.item_id] for item in bucket) for bucket in original)
    after = max(sum(costs[item.item_id] for item in bucket) for bucket in candidate)
    if not before or (before - after) / before <= config.min_balance_gain:
        return VisionPlan(original, before, before, 0)
    # Contiguous owner ranges make the model-side return a single variable-split exchange.
    ordered = tuple(tuple(sorted(bucket, key=lambda item: item.item_id)) for bucket in candidate)
    moved = sum(item.batch_index != rank for rank, bucket in enumerate(ordered) for item in bucket)
    return VisionPlan(ordered, before, after, moved)
