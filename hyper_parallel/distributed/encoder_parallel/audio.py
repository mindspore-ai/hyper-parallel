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
"""Dispatch complete clips or independent attention windows and restore decoder order."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import Tensor

from hyper_parallel.core.utils.communication import differentiable_variable_all_gather

if TYPE_CHECKING:
    from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
    from hyper_parallel.data.parallel import TPBatchBroadcaster


AudioMetadata = tuple[tuple[int, ...], torch.dtype]
LocalEncoder = Callable[[Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class AudioLayout:
    """The model supplies frame geometry, not communication code."""

    mel_bins: int
    output_length: Callable[[int], int]
    independent_window: int = 0


@dataclass(frozen=True)
class AudioShard:
    """Local frames plus the small schedule shared by all receivers of this microbatch."""

    frames: Tensor
    lengths: tuple[int, ...]
    owners: tuple[int, ...]
    runtime: AudioParallel


def pack_audio(batch: Mapping[str, Any]) -> tuple[Tensor, Tensor]:
    """Convert padded [clips, mel, frames] or packed [frames, mel] to valid frames."""
    mel = batch["input_features"]
    mask = batch.get("feature_attention_mask")
    if mask is not None:
        if mel.ndim != 3 or mask.shape != (mel.size(0), mel.size(2)):
            raise ValueError("Audio mask must match the clip and frame dimensions")
        valid = mask.bool()
        frames, lengths = mel.transpose(1, 2)[valid], valid.sum(1)
    else:
        if mel.ndim != 2 or batch.get("audio_feature_lengths") is None:
            raise ValueError("Packed audio requires frame lengths")
        frames, lengths = mel, torch.as_tensor(batch["audio_feature_lengths"], device=mel.device)
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("Frame lengths must be integers")
    if lengths.ndim != 1 or not lengths.numel() or lengths.sum() != len(frames) or (lengths <= 0).any():
        raise ValueError("Audio lengths must cover the frames in each microbatch")
    return frames, lengths


def assign_audio(
    lengths: Sequence[int], world_size: int, cp_size: int, window: int, first_rank: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Assign a clip to one DP bucket. Split only at independent model windows.

    With two ranks, CP=2 and 800-frame windows, [1700] yields three pieces
    [800, 800, 100] with owners [0, 1, 0]. With CP=1 the clip stays intact.
    """
    if world_size < 1 or cp_size < 1 or world_size % cp_size or (cp_size > 1 and window <= 0):
        raise ValueError("Audio CP must divide the domain and requires independent attention windows")
    buckets = world_size // cp_size
    # Rotate the group and its first worker across microbatches. Otherwise a
    # stream of single-window clips would always run on CP rank zero.
    first_worker, first_bucket = divmod(first_rank, buckets)
    loads = [0] * buckets
    worker_loads = [0] * world_size
    pieces, owners = [], []
    for length in lengths:
        bucket = min(range(buckets), key=lambda i: (loads[i], (i - first_bucket) % buckets))
        loads[bucket] += length
        stride = window if cp_size > 1 else length
        workers = range(bucket * cp_size, (bucket + 1) * cp_size)
        for start in range(0, length, stride):
            owner = min(workers, key=lambda i: (worker_loads[i], (i - first_worker) % cp_size))
            piece = min(stride, length - start)
            worker_loads[owner] += piece
            pieces.append(piece)
            owners.append(owner)
    return tuple(pieces), tuple(owners)


class AudioParallel:
    """Scatter CPU frames to their owners before the decoder batch is broadcast."""

    def __init__(self, layout: AudioLayout, cp_size: int, mesh: DeviceMesh) -> None:
        self.layout = layout
        self.cp_size = cp_size
        self.mesh = mesh
        self.rank = mesh.get_local_rank()
        self.size = mesh.size()
        self.first_rank = 0
        assign_audio((), self.size, cp_size, layout.independent_window)

    def prepare(self, batch: Mapping[str, Any]) -> tuple[Tensor, AudioMetadata]:
        """Validate on the loader rank before peers enter any payload collective."""
        frames, lengths = pack_audio(batch)
        if frames.device.type != "cpu" or frames.size(1) != self.layout.mel_bins:
            raise ValueError("Expected CPU frame rows with the model's mel width")
        return frames, (tuple(lengths.tolist()), frames.dtype)

    def distribute(
        self, frames: Tensor | None, metadata: AudioMetadata | None, broadcaster: TPBatchBroadcaster, chunk_bytes: int,
    ) -> AudioShard:
        """Only one TP source owns the CPU batch. Peers receive equal padded buffers."""
        if metadata is None:
            # A different DP replica owns audio. Enter the same tower hooks with zero valid rows.
            empty = torch.empty((0, self.layout.mel_bins), device=broadcaster.device)
            return AudioShard(empty, (), (), self)
        lengths, dtype = metadata
        lengths, owners = assign_audio(lengths, self.size, self.cp_size,
                                       self.layout.independent_window, self.first_rank)
        self.first_rank = (self.first_rank + 1) % self.size
        counts = [sum(n for n, dest in zip(lengths, owners) if dest == rank) for rank in range(self.size)]
        local = torch.empty((counts[self.rank], self.layout.mel_bins), device=broadcaster.device, dtype=dtype)
        if self.size == 1:
            local.copy_(frames)
        else:
            # Bound staging by the chunk budget, even for a long recording on one owner.
            chunks = None
            if self.rank == 0:
                clips = frames.split(lengths)
                chunks = [torch.cat([clip for clip, dest in zip(clips, owners) if dest == r])
                          if count else frames[:0] for r, count in enumerate(counts)]
            block = max(1, chunk_bytes // (self.layout.mel_bins * local.element_size() * self.size))
            for start in range(0, max(counts), block):
                rows = min(max(counts) - start, block)
                receive = local.new_empty((rows, self.layout.mel_bins))
                buffers = None
                if self.rank == 0:
                    buffers = [torch.zeros_like(receive) for _ in counts]
                    for buffer, chunk in zip(buffers, chunks):
                        payload = chunk[start:start + rows]
                        buffer[:len(payload)].copy_(payload)
                dist.scatter(receive, scatter_list=buffers, group_src=0, group=self.mesh.get_group())
                target = local[start:start + rows]
                target.copy_(receive[:len(target)])
        return AudioShard(local, lengths, owners, self)

    def encode(self, shards: Sequence[AudioShard], encode_local: LocalEncoder) -> tuple[list[Tensor], Tensor]:
        """Pack one tower call, gather projected rows and undo the rank permutation."""
        if any(shard.runtime is not self for shard in shards):
            raise ValueError("An audio group must share one parallel runtime")
        lengths = [n for shard in shards for n in shard.lengths]
        owners = [rank for shard in shards for rank in shard.owners]
        local_sizes = [n for n, owner in zip(lengths, owners) if owner == self.rank]
        frames = torch.cat([shard.frames for shard in shards])
        # Idle ranks must still run the same FSDP hooks and participate in gather backward.
        if not local_sizes:
            frames = frames.new_zeros((8, self.layout.mel_bins))
        local = encode_local(frames, torch.tensor(local_sizes or [8], device=frames.device))
        rows = [self.layout.output_length(n) for n in lengths]
        order = sorted(range(len(rows)), key=owners.__getitem__)
        splits = [sum(n for n, owner in zip(rows, owners) if owner == r) for r in range(self.size)]
        local = local if local_sizes else local[:0]
        if not rows:
            # An entire decoder domain can be idle while other FSDP peers own clips.
            return [], local
        if self.size == 1:
            return list(local.split(rows)), local[:0]
        gathered = differentiable_variable_all_gather(local, splits, self.mesh.get_group())
        outputs = [None] * len(rows)
        for index, value in zip(order, gathered.split([rows[i] for i in order]), strict=True):
            outputs[index] = value
        return outputs, gathered[:0]


def encode_audio_group(
    batches: Sequence[Mapping[str, Any]], encode_local: LocalEncoder,
) -> list[dict[str, Tensor]]:
    """Return one audio tensor per active microbatch, including all of its clips."""
    outputs = [{} for _ in batches]
    indices = [i for i, batch in enumerate(batches) if batch.get("encoder_audio") is not None]
    if not indices:
        return outputs
    shards = [batches[i]["encoder_audio"] for i in indices]
    pieces, empty = shards[0].runtime.encode(shards, encode_local)
    start = 0
    for index, shard in zip(indices, shards):
        end = start + len(shard.lengths)
        outputs[index] = {"audio": torch.cat(pieces[start:end])} if end > start else {"audio_empty": empty}
        start = end
    return outputs
