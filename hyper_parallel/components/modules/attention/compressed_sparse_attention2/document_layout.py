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
"""Document boundaries and packed CSA2 coordinates."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any
from functools import lru_cache

import torch
from torch._dynamo import mark_dynamic
from torch.utils._pytree import register_pytree_node

from hyper_parallel.components.attention_layout import resolve_packed_sequence_lengths


@dataclass(frozen=True)
class KLQueryPartition:
    """Owner-local rows and the fraction of this pack's KL owned by the CP rank."""

    mask: torch.Tensor
    fraction: torch.Tensor
    groups: tuple
    ranges: tuple | None
    indices: torch.Tensor | None = None

    @classmethod
    def build(
        cls, mask: torch.Tensor, group: Any, *, compact: bool, indices: torch.Tensor | None = None,
    ) -> KLQueryPartition:
        """Share the CP denominator and eager query runs across layers and checkpoint replay."""
        if mask.ndim != 2 or mask.shape[0] != 1 or mask.dtype != torch.bool:
            raise ValueError("Packed KL requires a bool token_valid_mask of shape [1, local_queries]")
        local = mask.sum(dtype=torch.float32)
        total = local
        if group is not None:
            total = local.clone()
            torch.distributed.all_reduce(total, group=group)
        ranges = None
        if compact:
            padded = torch.nn.functional.pad(mask[0].cpu(), (1, 1), value=False)
            edges = (padded[1:] != padded[:-1]).nonzero().flatten().tolist()
            ranges = tuple(zip(edges[::2], edges[1::2]))
        # The native loss divides by the number of rows it receives. Match
        # the eager denominator before applying the across-rank fraction.
        numerator = local if compact else mask.numel()
        if indices is not None and not compact:
            numerator = torch.full_like(local, indices.numel())
        return cls(mask, numerator / total.clamp_min(1), () if group is None else (group,), ranges, indices)

    def select(
            self, student: torch.Tensor, weights: torch.Tensor, teacher: torch.Tensor, ids: torch.Tensor,
            segments: tuple | None, ratio: int,
    ) -> tuple:
        """Remove padding from KL only. Original key coordinates retain every remote prefix."""
        if self.mask.shape != student.shape[:2]:
            raise ValueError("token_valid_mask must match the owner's Indexer queries")
        if self.ranges is None:
            ids = ids.masked_fill(~self.mask.unsqueeze(-1), -1)
            if self.indices is None:
                return student, weights, teacher, ids, segments
            # Only the query axis moves. Keys and selected key IDs keep their original coordinates.
            rows = self.indices
            return (student.index_select(1, rows), weights.index_select(1, rows), teacher.index_select(2, rows),
                    ids.index_select(1, rows), segments)
        if self.ranges == ((0, student.shape[1]),):
            return student, weights, teacher, ids, segments

        def pack(tensor, dim):
            views = [tensor.narrow(dim, start, end-start) for start, end in self.ranges]
            return views[0] if len(views) == 1 else torch.cat(views, dim=dim)

        layout = _compact_kl_segments(segments, self.ranges, ratio)
        return pack(student, 1), pack(weights, 1), pack(teacher, 2), pack(ids, 1), layout


@lru_cache(maxsize=128)
def _compact_kl_segments(segments, ranges, ratio):
    """Intersect valid runs with documents, retaining the causal K extent at each new Q end."""
    result = []
    cursor = run = 0
    for start, end, first, last, residual in segments:
        while run < len(ranges) and ranges[run][0] < end:
            left, right = ranges[run]
            stop = min(end, right)
            length = stop - max(start, left)
            keys, tail = divmod((last - first) * ratio + residual - (end - stop), ratio)
            result.append((cursor, cursor + length, first, first + keys, tail))
            cursor += length
            if right > end:
                break
            run += 1
    return tuple(result)


@dataclass(frozen=True)
class DocumentBlockPlan:
    """Complete compression blocks in one local document bank."""

    ratio: int
    blocks: tuple[tuple[int, int], ...]

    def indices(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooling rows and original block-start positions."""
        return _document_block_indices(self, device)


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _document_block_indices(plan: DocumentBlockPlan, device: torch.device) -> tuple:
    starts = [torch.arange(start, start + count * plan.ratio, plan.ratio, device=device)
              for start, count in plan.blocks]
    starts = torch.cat(starts) if starts else torch.empty(0, device=device, dtype=torch.long)
    rows = (starts.unsqueeze(1) + torch.arange(plan.ratio, device=device)).flatten()
    return rows.long(), starts.long()


@dataclass(frozen=True)
class GraphDocumentBlockPlan:
    """Complete document blocks with a symbolic number of block starts."""

    ratio: int
    starts: torch.Tensor

    def indices(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Derive pooling rows from dynamically sized block starts."""
        starts = self.starts.to(device)
        rows = starts.unsqueeze(1) + torch.arange(self.ratio, device=device)
        return rows.flatten(), starts


@dataclass(frozen=True)
class SharedCompressedPackedSequence:
    """Compact sample boundaries for one contiguous CP query shard."""

    cu_seq_lens: torch.Tensor
    local_query_start: int
    local_query_length: int
    global_sequence_length: int
    logical_batch_size: int = field(default=1, kw_only=True, compare=False)
    _prepared_starts: dict[torch.device, torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _prepared_minima: dict[tuple[torch.device, int], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _prepared_bounds: dict[tuple[torch.device, int], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    graph_block_starts: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False, compare=False)
    _packing_alignment: int = field(default=0, init=False, repr=False, compare=False)
    _compression_rope: dict[int, tuple] = field(default_factory=dict, init=False, repr=False, compare=False)
    _snapshot: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    _prepared_positions: dict[torch.device, torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _prepared_masks: dict[torch.device, torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _indexer_segments: dict[int, tuple[tuple[int, int, int, int, int], ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    _prepared_sequences: dict[torch.device, torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _use_prepared_packing_inputs: bool = field(default=False, init=False, repr=False, compare=False)
    _restored_from_packing_tensors: bool = field(default=False, init=False, repr=False, compare=False)
    _document_prefix: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def _token_metadata(self) -> tuple[dict, ...]:
        """Return the graph inputs with one entry per local token, in pytree order."""
        return (self._prepared_starts, self._prepared_positions, self._prepared_masks,
                self._prepared_sequences, self._prepared_minima)

    def prepare_graph_packing_geometry(
            self, device: torch.device, *, document_block_ratios: tuple[int, ...] = (),
            dynamic_sequence: bool = False,
    ) -> None:
        """Prepare graph metadata independently of compression or indexing.

        CP shards use the boundary tensor's length for the global document count.
        CP1 keeps its token-shaped inputs even when the document count changes.
        """
        if (self.local_query_length <= 0 or self.global_sequence_length <= 0
                or self.local_query_start < 0
                or self.local_query_start + self.local_query_length > self.global_sequence_length
                or self.global_sequence_length % self.local_query_length
                or self.local_query_start % self.local_query_length):
            raise ValueError("graph packing requires equal contiguous CP query shards")
        self.segment_start_mask(device)
        if dynamic_sequence:
            for group in self._token_metadata():
                for tensor in group.values():
                    mark_dynamic(tensor, 1)
        if self.local_query_length != self.global_sequence_length:
            if any(ratio > 1 for ratio in document_block_ratios):
                raise ValueError("Graph document compression requires the complete local sequence (CP=1)")
            mark_dynamic(self.cu_seq_lens, 0)
        if self.local_query_start:
            bounds = self.document_boundaries()
            start = bounds[bisect_right(bounds, self.local_query_start) - 1]
            # Carry the number of preceding tokens in the first local document
            # as a symbolic size without reading a scalar inside the graph.
            # The empty dimension costs no storage. Bias by two because tracing
            # specializes dimensions of size zero and one.
            prefix = self.cu_seq_lens.new_empty((self.local_query_start - start + 2, 0))
            mark_dynamic(prefix, 0)
            object.__setattr__(self, "_document_prefix", prefix)
        for ratio in document_block_ratios:
            if ratio <= 1:
                continue
            _, starts = self._complete_document_blocks(ratio).indices(torch.device("cpu"))
            # Avoid 0/1 specialization with invisible slots. A fixed sequence
            # shorter than one block always has an empty bank and cannot be pooled.
            if starts.numel() < 2 and self.local_query_length >= ratio:
                # A real second block can never start at zero.
                starts = torch.nn.functional.pad(starts, (0, 2 - starts.numel()))
            starts = starts.to(device)
            mark_dynamic(starts, 0)
            self.graph_block_starts[str(ratio)] = starts
        object.__setattr__(self, "_use_prepared_packing_inputs", True)

    def raw_halo_trim(self, raw_start: int) -> int:
        """Count received rows that precede the first local query's document."""
        prefix_length = self._document_prefix.shape[0] - 2
        return torch.sym_max(0, self.local_query_start - raw_start - prefix_length)

    def router_metadata(self, device: torch.device) -> tuple[torch.Tensor, int]:
        """Use fixed CP1 graph capacity or the global document count for CP collectives."""
        fixed = self._restored_from_packing_tensors and self.local_query_length == self.global_sequence_length
        capacity = self.local_query_length if fixed else self.cu_seq_lens.numel() - 1
        return self._prepared_sequences[torch.device(device)], capacity

    def prepare(self, device: torch.device, compress_ratios: tuple[int, ...]) -> SharedCompressedPackedSequence:
        """Prepare an owned boundary snapshot, reused until the input is mutated.

        Normal in-place tensor updates invalidate the cached snapshot. Existing
        consumers retain their owned geometry. Prepared tensors are read-only;
        callers must not mutate boundaries through ``.data`` or external storage.
        Inference tensors without a version counter are always snapshotted anew.

        Args:
            device: Device on which tensors and prepared geometry are consumed.
            compress_ratios: Compression ratios used by the layers in this forward.
        """
        device = torch.device(device)
        # Torch exposes tensor mutation tracking only through its version counter.
        version = None if self.cu_seq_lens.is_inference() else self.cu_seq_lens._version  # pylint: disable=protected-access
        if version is not None and self._snapshot.get("version") == version:
            prepared: SharedCompressedPackedSequence = self if self._snapshot.get("owned") else self._snapshot["value"]
        else:
            prepared = type(self)(
                self.cu_seq_lens.detach().clone(), self.local_query_start,
                self.local_query_length, self.global_sequence_length,
            )
            SharedCompressedPackedSequence._mark_owned(prepared)
            self._snapshot.clear()
            self._snapshot.update(version=version, value=prepared)
        SharedCompressedPackedSequence._prepare_owned_metadata(prepared, device, compress_ratios)
        return prepared

    def _mark_owned(self) -> None:
        """Record the owned tensor's mutation counter for subsequent layer reuse."""
        if not self.cu_seq_lens.is_inference():
            # Torch has no public read API for its tensor mutation counter.
            self._snapshot.update(owned=True, version=self.cu_seq_lens._version)  # pylint: disable=protected-access

    def _prepare_owned_metadata(self, device: torch.device, compress_ratios: tuple[int, ...]) -> None:
        """Populate caches on the owned snapshot, never on caller-owned boundaries."""
        if device not in self._prepared_starts:
            starts, sequences = self._local_document_geometry(device)
            self._prepared_starts[device] = starts
            self._prepared_sequences[device] = sequences
        for ratio in set(compress_ratios):
            self.validate_compression_ratio(ratio)
            if ratio > 0 and (device, ratio) not in self._prepared_minima:
                if self._restored_from_packing_tensors:
                    raise ValueError(
                        "graph packing inputs carry no compressed-key metadata for ratio "
                        f"{ratio}; configure every active model compress ratio on the "
                        "runtime input adapter (compress_ratios) so the graph boundary "
                        "can prepare it"
                    )
                self._prepared_minima[(device, ratio)] = self.minimum_key_indices(device, ratio)

    def local_positions(self, device: torch.device) -> torch.Tensor:
        """Return the immutable local interval's global token positions."""
        device = torch.device(device)
        if device not in self._prepared_positions:
            self._prepared_positions[device] = torch.arange(
                self.local_query_start, self.local_query_start + self.local_query_length, device=device,
            ).unsqueeze(0)
        return self._prepared_positions[device]

    def segment_start_mask(self, device: torch.device) -> torch.Tensor:
        """Reuse the per-batch sample-start mask across model forwards."""
        device = torch.device(device)
        if device not in self._prepared_masks:
            self._prepared_masks[device] = self.local_positions(device) == self.local_segment_starts(device)
        return self._prepared_masks[device]

    def document_boundaries(self) -> tuple[int, ...]:
        """Reuse the owned batch's host boundaries for routing across layers."""
        if "boundaries" not in self._snapshot:
            self._snapshot["boundaries"] = tuple(self.cu_seq_lens.detach().cpu().tolist())
        return self._snapshot["boundaries"]

    def indexer_segments(self, ratio: int) -> tuple[tuple[int, int, int, int, int], ...]:
        """Describe packed Q intervals and completed K prefixes without per-layer synchronization.

        Args:
            ratio: Compression ratio used to express each document's key prefix.
        """
        if self._restored_from_packing_tensors:
            raise NotImplementedError(
                "graph packing inputs do not carry Python document segments; the "
                "reference selection consumes per-token tensor bounds instead"
            )
        if ratio not in self._indexer_segments:
            self.validate_compression_ratio(ratio)
            boundaries = self.document_boundaries()
            local_start = self.local_query_start
            local_end = local_start + self.local_query_length
            segments = []
            key_base = 0
            for sample_start, sample_end in zip(boundaries, boundaries[1:]):
                start, end = max(local_start, sample_start), min(local_end, sample_end)
                if start < end:
                    segments.append((start-local_start, end-local_start, key_base,
                                     key_base+(end-sample_start)//ratio, (end-sample_start) % ratio))
                key_base += (sample_end-sample_start)//ratio
            self._indexer_segments[ratio] = tuple(segments)
        return self._indexer_segments[ratio]

    def minimum_key_indices(
            self, device: torch.device, compress_ratio: int, segment_starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the first compressed key belonging to each query's sample.

        Args:
            device: Device on which tensors and prepared geometry are consumed.
            compress_ratio: Compression ratio of the consuming layer.
            segment_starts: Optional precomputed global sample starts for local queries.
        """
        if compress_ratio <= 0:
            raise ValueError("minimum_key_indices requires a positive compression ratio")
        cached = self._prepared_minima.get((torch.device(device), compress_ratio))
        if cached is not None:
            return cached
        self.validate_compression_ratio(compress_ratio)
        del segment_starts
        device = torch.device(device)
        # Pure tensor arithmetic from cu_seq_lens, identical for eager and the
        # graph boundary: count each document's complete blocks, then take the
        # exclusive cumsum as the document's global compressed-key base.
        boundaries = self.cu_seq_lens.to(device=device, dtype=torch.long)
        documents = self._prepared_sequences.get(device)
        if documents is None:
            documents = torch.bucketize(
                self.local_positions(device).squeeze(0), boundaries[1:], right=True,
            ).unsqueeze(0)
        counts = (boundaries[1:] - boundaries[:-1]) // compress_ratio
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(dim=0)[:-1]))
        return offsets.index_select(0, documents.squeeze(0)).unsqueeze(0)

    def causal_key_upper_bounds(
            self, device: torch.device, compress_ratio: int,
    ) -> torch.Tensor:
        """Return the exclusive upper bound of compressed keys visible to each query.

        Both execution modes share one derivation: a query at document-local
        position ``p`` sees compressed keys ``[document base, base + (p+1)//ratio)``.
        The result is a ``[1, local queries]`` tensor, so graph capture replays it
        across batches whose document count and lengths differ.

        Args:
            device: Device on which tensors and prepared geometry are consumed.
            compress_ratio: Compression ratio of the consuming layer.
        """
        if compress_ratio <= 0:
            raise ValueError("causal_key_upper_bounds requires a positive compression ratio")
        key = (torch.device(device), compress_ratio)
        cached = self._prepared_bounds.get(key)
        if cached is None:
            device = torch.device(device)
            minima = self.minimum_key_indices(device, compress_ratio)
            cached = minima + (
                (self.local_positions(device) - self.local_segment_starts(device) + 1) // compress_ratio
            )
            self._prepared_bounds[key] = cached
        return cached

    def local_segment_starts(self, device: torch.device) -> torch.Tensor:
        """Return each local query's global packed-sample start position.

        Args:
            device: Device on which tensors and prepared geometry are consumed.
        """
        cached = self._prepared_starts.get(torch.device(device))
        if cached is not None:
            return cached
        return self._local_document_geometry(torch.device(device))[0]

    def _local_document_geometry(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate once on the host and share one document lookup across metadata."""
        if self.local_query_start < 0 or self.local_query_length < 0 or (
                self.local_query_start + self.local_query_length > self.global_sequence_length
        ):
            raise ValueError("packed local query interval must lie within the global sequence")
        boundaries = self.cu_seq_lens.to(dtype=torch.long)
        if boundaries.ndim != 1 or boundaries.numel() < 2:
            raise ValueError("packed cu_seq_lens must be one-dimensional and start with zero")
        # Owned snapshots already serve host-side routing and alignment checks.
        # Reuse that transfer instead of synchronizing each validation scalar.
        host_boundaries = (self.document_boundaries() if self._snapshot.get("owned")
                           else tuple(boundaries.detach().cpu().tolist()))
        if host_boundaries[0] != 0:
            raise ValueError("packed cu_seq_lens must be one-dimensional and start with zero")
        if host_boundaries[-1] != self.global_sequence_length:
            raise ValueError(
                "packed cu_seq_lens must cover global_sequence_length: "
                f"{host_boundaries[-1]} versus {self.global_sequence_length}"
            )
        if any(end <= start for start, end in zip(host_boundaries, host_boundaries[1:])):
            raise ValueError("packed cu_seq_lens must be strictly increasing")
        boundaries = boundaries.to(device=device)
        query_positions = self.local_positions(device).squeeze(0)
        segment_ids = torch.bucketize(query_positions, boundaries[1:], right=True)
        starts = boundaries.index_select(0, segment_ids).unsqueeze(0)
        return starts, segment_ids.unsqueeze(0)

    @staticmethod
    def validate_compression_ratio(compress_ratio: int) -> None:
        """Validate the ratio; complete block planning handles natural document lengths."""
        if compress_ratio < 0:
            raise ValueError("compression ratio must be nonnegative")

    def is_compression_aligned(self, compress_ratio: int) -> bool:
        """Report whether every document boundary lies on a complete-block edge.

        Eager checks the batch's boundaries. The graph uses the alignment
        guaranteed for every input to the selected packing mode.

        Args:
            compress_ratio: Compression ratio of the consuming layer.
        """
        if compress_ratio <= 1:
            return True
        if self._restored_from_packing_tensors:
            return 0 < self._packing_alignment and self._packing_alignment % compress_ratio == 0
        return not any(boundary % compress_ratio for boundary in self.document_boundaries())

    def compressed_key_length(self, compress_ratio: int) -> int:
        """Return the total number of complete compressed keys in the batch.

        Aligned graph inputs use the contiguous count. Other inputs use
        the sum of complete blocks across their original documents. Graph
        banks include any padding slots, which are outside the causal bounds.

        Args:
            compress_ratio: Compression ratio of the consuming layer.
        """
        ratio = max(1, compress_ratio)
        if self._restored_from_packing_tensors:
            starts = self.graph_block_starts.get(str(ratio))
            return starts.shape[0] if starts is not None else self.global_sequence_length // ratio
        boundaries = self.document_boundaries()
        return sum((end - start) // ratio for start, end in zip(boundaries, boundaries[1:]))

    def block_plan(self, ratio: int) -> DocumentBlockPlan | GraphDocumentBlockPlan | None:
        """Return complete local document blocks; CP ownership is planned by its member."""
        if ratio <= 1:
            return None
        if self._restored_from_packing_tensors:
            starts = self.graph_block_starts.get(str(ratio))
            return GraphDocumentBlockPlan(ratio, starts) if starts is not None else None
        if self.local_query_length % ratio == 0 and all(
                boundary % ratio == 0 for boundary in self.document_boundaries()
        ):
            return None
        if self.local_query_start or self.local_query_length != self.global_sequence_length:
            raise ValueError("local document block planning requires the complete local sequence")
        return self._complete_document_blocks(ratio)

    def _complete_document_blocks(self, ratio: int) -> DocumentBlockPlan:
        """Share the complete-block rule between eager pooling and graph input preparation."""
        boundaries = self.document_boundaries()
        blocks = tuple((start, (end - start) // ratio) for start, end in zip(boundaries, boundaries[1:])
                       if (end - start) // ratio)
        return DocumentBlockPlan(ratio, blocks)

    def cached_compressed_positions(self, ratio: int, embeddings: tuple) -> tuple | None:
        """Read a batch-local position cache without launching communication."""
        cos, sin = embeddings
        versions = tuple(None if value.is_inference() else value._version for value in embeddings)  # pylint: disable=protected-access
        cached = self._compression_rope.get(ratio)
        if (cached is not None and cached[0] is cos and cached[1] is sin and cached[2] == versions
                and None not in versions and not cos.requires_grad and not sin.requires_grad):
            return cached[3]
        return None

    def cache_compressed_positions(self, ratio: int, embeddings: tuple, positions: tuple) -> None:
        """Retain only non-differentiable position metadata for the same source tensors."""
        if any(value.requires_grad for value in embeddings):
            return
        versions = tuple(None if value.is_inference() else value._version for value in embeddings)  # pylint: disable=protected-access
        self._compression_rope[ratio] = (*embeddings, versions, positions)

    def compressed_positions(self, plan: Any, embeddings: tuple) -> tuple:
        """Select local block-start positions without any tensor exchange."""
        cached = self.cached_compressed_positions(plan.ratio, embeddings)
        if cached is not None:
            return cached
        rows = plan.indices(embeddings[0].device)[1]
        positions = tuple(value.index_select(1, rows) for value in embeddings)
        self.cache_compressed_positions(plan.ratio, embeddings, positions)
        return positions

    def raw_document_starts(self) -> tuple:
        """Keep raw token coordinates separate from compact compressed-key IDs."""
        if self._restored_from_packing_tensors:
            # Only the fused attention kernel consumes these Python
            # coordinates; fused execution is gated out of graph mode.
            return ()
        first, last = self.local_query_start, self.local_query_start + self.local_query_length
        return tuple((max(first, start)-first, start)
                     for start, end in zip(self.document_boundaries(), self.document_boundaries()[1:])
                     if max(first, start) < min(last, end))

    def pytree_flatten(self) -> tuple[list[Any], tuple]:
        """Expose packing tensors with a schema independent of document count and S."""
        if self._use_prepared_packing_inputs:
            size = self.global_sequence_length // self.local_query_length
            rank = self.local_query_start // self.local_query_length
            children: list[Any] = [*self._token_metadata(), self.graph_block_starts]
            if size > 1:
                children.append(self.cu_seq_lens)
            if rank:
                children.append(self._document_prefix)
            return children, ("packing", self._packing_alignment, rank, size)
        return [self.cu_seq_lens], (self.local_query_start, self.local_query_length, self.global_sequence_length)

    @classmethod
    def pytree_unflatten(cls, children: Any, context: tuple) -> SharedCompressedPackedSequence:
        """Restore prepared metadata without reading boundary values during capture."""
        if context[0] != "packing":
            return cls(children[0], *context)
        starts, positions, masks, sequences, minima, blocks, *boundaries = children
        reference = next(iter(starts.values()))
        length = reference.shape[-1]
        cu_seq_lens = boundaries[0] if boundaries else reference.new_empty(0)
        packed = cls(cu_seq_lens, context[2] * length, length, context[3] * length)
        packed._prepared_starts.update(starts)
        packed._prepared_positions.update(positions)
        packed._prepared_masks.update(masks)
        packed._prepared_sequences.update(sequences)
        packed._prepared_minima.update(minima)
        packed.graph_block_starts.update(blocks)
        if context[2]:
            object.__setattr__(packed, "_document_prefix", boundaries[1])
        object.__setattr__(packed, "_packing_alignment", context[1])
        object.__setattr__(packed, "_use_prepared_packing_inputs", True)
        object.__setattr__(packed, "_restored_from_packing_tensors", True)
        packed._mark_owned()
        return packed


class GraphPackedSequence(SharedCompressedPackedSequence):
    """Tensor-only packing inputs created exclusively at the graph boundary.

    The subclass is a registration marker: only graph-boundary inputs are
    flattened as pytree nodes, so eager FSDP keeps treating packed inputs as
    opaque leaves that retain real boundaries and caches. Every semantic lives
    in the shared base, including the compressed-key metadata that lets the
    graph carry indexer and compressor execution with the same code path.
    """


register_pytree_node(GraphPackedSequence, GraphPackedSequence.pytree_flatten,
                    GraphPackedSequence.pytree_unflatten)


def document_ranges(batch: int, length: int, actual_seq_len: tuple[int, ...] | None) -> list[tuple[int, int, int]]:
    """Resolve contiguous packed documents from the standard cumulative endpoints."""
    if batch < 1 or length < 1:
        raise ValueError("pooled indexer requires nonempty batch and sequence dimensions")
    ends = tuple((i + 1) * length for i in range(batch)) if actual_seq_len is None else actual_seq_len
    if not isinstance(ends, (tuple, list)) or not ends or ends[-1] != batch * length:
        raise ValueError("actual_seq_len must contain cumulative ends covering B*S tokens")
    start, ranges = 0, []
    for end in ends:
        if isinstance(end, bool) or not isinstance(end, int) or end <= start:
            raise ValueError("packed cumulative ends must be strictly increasing integers")
        if start // length != (end - 1) // length:
            raise ValueError("a packed document cannot cross a batch boundary")
        ranges.append((start // length, start % length, (end - 1) % length + 1))
        start = end
    return ranges


def packed_lengths(actual_seq_len: tuple[int, ...] | None,
                   cu_seq_lens: torch.Tensor | tuple[int, ...] | None,
                   cu_seq_lens_q: torch.Tensor | tuple[int, ...] | None = None,
                   cu_seq_lens_k: torch.Tensor | tuple[int, ...] | None = None,
                   *, total_tokens: int) -> tuple[int, ...] | None:
    """Use the common attention metadata contract for a global self-attention batch."""
    arguments = {"actual_seq_len": actual_seq_len, "cu_seq_lens": cu_seq_lens,
                 "cu_seq_lens_q": cu_seq_lens_q, "cu_seq_lens_k": cu_seq_lens_k}
    # Pooling needs host document boundaries; avoid a device synchronization in every layer.
    if any(isinstance(value, torch.Tensor) and value.device.type != "cpu" for value in arguments.values()):
        raise ValueError("prepare packed lengths on the host before model forward")
    query, key = resolve_packed_sequence_lengths(arguments, total_tokens, total_tokens)
    if query != key:
        raise ValueError("global self-attention document boundaries must agree for Q and K")
    return None if query is None else tuple(query)


def document_pool_indices(lengths: tuple[int, ...], pool_size: int, device: torch.device) -> torch.Tensor:
    """Use CSA2's cached whole-block indices; a pool never spans two documents."""
    start, blocks = 0, []
    for length in lengths:
        blocks.append((start, length // pool_size))
        start += length
    rows, _ = DocumentBlockPlan(pool_size, tuple(blocks)).indices(device)
    return rows.reshape(-1, pool_size)
