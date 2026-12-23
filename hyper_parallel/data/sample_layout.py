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
"""Host-side sample provenance. Only tensor fields enter model and loss dictionaries."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import torch


@dataclass(frozen=True)
class SampleRef:
    """A record key, expansion index and origin within the original record.

    Keys are scoped to the source. A missing key is unknown, never a synthetic
    stream cursor. A distributed reader may supply its existing routing key.
    """

    key: Any = None
    part: int = 0
    source: str | None = None
    offset: int = 0

    def __post_init__(self) -> None:
        """Never retain a tensor from an arbitrary user-provided identifier."""
        if torch.is_tensor(self.key):
            object.__setattr__(self, "key", None)


class SampleSpan(NamedTuple):
    """One unpadded sample interval in a physical row."""

    ref: SampleRef
    start: int
    stop: int


class TokenLocation(NamedTuple):
    """Trace one local token to a logical row, sample, record and document."""

    row: int
    sample: int
    ref: SampleRef
    record_offset: int
    document: int


def token_length(value: Any) -> int:
    """Read the trailing token dimension without materializing a tensor."""
    shape = getattr(value, "shape", None)
    if shape:
        return int(shape[-1])
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("Packing input_ids must be a tensor or sequence")
    if value and isinstance(value[0], Sequence):
        return len(value[0])
    return len(value)


def _document_offsets(value: Any, length: int) -> tuple[int, ...]:
    """Validate explicit document boundaries once, before any row offset is added."""
    if value is None:
        return (0, length)
    vector = torch.as_tensor(value)
    if vector.is_floating_point() or vector.is_complex() or vector.dtype == torch.bool:
        raise ValueError("Sample cu_seq_lens must contain integer offsets")
    offsets = tuple(vector.reshape(-1).tolist())
    if not offsets or offsets[0] != 0 or offsets[-1] != length:
        raise ValueError("Sample cu_seq_lens must cover the complete input_ids")
    return offsets


@dataclass(frozen=True)
class RowLayout:
    """Ordered samples and independent document boundaries before batch padding."""

    spans: tuple[SampleSpan, ...]
    documents: tuple[int, ...]

    def __post_init__(self) -> None:
        """Reject overlapping sample spans and malformed attention partitions."""
        if len(self.documents) < 2 or self.documents[0] != 0 or any(
                left >= right for left, right in zip(self.documents, self.documents[1:])):
            raise ValueError("Sample cu_seq_lens must be strictly increasing from zero")
        previous = 0
        for span in self.spans:
            if not previous <= span.start < span.stop <= self.documents[-1]:
                raise ValueError("Sample spans must be ordered and fit the row")
            previous = span.stop

    @classmethod
    def single(cls, ref: SampleRef, length: int, boundaries: Any = None,
               *, valid_length: int | None = None) -> RowLayout:
        """Describe a source row that may contain more than one document."""
        if length <= 0:
            raise ValueError("Packed samples must contain at least one token")
        stop = length if valid_length is None else valid_length
        if not 0 <= stop <= length:
            raise ValueError("Valid tokens must fit the source row")
        spans = (SampleSpan(ref, 0, stop),) if stop else ()
        return cls(spans, _document_offsets(boundaries, length))

    @classmethod
    def pack(cls, samples: Sequence[Mapping[str, Any]]) -> tuple[RowLayout, tuple[int, ...]]:
        """Check individual token fields before concatenation can hide length errors."""
        if not samples:
            raise ValueError("Cannot pack an empty group")
        rows = []
        labeled = "labels" in samples[0]
        for index, sample in enumerate(samples):
            if "input_ids" not in sample:
                raise ValueError("Every packed sample must contain input_ids")
            length = token_length(sample["input_ids"])
            if labeled != ("labels" in sample) or (labeled and token_length(sample["labels"]) != length):
                raise ValueError(f"Packed sample {index} requires labels aligned with input_ids")
            row = row_layout(sample, length)
            if row.documents[-1] < length:
                row = replace(row, documents=row.padded_offsets(length))
            rows.append(row)
        return cls.combine(rows)

    @classmethod
    def combine(cls, rows: Sequence[RowLayout]) -> tuple[RowLayout, tuple[int, ...]]:
        """Translate sample spans, attention segments and media with the same offsets."""
        starts = []
        spans = []
        documents = [0]
        for local in rows:
            start = documents[-1]
            starts.append(start)
            spans.extend(SampleSpan(span.ref, start + span.start, start + span.stop) for span in local.spans)
            documents.extend(start + offset for offset in local.documents[1:])
        return cls(tuple(spans), tuple(documents)), tuple(starts)

    @property
    def valid_length(self) -> int:
        """Count real tokens, including context whose labels are ignored."""
        return sum(span.stop - span.start for span in self.spans)

    def padded_offsets(self, width: int) -> tuple[int, ...]:
        """Isolate the padding tail without inventing a source sample."""
        if self.documents[-1] > width:
            raise ValueError("Row boundaries exceed the physical width")
        if self.documents[-1] == width:
            return self.documents
        return (*self.documents, width)


@dataclass(frozen=True)
class BatchLayout:
    """Share global physical rows across collation, flattening and contiguous CP slices."""

    rows: tuple[RowLayout, ...]
    width: int
    cp_rank: int = 0
    cp_size: int = 1
    flattened: bool = False
    labels_are_shifted: bool | None = None

    def __post_init__(self) -> None:
        """Validate the physical shape and parallel coordinate."""
        if not self.rows or self.width <= 0 or any(row.documents[-1] > self.width for row in self.rows):
            raise ValueError("Every layout row must fit the physical batch width")
        if not 0 <= self.cp_rank < self.cp_size or self.global_width % self.cp_size:
            raise ValueError("Invalid context-parallel batch layout")

    @property
    def global_width(self) -> int:
        """Return the pre-sharding width of one model input row."""
        return self.width * len(self.rows) if self.flattened else self.width

    def boundaries(self, device: torch.device | None = None) -> torch.Tensor:
        """Materialize the existing global leading-zero tensor, including padding."""
        offsets = [0]
        for index, row in enumerate(self.rows):
            offsets.extend(index * self.width + end for end in row.padded_offsets(self.width)[1:])
        return torch.tensor(offsets, dtype=torch.int32, device=device)

    def with_boundaries(self, boundaries: torch.Tensor) -> BatchLayout:
        """Bind the already resolved terminal-token boundaries without rereading token values."""
        offsets = iter(boundaries.tolist())
        if next(offsets, None) != 0:
            raise ValueError("Expected leading zero in resolved boundaries")
        rows = []
        for index, row in enumerate(self.rows):
            ends = [0]
            for offset in offsets:
                ends.append(offset - index * self.width)
                if ends[-1] == self.width:
                    break
            if ends[-1] != self.width:
                raise ValueError("Resolved boundaries must include every row end")
            rows.append(replace(row, documents=tuple(ends)))
        if next(offsets, None) is not None:
            raise ValueError("Resolved boundaries exceed the batch")
        return replace(self, rows=tuple(rows))

    def locate(self, row: int, column: int) -> TokenLocation | None:
        """Resolve local coordinates. Padding has no source, invalid positions raise."""
        chunk = self.global_width // self.cp_size
        if not 0 <= row < (1 if self.flattened else len(self.rows)) or not 0 <= column < chunk:
            raise IndexError("Token position outside the local batch")
        position = self.cp_rank * chunk + column
        if self.flattened:
            row, position = divmod(position, self.width)
        logical = self.rows[row]
        for index, span in enumerate(logical.spans):
            if span.start <= position < span.stop:
                return TokenLocation(row, index, span.ref, span.ref.offset + position - span.start,
                                     bisect_right(logical.documents, position) - 1)
        return None


class TokenData(dict):
    """Preserve the mapping interface without adding keys to the training batch.

    A source carries a reference. A packed row or batch carries the layout
    instead. Neither attribute owns token tensors or changes model arguments.
    """

    def __init__(self, fields: Mapping[str, Any], *, ref: SampleRef | None = None,
                 layout: BatchLayout | None = None) -> None:
        """Keep tensor fields shallow and provenance outside the mapping keys."""
        super().__init__(fields)
        self.ref = ref
        self.layout = layout


def sample_ref(sample: Mapping[str, Any]) -> SampleRef:
    """Use source metadata when available, otherwise preserve an explicit sample ID."""
    if isinstance(sample, TokenData) and sample.ref is not None:
        return sample.ref
    if isinstance(sample, TokenData) and sample.layout is not None:
        rows = sample.layout.rows
        if len(rows) == 1 and len(rows[0].spans) == 1:
            return rows[0].spans[0].ref
    return SampleRef(sample.get("sample_id", sample.get("id")))


def attach_ref(sample: Any, ref: SampleRef) -> Any:
    """Attach an identity to a mapping without modifying user-owned fields."""
    if not isinstance(sample, Mapping):
        return sample
    if isinstance(sample, TokenData) and (sample.ref is not None or sample.layout is not None):
        return sample
    return TokenData(sample, ref=ref)


def candidate_metadata(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize only references and coordinates alongside the legacy candidate payload."""
    layout = getattr(sample, "layout", None)
    if not isinstance(layout, BatchLayout):
        return {"ref": vars(sample_ref(sample)).copy()}
    row = row_layout(sample, token_length(sample["input_ids"]))
    return {
        "spans": [(vars(span.ref).copy(), span.start, span.stop) for span in row.spans],
        "documents": row.documents,
    }


def restore_candidate(sample: Mapping[str, Any], state: Mapping[str, Any]) -> TokenData:
    """Reattach a full-sample checkpoint's source or previously packed row."""
    if "ref" in state:
        return TokenData(sample, ref=SampleRef(**state["ref"]))
    spans = tuple(SampleSpan(SampleRef(**ref), start, stop) for ref, start, stop in state["spans"])
    row = RowLayout(spans, tuple(state["documents"]))
    return TokenData(sample, layout=BatchLayout((row,), token_length(sample["input_ids"])))


def bind_sample_keys(packed: Any, keys: Sequence[Any]) -> Any:
    """Restore planner identities after transport, leaving custom packers untouched."""
    if not isinstance(packed, TokenData):
        return packed
    layout = packed.layout
    if layout is None and len(keys) == 1:
        return TokenData(packed, ref=replace(sample_ref(packed), key=keys[0]))
    if not isinstance(layout, BatchLayout) or len(layout.rows) != 1:
        return packed
    row = layout.rows[0]
    if len(row.spans) != len(keys):
        return packed
    spans = tuple(SampleSpan(replace(span.ref, key=key), span.start, span.stop)
                  for span, key in zip(row.spans, keys))
    return TokenData(packed, layout=replace(layout, rows=(replace(row, spans=spans),)))


def carry_layout(source: Any, fields: Any) -> Any:
    """Retain host metadata across field-only transformations and device transfers."""
    if isinstance(source, TokenData) and isinstance(fields, Mapping) and not isinstance(fields, TokenData):
        return TokenData(fields, ref=source.ref, layout=source.layout)
    return fields


def row_layout(sample: Mapping[str, Any], length: int) -> RowLayout:
    """Reuse the packed row layout, including any prior sample subdivisions."""
    layout = getattr(sample, "layout", None)
    if not isinstance(layout, BatchLayout):
        return RowLayout.single(sample_ref(sample), length, sample.get("cu_seq_lens"))
    if len(layout.rows) != 1 or layout.width != length:
        raise ValueError("Packed layout must match one input row")
    return layout.rows[0]


def local_layout(batch: Any, context: Any, flattened: bool, shifted: bool | None,
                 resolved: torch.Tensor | None = None) -> BatchLayout | None:
    """Project the original CPU layout on a rank that owns the data."""
    layout = getattr(batch, "layout", None)
    if not isinstance(layout, BatchLayout):
        return None
    if resolved is not None and "cu_seq_lens" not in batch:
        layout = layout.with_boundaries(resolved)
    return replace(layout, cp_rank=context.cp_rank, cp_size=context.cp_world_size,
                   flattened=flattened, labels_are_shifted=shifted)
