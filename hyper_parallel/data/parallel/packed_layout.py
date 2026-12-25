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
"""Immutable document boundaries and contiguous context-parallel intervals."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field


@dataclass(frozen=True, eq=False)
class PackedDocumentInfo:
    """Validated immutable document snapshot shared by a batch's interval views.

    Identity hashing lets bounded CPU-plan caches reuse this snapshot without
    hashing every document offset at every layer. Cache keys retain the object,
    so distinct batches cannot collide through reuse of a Python object ID.
    """

    offsets: tuple[int, ...]

    def __post_init__(self) -> None:
        offsets = tuple(self.offsets)
        if (
            len(offsets) < 2
            or offsets[0] != 0
            or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets)
            or any(left >= right for left, right in zip(offsets, offsets[1:]))
        ):
            raise ValueError("Packed sample offsets must be strictly increasing integers starting at zero.")
        object.__setattr__(self, "offsets", offsets)


@dataclass(frozen=True)
class PackedSequenceLayout:
    """Own immutable sample offsets and a contiguous physical token interval.

    Offsets are global within one CP group, including any explicitly declared
    padding sample. Local CP cuts are fragments, never new sample resets.
    """

    global_offsets: tuple[int, ...] | PackedDocumentInfo
    start: int
    end: int
    local_offsets: tuple[int, ...] = field(init=False)
    documents: PackedDocumentInfo = field(init=False, repr=False, compare=False, hash=False)
    _head_index: int = field(init=False, repr=False, compare=False, hash=False)
    _tail_index: int = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        documents = (self.global_offsets if isinstance(self.global_offsets, PackedDocumentInfo)
                     else PackedDocumentInfo(self.global_offsets))
        offsets = documents.offsets
        if (
            not isinstance(self.start, int) or isinstance(self.start, bool)
            or not isinstance(self.end, int) or isinstance(self.end, bool)
            or not 0 <= self.start < self.end <= offsets[-1]
        ):
            raise ValueError("Packed token interval must be nonempty and covered by global sample offsets.")
        head = bisect_right(offsets, self.start) - 1
        tail = bisect_left(offsets, self.end) - 1
        local = (0, *(value - self.start for value in offsets[head + 1:tail + 1]), self.end - self.start)
        object.__setattr__(self, "global_offsets", offsets)
        object.__setattr__(self, "local_offsets", local)
        object.__setattr__(self, "documents", documents)
        object.__setattr__(self, "_head_index", head)
        object.__setattr__(self, "_tail_index", tail)

    @property
    def length(self) -> int:
        """Return this interval's physical token count."""
        return self.end - self.start

    @property
    def num_sequences(self) -> int:
        """Return the number of nonempty local sample fragments."""
        return len(self.local_offsets) - 1

    @property
    def continues_previous(self) -> bool:
        """Whether the first fragment consumes the preceding interval's state."""
        return self.start != self.global_offsets[self._head_index]

    @property
    def continues_next(self) -> bool:
        """Whether the last fragment feeds the following interval's state."""
        return self.end != self.global_offsets[self._tail_index + 1]

    @property
    def transfer_active(self) -> bool:
        """Whether the preceding interval can affect this interval's exit."""
        return self.continues_previous and self.num_sequences == 1

    @property
    def head(self) -> slice:
        """Return the first fragment's local token slice."""
        return slice(0, self.local_offsets[1])

    @property
    def tail(self) -> slice:
        """Return the last fragment's local token slice."""
        return slice(self.local_offsets[-2], self.length)

    @property
    def preceding_sample_tokens(self) -> int:
        """Return how many earlier tokens belong to the first local sample."""
        return self.start - self.global_offsets[self._head_index]
