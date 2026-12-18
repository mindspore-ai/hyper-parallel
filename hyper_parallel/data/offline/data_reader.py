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
"""Read indexed token files and prepared Arrow records."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import time
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from hyper_parallel.data.constants import INDEX_DTYPE_CODES, INDEX_HEADER, INDEX_VERSION
from hyper_parallel.data.offline.cache import atomic_cache_writer
from hyper_parallel.data.dataset_logging import get_dataset_logger

logger = get_dataset_logger(__name__)


class _IndexReader:
    """Memory-map the compact sequence metadata stored in an index file."""

    def __init__(self, idx_path: str) -> None:
        """Parse and memory-map one index metadata file."""
        # Read the fixed-size header, which describes how the following index arrays are decoded.
        with open(idx_path, "rb") as stream:
            header = stream.read(len(INDEX_HEADER))
            if header != INDEX_HEADER:
                raise ValueError(f"Invalid indexed Dataset header in {idx_path!r}")

            version = struct.unpack("<Q", stream.read(8))[0]
            if version != INDEX_VERSION:
                raise ValueError(f"Unsupported indexed Dataset version {version}; expected {INDEX_VERSION}")

            dtype_code = struct.unpack("<B", stream.read(1))[0]
            self.dtype = np.dtype(INDEX_DTYPE_CODES[dtype_code])
            self.dtype_size = self.dtype.itemsize

            self.sequence_count = struct.unpack("<Q", stream.read(8))[0]
            self.document_count = struct.unpack("<Q", stream.read(8))[0]
            offset = stream.tell()

        # Map the three arrays stored after the header: token count per sequence, byte offset in .bin per sequence,
        # and sequence boundaries per document. The first two arrays have sequence_count entries, while the last
        # has document_count entries.
        self.bin_buffer_mmap = np.memmap(idx_path, mode="r", order="C")
        self.bin_buffer = memoryview(self.bin_buffer_mmap)
        self.sequence_lengths = np.frombuffer(
            self.bin_buffer, dtype=np.int32, count=self.sequence_count, offset=offset,
        )

        self.sequence_pointers = np.frombuffer(
            self.bin_buffer, dtype=np.int64, count=self.sequence_count, offset=offset + self.sequence_lengths.nbytes,
        )

        self.document_indices = np.frombuffer(
            self.bin_buffer, dtype=np.int64, count=self.document_count,
            offset=offset + self.sequence_lengths.nbytes + self.sequence_pointers.nbytes,
        )

        # Each document is a half-open sequence range; the final boundary must equal the sequence count.
        if self.document_indices.size == 0 or self.document_indices[-1] != self.sequence_count:
            raise ValueError("Indexed Dataset document boundaries do not match its sequence count")

    def __del__(self) -> None:
        """Close the index metadata mmap when it is no longer referenced."""
        bin_buffer_mmap = getattr(self, "bin_buffer_mmap", None)
        mmap_handle = getattr(bin_buffer_mmap, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()

    def __len__(self) -> int:
        """Return the number of indexed sequences."""
        return self.sequence_count

    @lru_cache(maxsize=8)
    def __getitem__(self, index: int | np.integer) -> tuple[np.int64, np.int32]:
        """Return the byte pointer and token length of one sequence."""
        return self.sequence_pointers[index], self.sequence_lengths[index]


class IndexedDataReader:
    """Read individual token sequences from a paired ``.idx/.bin`` Dataset.

    Args:
        path_prefix: Dataset path without the ``.idx`` or ``.bin`` suffix.
        mmap: Whether to memory-map the token payload.
        reuse_index: Whether to reuse the first loaded index metadata. This
            matches corpora whose shards share an identical index layout.
    """

    cached_index_reader: ClassVar[_IndexReader | None] = None

    def __init__(self, path_prefix: str, mmap: bool = True, reuse_index: bool = False) -> None:
        """Open the index metadata and token payload files."""
        self.path_prefix = ""
        self.mmap = False
        self.reuse_index = reuse_index
        self.index: _IndexReader | None = None
        self.bin_buffer_mmap: np.memmap | None = None
        self.bin_buffer: memoryview | None = None
        self.initialize(path_prefix, mmap)

    def initialize(self, path_prefix: str, mmap: bool) -> None:
        """Open the index metadata and token payload.

        Args:
            path_prefix: Dataset path without the ``.idx`` or ``.bin`` suffix.
            mmap: Whether to memory-map the token payload.
        """
        start_time = time.time()
        index_path = path_prefix + ".idx"
        data_path = path_prefix + ".bin"
        if not os.path.isfile(index_path) or not os.path.isfile(data_path):
            raise FileNotFoundError(f"Expected indexed Dataset files {index_path!r} and {data_path!r}")

        self.path_prefix = path_prefix
        self.mmap = mmap
        reused_cached_index = self.reuse_index and IndexedDataReader.cached_index_reader is not None
        if self.index is None:
            if reused_cached_index:
                self.index = IndexedDataReader.cached_index_reader
            else:
                self.index = _IndexReader(index_path)
                if self.reuse_index:
                    IndexedDataReader.cached_index_reader = self.index

        self.bin_buffer_mmap = None
        self.bin_buffer = None
        if mmap:
            self.bin_buffer_mmap = np.memmap(data_path, mode="r", order="C")
            self.bin_buffer = memoryview(self.bin_buffer_mmap)
        logger.debug(
            "Opened indexed Dataset: sequences=%d, documents=%d, dtype=%s, mmap=%s, prefix=%s, "
            "reused_index=%s, elapsed=%.4f seconds",
            len(self.index), self.index.document_indices.size - 1, self.index.dtype, mmap, path_prefix,
            reused_cached_index, time.time() - start_time,
        )

    def __getstate__(self) -> tuple[str, bool, bool]:
        """Serialize construction inputs instead of open mmap resources."""
        return self.path_prefix, self.mmap, self.reuse_index

    def __setstate__(self, state: tuple[str, bool, bool]) -> None:
        """Reopen index and data resources inside a DataLoader worker."""
        path_prefix, mmap, reuse_index = state
        self.__init__(path_prefix, mmap=mmap, reuse_index=reuse_index)

    def __del__(self) -> None:
        """Close the token mmap when this reader is released."""
        bin_buffer_mmap = getattr(self, "bin_buffer_mmap", None)
        mmap_handle = getattr(bin_buffer_mmap, "_mmap", None)
        if mmap_handle is not None:
            mmap_handle.close()

    def __len__(self) -> int:
        """Return the number of indexed token sequences."""
        return len(self._require_index())

    def _getitem_mmap(self, index: int | np.integer | slice) -> np.ndarray | list[np.ndarray]:
        """Return one sequence or a contiguous sequence slice from the mapped token payload."""
        index_reader = self._require_index()

        if isinstance(index, (int, np.integer)):
            sequence_pointer, sequence_length = index_reader[index]
            sequence = np.frombuffer(
                self.bin_buffer, dtype=index_reader.dtype, count=sequence_length, offset=sequence_pointer
            )
            return sequence

        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                raise ValueError("Slices into indexed Dataset must be contiguous")
            if start == stop:
                return []

            sequence_lengths = index_reader.sequence_lengths[index]
            sequence_offsets = np.cumsum(sequence_lengths)
            sequences = np.frombuffer(
                self.bin_buffer, dtype=index_reader.dtype, count=int(sequence_lengths.sum()),
                offset=int(index_reader.sequence_pointers[start]),
            )
            sequences = np.split(sequences, sequence_offsets[:-1])
            return sequences

        raise TypeError(f"Indexed Dataset indices must be integers or slices, got {type(index).__name__}")

    def _getitem_file(self, index: int | np.integer | slice) -> np.ndarray:
        """Return one sequence through direct file reading when mmap is disabled."""
        if isinstance(index, slice):
            raise NotImplementedError("Slicing is not implemented when mmap is disabled")

        if not isinstance(index, (int, np.integer)):
            raise TypeError(f"Indexed Dataset indices must be integers or slices, got {type(index).__name__}")

        return self.get(int(index))

    def __getitem__(self, index: int | np.integer | slice) -> np.ndarray | list[np.ndarray]:
        """Return one sequence, or a contiguous slice when mmap is enabled."""
        if self.bin_buffer is not None:
            return self._getitem_mmap(index)

        return self._getitem_file(index)

    def get(self, index: int, offset: int = 0, length: int | None = None) -> np.ndarray:
        """Read a contiguous token range from one sequence.

        Args:
            index: Sequence index.
            offset: First token offset in the sequence.
            length: Number of tokens to read, or all remaining tokens.

        Returns:
            A NumPy view of the requested tokens.
        """
        index_reader = self._require_index()
        sequence_pointer, sequence_length = index_reader[index]
        sequence_length = int(sequence_length)
        read_length = sequence_length - offset if length is None else length
        if offset < 0 or read_length < 0 or offset + read_length > sequence_length:
            raise ValueError(
                f"Token range [{offset}, {offset + read_length}) exceeds sequence length {sequence_length}"
            )

        byte_offset = int(sequence_pointer) + offset * index_reader.dtype.itemsize
        if self.bin_buffer:
            sequence = np.frombuffer(self.bin_buffer, dtype=index_reader.dtype, count=read_length, offset=byte_offset)
        else:
            sequence = np.empty(read_length, dtype=index_reader.dtype)
            with open(self.path_prefix + ".bin", mode="rb", buffering=0) as bin_buffer_file:
                bin_buffer_file.seek(byte_offset)
                bytes_read = bin_buffer_file.readinto(sequence)

            byte_length = read_length * index_reader.dtype.itemsize
            if bytes_read != byte_length:
                raise ValueError(f"Indexed Dataset read returned {bytes_read} bytes; expected {byte_length}")

        return sequence

    @property
    def sequence_lengths(self) -> np.ndarray:
        """Return the token length of every indexed sequence."""
        return self._require_index().sequence_lengths

    @property
    def document_indices(self) -> np.ndarray:
        """Return sequence indices that delimit documents."""
        return self._require_index().document_indices

    def get_document_indices(self) -> np.ndarray:
        """Return sequence indices that delimit documents."""
        return self.document_indices

    def set_document_indices(self, document_indices: np.ndarray) -> None:
        """Replace sequence indices that delimit documents."""
        self._require_index().document_indices = document_indices

    def _require_index(self) -> _IndexReader:
        """Return the initialized index reader."""
        if self.index is None:
            raise ValueError("Indexed Dataset metadata is not initialized")
        return self.index


class S3IndexedDataReader(IndexedDataReader):
    """Cache an immutable S3 prefix's index locally and range-read its token payload."""

    def __init__(self, path_prefix: str, cache_directory: str) -> None:
        # fsspec and its s3fs backend are optional for local Indexed training.
        from fsspec.core import url_to_fs  # pylint: disable=import-outside-toplevel

        self.path_prefix = path_prefix
        self.cache_directory = cache_directory
        self.filesystem, self.object_key = url_to_fs(path_prefix)
        name = hashlib.sha256(path_prefix.encode("utf-8")).hexdigest()
        directory = Path(cache_directory) / "source_indices"
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / f"{name}.idx"
        if not index_path.is_file():
            with self.filesystem.open(self.object_key + ".idx", "rb") as source:
                with atomic_cache_writer(str(index_path)) as destination:
                    shutil.copyfileobj(source, destination)
        self.index = _IndexReader(str(index_path))
        self.bin_buffer = None

    def __getstate__(self) -> tuple[str, str]:
        """Pass source identity to workers without serializing an S3 client."""
        return self.path_prefix, self.cache_directory

    def __setstate__(self, state: tuple[str, str]) -> None:
        """Reopen local metadata and obtain a worker-local S3 client."""
        self.__init__(*state)

    def get(self, index: int, offset: int = 0, length: int | None = None) -> np.ndarray:
        """Fetch the requested token interval with a single byte-range request."""
        pointer, count = self.index[index]
        size = int(count) - offset if length is None else length
        if min(offset, size) < 0 or offset + size > count:
            raise ValueError(f"Token range [{offset}, {offset + size}) exceeds sequence length {count}")
        dtype = self.index.dtype
        start = int(pointer) + offset * dtype.itemsize
        nbytes = size * dtype.itemsize
        payload = self.filesystem.cat_file(self.object_key + ".bin", start=start, end=start + nbytes) if size else b""
        if len(payload) != nbytes:
            raise ValueError(f"Indexed Dataset read returned {len(payload)} bytes; expected {nbytes}")
        return np.frombuffer(payload, dtype=dtype)


class ArrowDataReader:
    """Memory-map one Arrow file, the low-level source of one SFT Dataset."""

    def __init__(self, dataset_path: str) -> None:
        """Open one HF Arrow IPC stream; directory discovery belongs to the builder."""
        path = Path(dataset_path)
        if path.suffix != ".arrow" or not path.is_file():
            raise ValueError("ArrowDataReader requires one .arrow file, not a directory")
        # Keep the HF dependency out of Trainer and bin/idx import paths.
        from datasets import Dataset  # pylint: disable=C0415

        self.dataset = Dataset.from_file(str(path))

    def __len__(self) -> int:
        """Return the number of complete prepared records in this file."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Return source columns for one record, including labels and boundaries."""
        return self.dataset[int(index)]
