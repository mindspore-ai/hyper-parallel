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
"""Read offline-packed Arrow records with explicit independent sequence boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset, load_from_disk
import numpy as np
import torch

from hyper_parallel.data.batching.runtime_input import IndexedBoundaryResolver
from hyper_parallel.data.distributed import SampleMetadata, TensorFieldSpec, packed_causal_metadata_from_offsets


class _PackMetadata:
    """Read only document offsets through the same logical dataset index as the payload."""

    def __init__(self, records: Dataset, length: int) -> None:
        self._offsets = records.select_columns(["cu_seqlens"]).with_format(None)
        self._length = length

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, index: int) -> SampleMetadata:
        return self.get_metadata_batch((index,))[0]

    def get_metadata_batch(self, indices: Sequence[int]) -> list[SampleMetadata]:
        """Select one planning window without bypassing a saved dataset index mapping.

        Args:
            indices: Dataset indices in sampler order, including repeated occurrences.

        Returns:
            One full-record score per occurrence.
        """
        offsets = self._offsets[list(indices)]["cu_seqlens"]
        return [packed_causal_metadata_from_offsets(row, self._length) for row in offsets]


class PackedTextDataset:
    """Expose pre-shifted token targets and boundaries for native sequence repacking."""

    def __init__(
            self,
            data_path: str | Path,
            sequence_length: int,
            data_config: Mapping[str, Any] | None = None,
            **_: Any,
    ) -> None:
        """Open a Hugging Face Dataset saved with ``save_to_disk``.

        Args:
            data_path: Saved Dataset directory containing input_ids, labels and cu_seqlens.
            sequence_length: Maximum packed record length and target packing capacity.
            data_config: Options consumed by the shared Trainer's native sampler loader.
        """
        self._records = load_from_disk(str(data_path))
        if not isinstance(self._records, Dataset):
            raise ValueError("Packed data_path must select one Dataset, not a DatasetDict")
        required = {"input_ids", "labels", "cu_seqlens"}
        if not required.issubset(self._records.column_names):
            raise ValueError(f"Packed Dataset requires columns {sorted(required)}")
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        # Keep logical dataset indexing and avoid a Python object per token in both DP modes.
        self._records = self._records.with_format("numpy", columns=sorted(required))
        self._sequence_length = sequence_length
        self.data_config = dict(data_config or {})

    @property
    def metadata(self) -> _PackMetadata:
        """Expose full-pack costs for optional metadata-only DP planning."""
        return _PackMetadata(self._records, self._sequence_length)

    def __len__(self) -> int:
        """Return the original packed-record count used by the native sampler."""
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """Read one complete record without changing labels or sequence boundaries.

        Args:
            index: Original packed-record index selected by the native sampler.

        Returns:
            Arrays in the shared packed-text field format.
        """
        record = self._records[int(index)]
        input_ids = np.asarray(record["input_ids"], dtype=np.int64)
        labels = np.asarray(record["labels"], dtype=np.int64)
        if input_ids.ndim != 1 or not 0 < input_ids.size <= self._sequence_length:
            raise ValueError("Packed record must be a nonempty vector within sequence_length")
        if labels.shape != input_ids.shape:
            raise ValueError("Packed labels must align with input_ids")
        return {
            "input_ids": input_ids,
            "labels": labels,
            "cu_seq_lens": np.asarray(record["cu_seqlens"]),
        }


class FullPackCollator:
    """Stack full records and retain one compact vector of host document offsets."""

    def __init__(self, max_seq_len: int) -> None:
        """Declare the packed batch for the shared distributed loader.

        Args:
            max_seq_len: Exact token count required of every record.
        """
        self.length = max_seq_len
        self.model_batch_spec = {
            "input_ids": TensorFieldSpec((None, max_seq_len), torch.int64),
            "labels": TensorFieldSpec((None, max_seq_len), torch.int64),
            "cu_seq_lens": TensorFieldSpec((None,), torch.int32, "cpu"),
        }

    def __call__(self, samples: list[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate equal-length records without changing the logical row count.

        Args:
            samples: Nonempty list of packed records with pre-shifted labels.

        Returns:
            Batch-major token fields and global cumulative document offsets.
        """
        if not samples:
            raise ValueError("FullPackCollator requires at least one record")
        batch = {}
        for name in ("input_ids", "labels"):
            rows = [torch.as_tensor(sample[name], dtype=torch.long) for sample in samples]
            if any(row.shape != (self.length,) for row in rows):
                raise ValueError(f"{name} must contain exactly {self.length} real tokens per record")
            batch[name] = rows[0].unsqueeze(0) if len(rows) == 1 else torch.stack(rows)
        batch["cu_seq_lens"] = IndexedBoundaryResolver(None).resolve({
            "input_ids": batch["input_ids"],
            "cu_seq_lens": [sample["cu_seq_lens"] for sample in samples],
        })
        return batch
