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
"""Lazy parquet dataset for EmiliaDuplex full-duplex training.

Each row embeds a whole stereo FLAC conversation (tens to hundreds of MiB in
raw PCM), so the dataset keeps only row locations in memory and loads one
row group at a time. The parquet format follows
``EmiliaDuplex/data/qa/p000/training-*.parquet``: audio bytes plus
``turns``, ``timeline_slots``, ``yield_labels`` and the 80 ms clock fields.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


class EmiliaDuplexParquetDataset(Dataset):
    """Map-style, row-group-cached dataset over EmiliaDuplex parquet shards."""

    def __init__(
            self, data_path: str | os.PathLike[str], transform: Any = None,
            max_samples: int | None = None,
    ) -> None:
        """Index valid aligned rows without loading audio bytes."""
        if transform is None:
            raise ValueError("EmiliaDuplexParquetDataset requires a sample transform")
        self.transform = transform
        self._entries: list[tuple[str, int]] = []
        self._pf_cache: dict[str, Any] = {}
        self._rg_cache: dict[tuple[str, int], Any] = {}
        for path in self._discover_files(Path(data_path)):
            self._index_file(path)
        if max_samples is not None:
            self._entries = self._entries[: int(max_samples)]
        if not self._entries:
            raise ValueError(f"no valid EmiliaDuplex rows found under {data_path}")

    @staticmethod
    def _discover_files(root: Path) -> list[Path]:
        """Resolve a parquet file, directory, or comma-free path list."""
        if root.is_file():
            return [root]
        if not root.is_dir():
            raise FileNotFoundError(f"EmiliaDuplex data path does not exist: {root}")
        files = sorted(root.glob("*.parquet"))
        if not files:
            files = sorted(root.rglob("*.parquet"))
        return files

    def _index_file(self, path: Path) -> None:
        """Record valid aligned rows using only the lightweight clock columns."""
        import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
        parquet = pq.ParquetFile(path)
        names = set(parquet.schema_arrow.names)
        if "audio" not in names:
            return
        wanted = [name for name in ("timing_status", "sampling_weight", "training_clock_frames")
                  if name in names]
        count = parquet.metadata.num_rows
        table = pq.read_table(path, columns=wanted) if wanted else None
        timing = self._column(table, "timing_status", wanted, count, None)
        weight = self._column(table, "sampling_weight", wanted, count, 1.0)
        clock = self._column(table, "training_clock_frames", wanted, count, 1)
        for index in range(count):
            if self._row_is_valid(timing[index], weight[index], clock[index]):
                self._entries.append((str(path), index))

    @staticmethod
    def _column(table: Any, name: str, wanted: list[str], count: int, default: Any) -> list[Any]:
        """Return one lightweight table column as Python values."""
        if table is not None and name in wanted:
            return table.column(name).to_pylist()
        return [default] * count

    @staticmethod
    def _row_is_valid(timing: Any, weight: Any, clock: Any) -> bool:
        """Filter a row using the aligned-clock and sampling-weight contract."""
        if timing not in (None, "training_aligned"):
            return False
        if weight is None or float(weight) <= 0:
            return False
        return clock is not None

    def __len__(self) -> int:
        """Return the number of valid aligned rows."""
        return len(self._entries)

    def _open_file(self, path: str):
        """Open and cache one parquet file handle per process."""
        if path not in self._pf_cache:
            import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
            self._pf_cache[path] = pq.ParquetFile(path)
        return self._pf_cache[path]

    def _row_group(self, path: str, row_index: int) -> tuple[int, int]:
        """Map a file-global row index to ``(row_group, row_in_group)``."""
        parquet = self._open_file(path)
        remaining = row_index
        for rg_index in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(rg_index).num_rows
            if remaining < count:
                return rg_index, remaining
            remaining -= count
        raise IndexError(f"row index {row_index} out of range for {path}")

    def _read_row(self, path: str, row_index: int) -> dict[str, Any]:
        """Read one row, caching the last loaded row group for sequential access."""
        rg_index, row_in_group = self._row_group(path, row_index)
        cache_key = (path, rg_index)
        if cache_key not in self._rg_cache:
            # Keep only one row group per file to bound memory on long epochs.
            for key in [item for item in self._rg_cache if item[0] == path]:
                del self._rg_cache[key]
            self._rg_cache[cache_key] = self._open_file(path).read_row_group(rg_index)
        return self._rg_cache[cache_key].slice(row_in_group, 1).to_pylist()[0]

    def __getitem__(self, index: int) -> Any:
        """Load and transform one conversation row."""
        path, row_index = self._entries[index]
        row = self._read_row(path, row_index)
        return self.transform.encode_sample(row)


def build_emilia_duplex_parquet_dataset(
        *, data_path: str | os.PathLike[str] | None = None, transform: Any = None,
        data_config: Mapping[str, Any] | None = None, max_samples: int | None = None,
        **kwargs: Any,
) -> EmiliaDuplexParquetDataset:
    """Build the lazy EmiliaDuplex dataset for the VLMTrainer dataset target."""
    del kwargs
    if data_path is None:
        raise ValueError("dataset.data_path must point to an EmiliaDuplex parquet shard or directory")
    if max_samples is None and data_config is not None:
        max_samples = data_config.get("max_samples")
    return EmiliaDuplexParquetDataset(data_path, transform=transform, max_samples=max_samples)


__all__ = ["EmiliaDuplexParquetDataset", "build_emilia_duplex_parquet_dataset"]
