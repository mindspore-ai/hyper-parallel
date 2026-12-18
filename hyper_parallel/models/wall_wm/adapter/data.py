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
"""xDataset preprocessing with one HyperParallel-owned distributed sampler."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset
import yaml

from hyper_parallel.data.batching import FixedBatchDataLoader
from hyper_parallel.data.dit import DiTBatch


class WallWMDataset(Dataset):
    """Keep native sampling pools and collation while HP partitions their indices.

    Args:
        config_path: Original xDataset YAML, with paths relative to data_root.
        data_root: Root for relative dataset, statistics and cache paths.
        repeats: Repeat the global pool, useful for the repository's single episode.
        data_config: Trainer source metadata, consumed by the generic data builder.
        loader_options: Original WALL-WM worker, prefetch and pinned-memory settings.
        **runtime_kwargs: Generic Trainer context; rank partitioning belongs to HP.
    """

    def __init__(self, config_path: str, data_root: str | None = None, repeats: int = 1,
                 data_config: dict | None = None, loader_options: dict | None = None,
                 **runtime_kwargs: Any) -> None:
        """Build the original dataset and its unsharded task-balanced pool."""
        del data_config, runtime_kwargs
        if repeats < 1:
            raise ValueError("WALL-WM dataset repeats must be positive")
        self.loader_options = dict(loader_options or {})
        unknown = self.loader_options.keys() - {"num_workers", "pin_memory", "prefetch_factor"}
        if unknown:
            raise ValueError(f"Unsupported WALL-WM native loader options: {sorted(unknown)}")
        # xDataset is optional for users importing other HyperParallel families.
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset  # pylint: disable=import-outside-toplevel
        path = Path(config_path).expanduser().resolve()
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings = deepcopy(settings)
        base = Path(data_root).expanduser().resolve() if data_root else path.parent
        self._resolve_paths(settings, base)
        cache = settings["dataset"].get("cache", {})
        if cache.get("enabled") and cache.get("dir"):
            # Native caches can contain paths relative to a different working directory.
            identity = hashlib.sha256(str(base).encode("utf-8")).hexdigest()[:12]
            cache["dir"] = str(Path(cache["dir"]) / ("hyper_parallel_" + identity))
        sampler_config = settings["dataset"].setdefault("sampler", {})
        sampler_config.update(num_replicas=1, rank=0)
        if sampler_config.get("type", "default") != "default":
            raise ValueError("WALL-WM currently supports the mapping xDataset sampler only")
        self.native_dataset, self.global_sampler = X2RobotDataset.from_config(settings)
        self.repeats = repeats
        self.set_epoch(0)

    @staticmethod
    def _resolve_paths(value: Any, root: Path) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("path", "stats_file", "dir", "episodes_file", "sources_include") and isinstance(item, str):
                    path = Path(item).expanduser()
                    value[key] = str(path if path.is_absolute() else root / path)
                elif key == "sources_include" and isinstance(item, list):
                    value[key] = [str(root / Path(entry).expanduser()) for entry in item]
                else:
                    WallWMDataset._resolve_paths(item, root)
        elif isinstance(value, list):
            for item in value:
                WallWMDataset._resolve_paths(item, root)

    def set_epoch(self, epoch: int) -> None:
        """Rebuild the unsharded native task-balanced pool for the selected epoch."""
        self.global_sampler.set_epoch(epoch)
        self.indices = list(self.global_sampler)
        if not self.indices:
            raise ValueError("WALL-WM xDataset produced an empty sampling pool")

    def __len__(self) -> int:
        """Return the repeat-expanded global sampling pool size."""
        return len(self.indices) * self.repeats

    def __getitem__(self, index: int) -> Any:
        """Translate an HP-owned pool index to the native frame index."""
        return self.native_dataset[self.indices[index % len(self.indices)]]

    def collate(self, samples: list[Any]) -> dict[str, Any]:
        """Run native epilogue and flow/noise generators, preserving nested batches."""
        # The optional xDataset factory supplies this bound method dynamically.
        collate = getattr(self.native_dataset, "collate_fn")
        return {"data": collate(samples)}


class WallWMCollator:
    """Bind the original dataset's batch processors after Trainer builds data."""

    def bind(self, dataset: WallWMDataset) -> Any:
        """Return the native collator owned by this dataset instance."""
        if not isinstance(dataset, WallWMDataset):
            raise TypeError("WallWMCollator requires WallWMDataset")
        return dataset.collate


def build_dataloader(dataset: WallWMDataset, collate_fn: WallWMCollator,
                     batch_sampler: Any = None, batch_size: int = 1, sampler_type: str = "cyclic",
                     seed: int = 42, num_workers: int = 0, pin_memory: bool = False,
                     drop_last: bool = True, prefetch_factor: int | None = None,
                     **runtime_kwargs: Any) -> FixedBatchDataLoader:
    """Use the HP sampler exactly once with original WALL-WM preprocessing.

    Args:
        dataset: Unsharded task-balanced mapping dataset.
        collate_fn: Binder for the original xDataset epilogue.
        batch_sampler: HP's rank-local sampler, including checkpoint cursor.
        batch_size: Per-rank microbatch size.
        sampler_type: HP epoch policy.
        seed: Worker RNG seed.
        num_workers: Worker count; zero permits exact single-process RNG restore.
        pin_memory: Pin host batches when supported.
        drop_last: Drop partial batches.
        prefetch_factor: Source batches prefetched by each worker.
        **runtime_kwargs: Generic builder metadata.

    Returns:
        A checkpointable HP DataLoader.
    """
    del runtime_kwargs
    loader_options = {"num_workers": num_workers, "pin_memory": pin_memory,
                      "prefetch_factor": prefetch_factor}
    loader_options.update(dataset.loader_options)
    return FixedBatchDataLoader(dataset, batch_sampler=batch_sampler, collate_fn=collate_fn.bind(dataset),
                               batch_size=batch_size, sampler_type=sampler_type, seed=seed,
                               drop_last=drop_last, **loader_options)


class WallWMBatch(DiTBatch):
    """Declare the offline robot-data clock to the generic Trainer configuration."""

    def __init__(self, mesh_context: Any, device: Any, source_type: str = "offline",
                 pp_shared_data: bool = False) -> None:
        """Retain DiT batching and expose the offline source type to configuration."""
        if source_type != "offline":
            raise ValueError("WALL-WM xDataset is an offline mapping source")
        super().__init__(mesh_context, device, pp_shared_data)
