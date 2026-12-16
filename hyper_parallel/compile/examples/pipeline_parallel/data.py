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
"""Synthetic next-token data targets for the pipeline-parallel example.

The pipeline demo only needs a stable batch to exercise graph slicing, so it
plugs deterministic dataset / collator / get-batch targets into the same
``TrainerConfig`` extension points the production text stack uses.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.utils.data import Dataset, default_collate

__all__ = [
    "SyntheticTextDataset",
    "build_dataset",
    "build_collate_fn",
    "build_get_batch",
]


class SyntheticTextDataset(Dataset):
    """Deterministic per-index next-token-prediction batches without on-disk data.

    Each logical index yields its own reproducible sample (``seed + index``) so a
    data-parallel run sees *different* data on each replica. A single constant
    sample would let every DP replica compute identical gradients, so a missing
    gradient reduction would go undetected; distinct per-index data makes DP
    gradient synchronization observable in multi-card tests.
    """

    def __init__(
        self, vocab_size: int, seq_length: int, num_samples: int, seed: int = 42
    ) -> None:
        """Record the synthetic sample layout and per-index seed base."""
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.num_samples = num_samples
        self.seed = seed

    def __len__(self) -> int:
        """Return the number of synthetic samples."""
        return self.num_samples

    def __getitem__(self, index: int) -> dict:
        """Return the deterministic sample for ``index``."""
        generator = torch.Generator().manual_seed(self.seed + int(index))
        input_ids = torch.randint(
            0, self.vocab_size, (self.seq_length,), generator=generator
        )
        return {"input_ids": input_ids, "labels": input_ids.clone()}


def build_dataset(
    *,
    vocab_size: int,
    data_config: dict[str, Any],
    num_samples: int,
    seed: int = 42,
    mesh_context: Any = None,
    training_config: Any = None,
    transform: Any = None,
    tokenizer: Any = None,
    **kwargs: Any,
) -> SyntheticTextDataset:
    """YAML ``dataset`` target: build the synthetic mapping Dataset."""
    del mesh_context, training_config, transform, tokenizer, kwargs
    return SyntheticTextDataset(
        vocab_size=vocab_size,
        seq_length=data_config["max_seq_len"],
        num_samples=num_samples,
        seed=seed,
    )


def build_collate_fn(*, mesh_context: Any = None, **kwargs: Any) -> Callable:
    """YAML ``dataloader.collate_fn`` target: return the default collator."""
    del mesh_context, kwargs
    return default_collate


class SyntheticGetBatch:
    """Build one step's ``(model_inputs, loss_inputs)`` from a collated batch."""

    def __init__(self, device: Any = None) -> None:
        """Record the device that every batch tensor is placed on."""
        self.device = device

    def __call__(self, data_iterator: Any) -> tuple[dict, dict]:
        """Fetch one batch and split model-facing from loss-only inputs."""
        batch = next(data_iterator)
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        if self.device is not None:
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
        return (
            {"input_ids": input_ids, "labels": labels},
            {"labels": labels},
        )


def build_get_batch(
    *,
    mesh_context: Any = None,
    device: Any = None,
    tokenizer: Any = None,
    data_config: Any = None,
    pp_shared_data: bool = False,
    **kwargs: Any,
) -> SyntheticGetBatch:
    """YAML ``dataloader.get_batch`` target: build the get-batch runtime."""
    del mesh_context, tokenizer, data_config, pp_shared_data, kwargs
    return SyntheticGetBatch(device=device)
