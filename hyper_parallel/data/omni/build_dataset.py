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
"""Compose an Online source with the configured Omni transform lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hyper_parallel.data.omni.omni_transform import (
    OmniDataTransform,
    _OmniTransformStrategy,
)
from hyper_parallel.data.online import (
    IterableTransformDataset,
    MappingTransformDataset,
    OnlineDataPath,
    build_online_iterable_source,
    build_online_mapping_source,
)
from hyper_parallel.data.parallel import DataLoaderParallelContext, create_dataloader_parallel_context


def _online_omni_config(
    data_config: Mapping[str, Any], transform: OmniDataTransform | None, training_config: Any,
) -> dict[str, Any]:
    """Validate the shared transform contract and use the training seed for source shuffling."""
    if transform is None:
        raise ValueError("Online Omni Dataset requires a data_transform")

    if not isinstance(transform, OmniDataTransform):
        raise TypeError("Online Omni Dataset transform must be an OmniDataTransform")

    dataset_config = dict(data_config)
    training_seed = training_config.seed if training_config is not None else None
    dataset_config["random_seed"] = 42 if training_seed is None else int(training_seed)
    return dataset_config


def build_online_omni_mapping_dataset(
    *,
    data_config: Mapping[str, Any],
    data_path: OnlineDataPath | None = None,
    transform: OmniDataTransform | None = None,
    training_config: Any = None,
    sampler_type: str = "single",
) -> Any:
    """Build an Online Mapping source and apply its Omni transform lazily.

    Args:
        data_config: Online Mapping source options.
        data_path: Optional local source path, ordered paths, or pre-split
            train/valid/test path mapping.
        transform: Omni sample transform selected by the Trainer.
        training_config: Training plan providing the random seed.
        sampler_type: Mapping sampler policy controlling source-level shuffle.

    Returns:
        A transformed Online Mapping Dataset or train-valid-test tuple.

    Raises:
        TypeError: If transform is not an OmniDataTransform.
        ValueError: If no Omni transform is configured.
    """

    dataset_config = _online_omni_config(data_config, transform, training_config)
    sample_filter = transform.is_valid_sample
    source_dataset = build_online_mapping_source(
        data_path=data_path,
        data_config=dataset_config,
        sample_filter=sample_filter,
        sampler_type=sampler_type,
    )
    transformed_dataset = _OmniMappingDataset.apply(source_dataset, transform)
    return transformed_dataset


def build_online_omni_iterable_dataset(
    *,
    data_config: Mapping[str, Any],
    data_path: OnlineDataPath | None = None,
    transform: OmniDataTransform | None = None,
    dataloader_context: DataLoaderParallelContext | None = None,
    mesh_context: Any = None,
    training_config: Any = None,
) -> IterableTransformDataset | None:
    """Stream Omni candidates and retain the encoding hooks used by the packing loader.

    Args:
        data_config: Online streaming options, including optional weighted sources.
        data_path: Local files or Hub dataset ID for a single training source.
        transform: Omni sample transform selected by the Trainer.
        dataloader_context: Explicit DataLoader ownership and DP sharding policy.
        mesh_context: Runtime mesh used when no explicit context is supplied.
        training_config: Training plan providing the shuffle seed.

    Returns:
        An iterable Omni Dataset, or None on ranks that receive their batches via broadcast.
    """
    dataset_config = _online_omni_config(data_config, transform, training_config)
    if dataloader_context is None and mesh_context is not None:
        dataloader_context = create_dataloader_parallel_context(
            mesh_context, shared_storage=not bool(dataset_config.get("no_shared_storage", False)),
        )
    source_dataset = build_online_iterable_source(
        data_path=data_path,
        data_config=dataset_config,
        dataloader_context=dataloader_context,
        sample_filter=transform.is_valid_sample,
        include_source_path=True,
    )
    return _OmniIterableDataset.apply(source_dataset, transform)


class _OmniEncodingMixin:
    """Share candidate preparation and post-selection encoding across both access modes."""

    def __init__(self, source_dataset: Any, transform: OmniDataTransform) -> None:
        """Build the pre-selection strategy and retain post-selection hooks."""
        self.data_transform = transform
        self._transform_strategy = _OmniTransformStrategy.from_transform(transform)
        super().__init__(source_dataset, self._transform_strategy.prepare_samples)

    def encode_selected_sample(self, sample: Any) -> Any:
        """Finish encoding one sample after packing selection.

        Args:
            sample: Selected candidate or fully encoded sample.
        """
        encoded_sample = self._transform_strategy.encode_selected_sample(sample)
        return encoded_sample

    def encode_batch(self, batch: Any) -> Any:
        """Apply the transform's final batch encoding hook.

        Args:
            batch: Collated packed rows.
        """
        encoded_batch = self.data_transform.encode_batch(batch)
        return encoded_batch


class _OmniMappingDataset(_OmniEncodingMixin, MappingTransformDataset):
    """Apply Omni encoding to indexed records and optional dataset splits."""


class _OmniIterableDataset(_OmniEncodingMixin, IterableTransformDataset):
    """Apply Omni encoding while forwarding epoch and checkpoint state to the stream."""


__all__ = ["build_online_omni_iterable_dataset", "build_online_omni_mapping_dataset"]
