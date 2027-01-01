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
"""Query fixed GPT record costs from the sample index before reading token payloads."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from hyper_parallel.data.distributed.schema import SampleMetadata
from hyper_parallel.data.offline.blended_dataset import BlendedDataset
from hyper_parallel.data.offline.dataset import GPTDataset


def _record_costs(dataset: GPTDataset, indices: Sequence[int]) -> list[SampleMetadata]:
    """Compute causal pairs for the requested slices, excluding the extra label token."""
    tokens = int(dataset.config.sequence_length)
    positions = dataset.shuffle_index[np.asarray(indices, dtype=np.int64)].astype(np.int64, copy=False)
    starts = dataset.sample_index[positions]
    ends = dataset.sample_index[positions + 1]
    return _slice_costs(dataset, tokens, starts, ends)


def _slice_costs(dataset: GPTDataset, tokens: int, starts: np.ndarray, ends: np.ndarray) -> list[SampleMetadata]:
    """Account for both partial documents at the endpoints and whole documents in the middle."""
    sizes = dataset.dataset.sequence_lengths
    result = []
    for (first, start), (last, end) in zip(starts.tolist(), ends.tolist(), strict=True):
        if first == last:
            length = end - start
            squares, count = length * length, 1
        else:
            lengths = sizes[dataset.document_index[first:last + 1]].astype(np.int64)
            lengths[0] -= start
            lengths[-1] = end
            length = int(lengths.sum())
            squares = int(lengths @ lengths)
            count = int(np.count_nonzero(lengths))
        if length != tokens:
            raise ValueError("Index-only packed costs require full GPT records without token padding")
        result.append(SampleMetadata(pack_tokens=tokens, features={
            "P": tokens, "D": 0, "causal_pairs": (squares + tokens) // 2, "document_count": count,
        }))
    return result


class IndexedGPTMetadata:
    """Read sample boundaries in sampler order, including repeated and blended occurrences."""

    def __init__(self, dataset: GPTDataset | BlendedDataset) -> None:
        """Keep the existing index mappings without materializing a corpus-sized score table.

        Args:
            dataset: Native, eagerly indexed GPT dataset or a weighted blend of such datasets.
        """
        self.dataset = dataset
        datasets = (dataset,) if isinstance(dataset, GPTDataset) else dataset.datasets
        for source in datasets:
            if not source.config.inter_document_masking:
                raise ValueError("Index-only packed costs require inter_document_masking=True")
            tokens = int(source.config.sequence_length)
            if tokens <= 0 or tokens > np.iinfo(np.int32).max:
                raise ValueError("GPT packed length must fit positive int32 offsets")
            # Only the last unshuffled sample can be incomplete in the native GPT index.
            # Reject it on all readers before one reader can enter a collective without its peers.
            if len(source):
                _slice_costs(source, tokens, source.sample_index[-2:-1], source.sample_index[-1:])

    def __len__(self) -> int:
        """Return the number of logical records in the aligned dataset."""
        return len(self.dataset)

    def __getitem__(self, index: int) -> SampleMetadata:
        """Return the metadata of a single logical record."""
        return self.get_metadata_batch((index,))[0]

    def get_metadata_batch(self, indices: Sequence[int]) -> list[SampleMetadata]:
        """Score a planning window while preserving each sample occurrence.

        Args:
            indices: Logical dataset positions in the sampler window.

        Returns:
            One packed causal score per requested position.
        """
        if isinstance(self.dataset, GPTDataset):
            return _record_costs(self.dataset, indices)
        grouped = defaultdict(list)
        for slot, index in enumerate(indices):
            source = int(self.dataset.dataset_index[index])
            grouped[source].append((slot, int(self.dataset.dataset_sample_index[index])))
        result = {}
        for source, requests in grouped.items():
            slots, selected = zip(*requests)
            values = _record_costs(self.dataset.datasets[source], selected)
            result.update(zip(slots, values, strict=True))
        return [result[i] for i in range(len(indices))]


def packed_index_metadata(dataset: Any) -> IndexedGPTMetadata | None:
    """Select only native GPT mappings whose shuffle and sample tables describe the final records.

    Args:
        dataset: Reader-local dataset without a user-supplied metadata provider.
    """
    # Subclasses may transform the record after the native index lookup.
    if dataset.__class__ is GPTDataset:
        return IndexedGPTMetadata(dataset)
    if dataset.__class__ is BlendedDataset and all(child.__class__ is GPTDataset for child in dataset.datasets):
        return IndexedGPTMetadata(dataset)
    return None
