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
"""Candidate buffering and finalization used by dynamic DataLoaders."""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hyper_parallel.data.sample_layout import SampleRef, attach_ref, carry_layout, token_length
from hyper_parallel.data.batching.packing import (
    FirstFitPackingSelector,
    PackingSelector,
    SamplePacker,
)


@dataclass(frozen=True)
class Candidate:
    """Keep the payload, planning cost and optional replay coordinate together."""

    sample: Mapping[str, Any]
    cost: int
    replay: tuple[Any, int] | None = None


@dataclass
class BaseCandidateBuffer(ABC):
    """Store candidates and expose the next selected sample group."""

    token_budget: int
    min_buffered_samples: int
    buffer: list[Candidate] = field(default_factory=list, init=False)
    buffer_token_count: int = field(default=0, init=False)
    skipped_oversized_samples: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Validate the candidate-buffer limits."""
        if self.token_budget <= 0:
            raise ValueError("token_budget must be positive")

        if self.min_buffered_samples <= 0:
            raise ValueError("min_buffered_samples must be positive")

    @abstractmethod
    def candidate_cost(self, model_sample: Mapping[str, Any]) -> int:
        """Attach the scheduling cost used to select this sample."""
        raise NotImplementedError

    def put_item(self, model_sample: Mapping[str, Any], output_index_entry: Any | None = None) -> None:
        """Append one candidate and its optional checkpoint replay index."""
        cost = self.candidate_cost(model_sample)

        if cost > self.token_budget:
            self.skipped_oversized_samples += 1
            return

        self.buffer.append(Candidate(model_sample, cost, output_index_entry))
        self.buffer_token_count += cost

    def take(self, indices: Sequence[int]) -> list[Mapping[str, Any]]:
        """Remove selected entries atomically, preserving selector and remainder order."""
        selected = [self.buffer[index] for index in indices]
        cost = sum(entry.cost for entry in selected)
        if cost > self.token_budget:
            raise ValueError("PackingSelector selected more tokens than the per-row token_budget")
        used = set(indices)
        self.buffer = [entry for index, entry in enumerate(self.buffer) if index not in used]
        self.buffer_token_count -= cost
        return [entry.sample for entry in selected]

    def is_ready_for_micro_batch(self, batch_size: int = 1) -> bool:
        """Wait until the buffer can supply B bounded rows without a partial-batch checkpoint."""
        enough_samples = len(self.buffer) >= self.min_buffered_samples
        enough_tokens = self.buffer_token_count >= batch_size * self.token_budget
        is_ready = enough_samples and enough_tokens
        return is_ready

    @abstractmethod
    def get_micro_batch(self) -> list[Mapping[str, Any]]:
        """Select and remove the next sample group."""
        raise NotImplementedError

    def empty(self) -> bool:
        """Return whether no candidates remain."""
        is_empty = not self.buffer
        return is_empty


@dataclass
class TokenBudgetCandidateBuffer(BaseCandidateBuffer):
    """Select encoded samples in source order within one token budget."""

    def candidate_cost(self, model_sample: Mapping[str, Any]) -> int:
        """Attach the encoded token length to one candidate."""
        sample_length = token_length(model_sample["input_ids"])

        if sample_length <= 0:
            raise ValueError("Dynamic batching samples must contain at least one token")

        return sample_length

    def get_micro_batch(self) -> list[Mapping[str, Any]]:
        """Select fitting candidates and retain the remainder."""

        if not self.buffer:
            raise ValueError("Dynamic token buffer is empty")

        selected = []
        available = self.token_budget
        for index, entry in enumerate(self.buffer):
            if entry.cost <= available:
                selected.append(index)
                available -= entry.cost
        return self.take(selected)


@dataclass
class PackingCandidateBuffer(BaseCandidateBuffer):
    """Delegate candidate-group selection to a configured packing strategy."""

    packing_selector: PackingSelector

    def candidate_cost(self, model_sample: Mapping[str, Any]) -> int:
        """Attach selector-defined scheduling cost to one candidate."""
        return self.packing_selector.get_sample_cost(model_sample)

    def get_micro_batch(self) -> list[Mapping[str, Any]]:
        """Select and remove the next candidate group."""

        if not self.buffer:
            raise ValueError("Packing candidate buffer is empty")

        candidates = [entry.sample for entry in self.buffer]
        selected = self.packing_selector.select_samples_to_pack(candidates, self.token_budget)
        return self.take(self._validate_selected_indices(selected))

    def _validate_selected_indices(self, selected_indices: Sequence[int]) -> list[int]:
        """Validate selector output before mutating the candidate buffer."""
        resolved_indices = []

        for selected_index in selected_indices:
            if isinstance(selected_index, bool):
                raise TypeError("PackingSelector indices must be integers")

            try:
                resolved_index = operator.index(selected_index)
            except TypeError as exc:
                raise TypeError("PackingSelector indices must be integers") from exc

            if resolved_index < 0 or resolved_index >= len(self.buffer):
                raise IndexError("PackingSelector returned an out-of-range candidate index")

            resolved_indices.append(resolved_index)

        if not resolved_indices:
            raise ValueError("PackingSelector must select at least one candidate")

        if len(set(resolved_indices)) != len(resolved_indices):
            raise ValueError("PackingSelector must not select a candidate more than once")

        return resolved_indices


def _normalize_source_samples(source_item: Any) -> list[Mapping[str, Any]]:
    """Normalize one source output into its ordered model samples."""

    if isinstance(source_item, Mapping):
        model_samples = [source_item]
        return model_samples

    if isinstance(source_item, Sequence) and not isinstance(source_item, (str, bytes)):
        model_samples = []

        for model_sample in source_item:
            if not isinstance(model_sample, Mapping):
                raise ValueError("Every dynamic source sample must be a mapping")

            model_samples.append(model_sample)
        return model_samples

    raise ValueError("A dynamic source item must be a mapping or a sequence of mappings")


def _restore_index_buffer(
        source_dataset: Any,
        saved_buffer: Sequence[Any],
        candidate_buffer: BaseCandidateBuffer,
) -> list[Candidate]:
    """Rebuild buffered samples from their output and sample indices."""
    restored_buffer = []
    cached_output_index: Any = object()
    cached_model_samples: list[Mapping[str, Any]] = []

    for output_index_entry in saved_buffer:
        output_index, sample_index = output_index_entry
        resolved_sample_index = operator.index(sample_index)

        if resolved_sample_index < 0:
            raise ValueError("Buffered sample index must be a non-negative integer")

        if output_index != cached_output_index:
            restored_item = source_dataset.get_item(output_index)
            cached_model_samples = _normalize_source_samples(restored_item)
            cached_output_index = output_index

        try:
            model_sample = cached_model_samples[resolved_sample_index]
        except IndexError as exc:
            raise ValueError(
                f"Buffered sample index {resolved_sample_index} is out of range "
                f"for output index {output_index!r}"
            ) from exc

        model_sample = attach_ref(model_sample, SampleRef(output_index, resolved_sample_index))
        cost = candidate_buffer.candidate_cost(model_sample)
        restored_buffer.append(Candidate(model_sample, cost, output_index_entry))

    return restored_buffer


class MappingReplayDataset:
    """Read expanded Mapping outputs and optionally attach their stable replay indices."""

    def __init__(self, dataset: Any, *, output_index_for_resume: bool = True) -> None:
        """Store the mapping Dataset used to reconstruct buffered samples."""
        self.dataset = dataset
        self.output_index_for_resume = output_index_for_resume
        self._read_item = dataset.get_item if hasattr(dataset, "get_item") else dataset.__getitem__

        # Preserve optional source state hooks without forwarding vectorized reads that bypass expansion.
        for name in ("set_epoch", "state_dict", "load_state_dict"):
            if hasattr(dataset, name):
                setattr(self, name, getattr(dataset, name))

    def __len__(self) -> int:
        """Return the wrapped Dataset length."""
        dataset_length = len(self.dataset)
        return dataset_length

    def __getitem__(self, index: int) -> Any:
        """Return expanded samples, with a replay index only in index-checkpoint mode."""
        source_item = self.get_item(index)

        if self.output_index_for_resume:
            source_item = (source_item, index)

        return source_item

    def get_item(self, index: Any) -> Any:
        """Rebuild one source item without advancing the source iterator."""
        resolved_index = operator.index(index)
        source_item = self._read_item(resolved_index)
        if self.output_index_for_resume:
            return source_item
        if isinstance(source_item, Mapping):
            return attach_ref(source_item, SampleRef(resolved_index))
        return [attach_ref(item, SampleRef(resolved_index, part))
                for part, item in enumerate(_normalize_source_samples(source_item))]


class IndexReplayCheckpoint:
    """Checkpoint candidates as compact mapping Dataset replay indices."""

    save_by_idx = True

    def __init__(self, source_dataset: Any) -> None:
        """Store a Dataset that emits source items with stable replay indices."""
        self.source_dataset = source_dataset

    @staticmethod
    def supports(dataset: Any) -> bool:
        """Return whether an iterable Dataset supports index replay."""
        get_item = getattr(dataset, "get_item", None)
        supports_index_replay = callable(get_item) and hasattr(dataset, "output_index_for_resume")
        return supports_index_replay

    @staticmethod
    def put_source_item(source_item: Any, candidate_buffer: BaseCandidateBuffer) -> None:
        """Append an indexed source item and retain each sample index."""
        model_samples_item, output_index = source_item
        model_samples = _normalize_source_samples(model_samples_item)

        for sample_index, model_sample in enumerate(model_samples):
            selected = attach_ref(model_sample, SampleRef(output_index, sample_index))
            candidate_buffer.put_item(selected, (output_index, sample_index))

    @staticmethod
    def get_buffer_state(candidate_buffer: BaseCandidateBuffer) -> list[Any]:
        """Return replay indices for buffered model samples."""
        indices = [entry.replay for entry in candidate_buffer.buffer]
        if any(index is None for index in indices):
            raise RuntimeError("Index-buffer checkpoint requires a replay key for every buffered sample")
        return indices

    def restore_buffer(
            self,
            saved_buffer: Sequence[Any],
            saved_by_idx: bool,
            candidate_buffer: BaseCandidateBuffer,
    ) -> list[Candidate]:
        """Rebuild buffered samples from their replay indices."""
        if not saved_by_idx:
            if saved_buffer:
                raise ValueError("save_by_idx=True cannot restore a checkpoint containing full samples")

            return []

        return _restore_index_buffer(self.source_dataset, saved_buffer, candidate_buffer)


class FullSampleCheckpoint:
    """Checkpoint full candidate samples alongside the source state."""

    save_by_idx = False

    def __init__(self, dataset: Any, replay_dataset: Any | None = None) -> None:
        """Retain the source Dataset and optional mapping replay Dataset."""
        self.source_dataset = dataset
        self.replay_dataset = replay_dataset

    @staticmethod
    def put_source_item(source_item: Any, candidate_buffer: BaseCandidateBuffer) -> None:
        """Append one streaming source item to the candidate buffer."""
        model_samples = _normalize_source_samples(source_item)

        for model_sample in model_samples:
            candidate_buffer.put_item(model_sample)

    @staticmethod
    def get_buffer_state(candidate_buffer: BaseCandidateBuffer) -> list[Any]:
        """Return full samples already pulled beyond the source cursor."""
        return [(dict(entry.sample), entry.cost) for entry in candidate_buffer.buffer]

    def restore_buffer(
            self,
            saved_buffer: Sequence[Any],
            saved_by_idx: bool,
            candidate_buffer: BaseCandidateBuffer,
    ) -> list[Candidate]:
        """Restore full samples or an earlier index-buffer checkpoint."""
        if saved_by_idx:
            if saved_buffer and self.replay_dataset is None:
                raise ValueError("An index-buffer checkpoint requires a replayable Dataset")

            return _restore_index_buffer(self.replay_dataset, saved_buffer, candidate_buffer)

        return [Candidate(sample, cost) for sample, cost in saved_buffer]


class _BatchPipeline(ABC):
    """Define candidate selection and finalization for one dynamic Loader."""

    @abstractmethod
    def build_candidate_buffer(
            self,
            *,
            token_budget: int,
            min_buffered_samples: int,
    ) -> BaseCandidateBuffer:
        """Build the candidate buffer used by this pipeline."""
        raise NotImplementedError

    @abstractmethod
    def finalize_selected_samples(
            self,
            selected_samples: Sequence[Mapping[str, Any]],
    ) -> Sequence[Mapping[str, Any]]:
        """Finish selected samples before final collation."""
        raise NotImplementedError

    def encode_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Apply an optional final batch encoding stage."""
        return batch


class _TokenBatchPipeline(_BatchPipeline):
    """Build batches directly from fully encoded token samples."""

    def __init__(self) -> None:
        """Reuse the packing policy across rows and batches."""
        self.packer = SamplePacker()

    def build_candidate_buffer(
            self,
            *,
            token_budget: int,
            min_buffered_samples: int,
    ) -> BaseCandidateBuffer:
        """Build the token-budget candidate buffer."""
        candidate_buffer = TokenBudgetCandidateBuffer(
            token_budget=token_budget,
            min_buffered_samples=min_buffered_samples,
        )
        return candidate_buffer

    def finalize_selected_samples(
            self,
            selected_samples: Sequence[Mapping[str, Any]],
    ) -> Sequence[Mapping[str, Any]]:
        """Pack one row using the same field and boundary rules as Omni."""
        packed_sample = self.packer.pack_selected_samples(selected_samples)
        packed_samples = [packed_sample]
        return packed_samples


@dataclass(frozen=True)
class _OmniPackingPipeline(_BatchPipeline):
    """Compose selection, selected-sample encoding, packing, and batch encoding."""

    selector: PackingSelector
    selected_sample_encoder: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    packer: SamplePacker
    batch_encoder: Callable[[Mapping[str, Any]], Mapping[str, Any]]

    @classmethod
    def from_dataset(cls, dataset: Any) -> "_OmniPackingPipeline":
        """Build the packing pipeline from one normalized Omni Dataset interface."""
        # Hook—a criterion used to select data objects; this criterion can be extended to support load balancing.
        selector = getattr(dataset, "packing_selector", None)

        if selector is None:
            selector = FirstFitPackingSelector()

        if not isinstance(selector, PackingSelector):
            raise TypeError("dataset.packing_selector must implement PackingSelector")

        # This is a hook function used to package data into different fields;
        # you need to verify that the keyword mappings match.
        packer = getattr(dataset, "sample_packer", None)

        if packer is None:
            packer = SamplePacker()

        if not isinstance(packer, SamplePacker):
            raise TypeError("dataset.sample_packer must implement SamplePacker")

        packing_pipeline = cls(
            selector=selector,
            selected_sample_encoder=dataset.encode_selected_sample,
            packer=packer,
            batch_encoder=dataset.encode_batch,
        )
        return packing_pipeline

    def build_candidate_buffer(
            self,
            *,
            token_budget: int,
            min_buffered_samples: int,
    ) -> BaseCandidateBuffer:
        """Build candidate selection around the composed selector."""
        candidate_buffer = PackingCandidateBuffer(
            token_budget=token_budget,
            min_buffered_samples=min_buffered_samples,
            packing_selector=self.selector,
        )
        return candidate_buffer

    def finalize_selected_samples(
            self,
            selected_samples: Sequence[Mapping[str, Any]],
    ) -> Sequence[Mapping[str, Any]]:
        """Encode and pack one selected sample group."""
        encoded_samples = []

        for selected_sample in selected_samples:
            encoded_sample = self.selected_sample_encoder(selected_sample)

            if not isinstance(encoded_sample, Mapping):
                raise TypeError("postencode_sample must return a mapping")

            encoded_samples.append(carry_layout(selected_sample, encoded_sample))

        packed_sample = self.packer.pack_selected_samples(encoded_samples)

        if not isinstance(packed_sample, Mapping):
            raise TypeError("SamplePacker must return one mapping")

        packed_samples = [packed_sample]
        return packed_samples

    def encode_batch(self, batch: Mapping[str, Any]) -> Mapping[str, Any]:
        """Apply the composed final batch encoder."""
        encoded_batch = self.batch_encoder(batch)
        # A custom encoder replacing token rows owns the resulting coordinates.
        if encoded_batch.get("input_ids") is not batch.get("input_ids"):
            return encoded_batch
        return carry_layout(batch, encoded_batch)


__all__ = [
    "BaseCandidateBuffer",
    "FullSampleCheckpoint",
    "IndexReplayCheckpoint",
    "MappingReplayDataset",
    "PackingCandidateBuffer",
    "TokenBudgetCandidateBuffer",
]
