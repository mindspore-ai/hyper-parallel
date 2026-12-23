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
"""Select and combine samples for multimodal packing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.data.constants import DEFAULT_FIELD_PACK_DIMS, PACKING_METADATA_FIELDS
from hyper_parallel.data.dataset_logging import get_dataset_logger

logger = get_dataset_logger(__name__)


class PackingSelector(ABC):
    """Define the pre-packing seam over prepared sample metadata."""

    @abstractmethod
    def get_sample_cost(self, sample: Mapping[str, Any]) -> int:
        """Return the scheduling cost retained with one candidate sample."""
        raise NotImplementedError

    @abstractmethod
    def select_samples_to_pack(
            self,
            samples: Sequence[Mapping[str, Any]],
            token_budget: int,
    ) -> Sequence[int]:
        """Return indices of candidates that form the next packed sequence."""
        raise NotImplementedError


class FirstFitPackingSelector(PackingSelector):
    """Select candidates in source order until the token budget is full."""

    def get_sample_cost(self, sample: Mapping[str, Any]) -> int:
        """Use packing metadata without undercounting already encoded tokens."""
        sample_cost = sample.get("packing_length")

        if sample_cost is None:
            sample_cost = self._get_input_length(sample)

        resolved_cost = int(sample_cost)

        if resolved_cost <= 0:
            raise ValueError("Packing sample cost must be positive")

        if sample.get("packing_length") is not None and sample.get("input_ids") is not None:
            resolved_cost = max(resolved_cost, self._get_input_length(sample))

        return resolved_cost

    def select_samples_to_pack(
            self,
            samples: Sequence[Mapping[str, Any]],
            token_budget: int,
    ) -> Sequence[int]:
        """Select the next ordered first-fit group from the candidate buffer."""

        if not samples:
            raise ValueError("Packing candidate buffer is empty")

        selected_indices = []
        selected_cost = 0
        for sample_index, sample in enumerate(samples):
            sample_cost = self.get_sample_cost(sample)
            sample_fits = selected_cost + sample_cost <= token_budget

            if sample_fits:
                selected_indices.append(sample_index)
                selected_cost += sample_cost

        return selected_indices

    @staticmethod
    def _get_input_length(sample: Mapping[str, Any]) -> int:
        """Derive sequence length from a fully encoded sample."""
        if "input_ids" not in sample:
            raise ValueError("Packing samples must provide packing_length or input_ids")

        return _token_length(sample["input_ids"])


def _token_length(value: Any) -> int:
    """Return the token dimension for encoded tensors and nested sequences."""
    shape = getattr(value, "shape", None)
    if shape:
        return int(shape[-1])
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("Packing token fields must be tensors or sequences")
    if value and isinstance(value[0], Sequence):
        return len(value[0])
    return len(value)


def _document_offsets(sample: Mapping[str, Any], length: int) -> list[int]:
    """Check local boundaries before shifting them into a packed row."""
    boundaries = sample.get("cu_seq_lens")
    if boundaries is None:
        return [0, length]

    offsets = torch.as_tensor(boundaries).reshape(-1).tolist()
    if not offsets or offsets[0] != 0 or offsets[-1] != length:
        raise ValueError("Sample cu_seq_lens must cover the complete input_ids")
    if (any(not isinstance(offset, int) for offset in offsets)
            or any(left >= right for left, right in zip(offsets, offsets[1:]))):
        raise ValueError("Sample cu_seq_lens must contain strictly increasing integer offsets")
    return offsets


@dataclass(frozen=True)
class _PackedRowLayout:
    """Locate both source samples and their documents in a single token coordinate system."""

    sample_starts: tuple[int, ...]
    cu_seq_lens: torch.Tensor

    @classmethod
    def from_samples(cls, samples: Sequence[Mapping[str, Any]]) -> "_PackedRowLayout":
        """Validate token alignment before concatenation can conceal per-sample errors."""
        starts = []
        boundaries = [0]
        device = None
        has_labels = "labels" in samples[0]
        for index, sample in enumerate(samples):
            if "input_ids" not in sample:
                raise ValueError("Every packed sample must contain input_ids")
            tokens = sample["input_ids"]
            length = _token_length(tokens)
            if length <= 0:
                raise ValueError("Packed samples must contain at least one token")
            if has_labels != ("labels" in sample) or (has_labels and _token_length(sample["labels"]) != length):
                raise ValueError(f"Packed sample {index} must provide labels aligned with input_ids")
            if device is None and isinstance(tokens, torch.Tensor):
                device = tokens.device

            start = boundaries[-1]
            starts.append(start)
            offsets = _document_offsets(sample, length)
            boundaries.extend(start + offset for offset in offsets[1:])

        return cls(tuple(starts), torch.tensor(boundaries, dtype=torch.int32, device=device))


class SamplePacker:
    """Combine selected encoded samples into one packed sample."""

    def __init__(self, field_pack_dims: Mapping[str, int] | None = None) -> None:
        """Configure the concatenation dimension of model fields.

        Args:
            field_pack_dims: Optional additions or overrides to the default
                token-last and modality-first field rules.
        """
        self.field_pack_dims = dict(DEFAULT_FIELD_PACK_DIMS)
        if field_pack_dims is not None:
            self.field_pack_dims.update(field_pack_dims)

    def pack_selected_samples(
            self,
            samples: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        """Concatenate one selected group and emit its sequence boundaries."""
        if not samples:
            raise ValueError("samples must contain at least one encoded model sample")

        layout = _PackedRowLayout.from_samples(samples)
        packed_sample = {}
        sample_fields = set()
        for sample in samples:
            sample_fields.update(sample)

        for field in sample_fields:
            if field in PACKING_METADATA_FIELDS:
                continue

            if field.endswith("_token_starts"):
                packed_sample[field] = self._pack_token_starts(field, samples, layout)
                continue

            field_values = []
            for sample in samples:
                if field in sample:
                    field_values.append(sample[field])

            packed_value = self._pack_field(field, field_values)
            packed_sample[field] = packed_value

        packed_sample["cu_seq_lens"] = layout.cu_seq_lens
        return packed_sample

    def _pack_field(self, field: str, values: Sequence[Any]) -> Any:
        """Pack one field using its configured or inferred leading dimension."""
        if not values:
            raise ValueError(f"Cannot pack empty field {field!r}")

        pack_dim = self.field_pack_dims.get(field, 0)
        if all(isinstance(value, torch.Tensor) for value in values):
            packed_value = torch.cat(values, dim=pack_dim)
            return packed_value

        if field in self.field_pack_dims:
            tensor_values = []
            for value in values:
                tensor_values.append(torch.as_tensor(value))
            packed_value = torch.cat(tensor_values, dim=pack_dim)
            return packed_value

        if all(isinstance(value, Sequence) and not isinstance(value, (str, bytes)) for value in values):
            packed_items = []
            for value in values:
                packed_items.extend(value)
            return packed_items

        if len(values) == 1:
            return values[0]

        raise TypeError(f"Field {field!r} requires a model-specific SamplePacker rule")

    @staticmethod
    def _pack_token_starts(
            field: str,
            samples: Sequence[Mapping[str, Any]],
            layout: _PackedRowLayout,
    ) -> torch.Tensor:
        """Move sample-local modality starts into the packed token coordinate."""
        packed_starts = [
            torch.as_tensor(sample[field]) + start
            for sample, start in zip(samples, layout.sample_starts) if field in sample
        ]
        return torch.cat(packed_starts, dim=0)


__all__ = ["FirstFitPackingSelector", "PackingSelector", "SamplePacker"]
