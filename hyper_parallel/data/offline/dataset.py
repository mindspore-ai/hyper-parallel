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
"""Runtime Dataset types selected by the indexed pretraining builder."""

from __future__ import annotations

import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.random import RandomState

from hyper_parallel.data.constants import IGNORE_INDEX, PAD_TOKEN_ID
from hyper_parallel.data.sample_layout import BatchLayout, RowLayout, SampleRef, TokenData
from hyper_parallel.data.dataset_logging import get_dataset_logger
from hyper_parallel.data.offline.data_config import GPTDatasetConfig
from hyper_parallel.data.offline.data_reader import ArrowDataReader, IndexedDataReader

logger = get_dataset_logger(__name__)

_SFT_BOUNDARY_ALIASES = {
    "cu_seq_lens": "cu_seqlens",
    "cu_seqlens": "cu_seq_lens",
}


def _build_document_index(
    documents: np.ndarray,
    num_epochs: int,
    random_state: RandomState,
    separate_final_epoch: bool,
) -> np.ndarray:
    """Repeat and shuffle the exposed sequence indices for every epoch."""
    if not separate_final_epoch or num_epochs == 1:
        document_index = np.mgrid[0:num_epochs, 0:len(documents)][1]
        document_index[:] = documents
        document_index = document_index.reshape(-1).astype(np.int32)
        random_state.shuffle(document_index)
        return document_index

    first_epochs = _build_document_index(documents, num_epochs - 1, random_state, False)
    final_epoch = _build_document_index(documents, 1, random_state, False)
    document_index = np.concatenate((first_epochs, final_epoch))
    return document_index


def _build_shuffle_index(
    num_samples: int,
    total_size: int,
    random_state: RandomState,
) -> np.ndarray:
    """Shuffle the main epoch range separately from a small final epoch."""
    dtype = np.uint32 if total_size < np.iinfo(np.uint32).max - 1 else np.int64
    first_range = np.arange(0, num_samples, dtype=dtype)
    random_state.shuffle(first_range)
    if num_samples == total_size:
        return first_range

    final_range = np.arange(num_samples, total_size, dtype=dtype)
    random_state.shuffle(final_range)
    shuffle_index = np.concatenate((first_range, final_range))
    return shuffle_index


class _IndexedPretrainDataset(ABC):
    """Store the common state used by all indexed pretraining Datasets."""

    def __init__(
        self,
        dataset: IndexedDataReader | None,
        dataset_path: str | None,
        indices: np.ndarray | None,
        num_samples: int,
        index_split: Any,
        config: GPTDatasetConfig,
    ) -> None:
        """Store common construction inputs and finalize the concrete Dataset."""
        self.dataset = dataset
        self.dataset_path = dataset_path
        self.indices = indices
        self.num_samples = num_samples
        self.index_split = index_split
        self.config = config
        self._ltor_fields_cacheable = not any(
            (
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
                self.config.inter_document_masking,
            )
        )
        self._cached_ltor_fields = None

        # Handle pad token id provided by the tokenizer.
        try:
            pad_token_id = getattr(self.config.tokenizer, "pad_token_id", None)

            if pad_token_id is None:
                pad_token_id = self.config.tokenizer.pad

            self._pad_token_id = (
                PAD_TOKEN_ID if pad_token_id is None or callable(pad_token_id) else int(pad_token_id)
            )
        except (AttributeError, NotImplementedError):
            self._pad_token_id = PAD_TOKEN_ID

        try:
            special_token_ids = [
                token_id
                for token_name, token_id in self.config.tokenizer.special_tokens_dict.items()
                if token_name != "pad_token"
            ]
        except (AttributeError, IndexError, ValueError):
            special_token_ids = []
        if not special_token_ids:
            for token_name in ("eos", "eod"):
                try:
                    special_token_ids.append(getattr(self.config.tokenizer, token_name))
                except (AttributeError, NotImplementedError):
                    pass

        if self._pad_token_id in special_token_ids:
            if self.config.allow_ambiguous_pad_tokens:
                logger.warning(
                    "The tokenizer PAD ID collides with another special token ID; matching tokens will also be "
                    "masked as padding"
                )
            else:
                self._pad_token_id = PAD_TOKEN_ID
                logger.warning(
                    "The tokenizer PAD ID collides with another special token ID; using an internal padding sentinel"
                )

        if not self.config.mock:
            self.unique_identifiers = type(self).build_unique_identifiers(
                self.dataset_path,
                self.num_samples,
                self.index_split,
                self.config,
            )

            self.unique_description = json.dumps(
                self.unique_identifiers,
                indent=4,
                default=lambda value: value.unique_identifiers,
            )
            self.unique_description_hash = hashlib.md5(
                self.unique_description.encode("utf-8")
            ).hexdigest()

        self._finalize()

    def _build_ltor_fields(
            self,
            tokens: np.ndarray,
            labels: np.ndarray,
            document_boundaries: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Build LTR masks and position IDs when explicitly enabled."""

        if not self.config.create_ltor_fields:

            return {}

        # Final document-specific masks and positions may differ even for
        # samples with the same token length, so they cannot share this cache.
        cacheable = self._ltor_fields_cacheable and document_boundaries is None
        cached_fields = self._cached_ltor_fields if cacheable else None

        if cached_fields is not None:
            fields = cached_fields

        elif document_boundaries is not None:
            fields = _get_ltor_masks_and_position_ids_from_boundaries(tokens, self.config, document_boundaries)

        else:
            fields = _get_ltor_masks_and_position_ids_from_eod(tokens, self.config)

        if cacheable and cached_fields is None:
            self._cached_ltor_fields = fields

        attention_mask, loss_mask, position_ids = fields
        loss_mask = loss_mask.copy()
        loss_mask[labels == self._pad_token_id] = 0.0
        ltor_fields = {
            "loss_mask": loss_mask,
            "position_ids": position_ids,
            "attention_mask": attention_mask,
        }

        return ltor_fields

    def _finalize(self) -> None:
        """Build indices or validate the low-level Dataset."""

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: IndexedDataReader) -> int:
        """Return the number of elements used to construct split indices."""
        del low_level_dataset
        raise NotImplementedError

    @staticmethod
    def build_low_level_dataset(
        dataset_path: str,
        config: GPTDatasetConfig,
    ) -> IndexedDataReader:
        """Build the low-level Dataset used by a concrete pretraining Dataset."""
        del dataset_path, config
        raise NotImplementedError

    @staticmethod
    def _key_config_attributes() -> list[str]:
        """Return config fields that contribute to the Dataset cache identity."""
        return [
            "random_seed",
            "sequence_length",
            "split",
            "split_matrix",
            "tokenizer",
            "drop_last_partial_validation_sequence",
            "add_extra_token_to_sequence",
        ]

    @classmethod
    def build_unique_identifiers(
        cls,
        dataset_path: str | None,
        num_samples: int,
        index_split: Any,
        config: GPTDatasetConfig,
    ) -> OrderedDict[str, Any]:
        """Build the stable cache identity without constructing a Dataset.

        Args:
            dataset_path: Prefix of the indexed Dataset files.
            num_samples: Requested number of samples.
            index_split: Train, validation, or test split identifier.
            config: Indexed GPT Dataset configuration.

        Returns:
            Ordered cache identity matching an instantiated Dataset.
        """
        identifiers = OrderedDict()
        identifiers["class"] = cls.__name__
        identifiers["dataset_path"] = dataset_path
        identifiers["num_samples"] = num_samples
        identifiers["index_split"] = index_split.name.lower()
        for attribute in cls._key_config_attributes():
            identifiers[attribute] = getattr(config, attribute)
        return identifiers

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples exposed by the Dataset."""

    @abstractmethod
    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Return one raw pretraining sample."""


class _MockDataset(_IndexedPretrainDataset):
    """Base class for mock Datasets that do not use a low-level reader."""

    def __init__(
        self,
        dataset: IndexedDataReader | None,
        dataset_path: str | None,
        indices: np.ndarray | None,
        num_samples: int,
        index_split: Any,
        config: GPTDatasetConfig,
    ) -> None:
        """Validate mock mode and initialize the common Dataset state."""
        self.config = config
        if not self.config.mock:
            raise ValueError("config.mock must be True for MockDataset")
        super().__init__(dataset, dataset_path, indices, num_samples, index_split, config)

    def __len__(self) -> int:
        """Return the configured number of mock samples."""
        return self.num_samples


class MockGPTDataset(_MockDataset):
    """Generate deterministic, fixed-length mock GPT samples."""

    def _finalize(self) -> None:
        """Require the EOD token inserted into each generated sample."""

        if getattr(self.config.tokenizer, "eod", None) is None:
            raise ValueError("MockGPTDataset requires a tokenizer with an EOD token ID")

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Generate a deterministic mock sample for one split and index."""
        token = 1
        pad = self._pad_token_id
        eod = self.config.tokenizer.eod

        if index >= self.num_samples:
            raise ValueError(
                f"Exceeded the available number of samples ({self.num_samples}); got {index}"
            )

        rng = np.random.default_rng(seed=[self.index_split.value, index])
        length = rng.integers(low=0, high=self.config.sequence_length)
        sample_tokens = np.zeros(length) + token
        sample_pads = np.zeros(self.config.sequence_length - length - 1) + pad
        sample = np.int64(np.concatenate([[length], sample_tokens, [eod], sample_pads]))
        tokens = sample[:-1].copy()
        labels = sample[1:].copy()
        ltor_fields = self._build_ltor_fields(tokens, labels)
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = IGNORE_INDEX

        raw_sample = {
            "input_ids": tokens,
            "labels": labels,
        }
        raw_sample.update(ltor_fields)

        row = RowLayout.single(SampleRef(index), tokens.size, valid_length=min(int(length) + 2, tokens.size))
        return TokenData(raw_sample, layout=BatchLayout((row,), tokens.size))


class GPTDataset(_IndexedPretrainDataset):
    """Build fixed-length GPT samples from an indexed token stream."""

    @staticmethod
    def validate_config(config: GPTDatasetConfig) -> None:
        """Require an EOD token ID when document boundaries come from tokens.

        Args:
            config: Indexed GPT Dataset configuration.

        Raises:
            ValueError: If EOD-based boundaries are selected without an EOD token ID.
        """

        if not config.inter_document_masking and getattr(config.tokenizer, "eod", None) is None:
            raise ValueError("GPTDataset requires an EOD token ID when inter_document_masking=False")

    def _finalize(self) -> None:
        """Build the document, sample, and shuffle indices for the token stream."""
        if self.dataset is None or self.indices is None:
            raise ValueError("GPTDataset requires a low-level Dataset and split indices")

        self.validate_config(self.config)
        self.document_index, self.sample_index, self.shuffle_index = self._build_document_sample_shuffle_indices()

    def _plan_epochs(self, num_tokens_per_epoch: int) -> tuple[int, bool, int]:
        """Choose the epoch count and whether to shuffle a short final epoch separately."""
        num_epochs = 0
        accumulated_tokens = 0
        extra_token = int(self.config.add_extra_token_to_sequence)
        requested_tokens = self.num_samples * self.config.sequence_length + extra_token
        while accumulated_tokens < requested_tokens:
            num_epochs += 1
            accumulated_tokens += num_tokens_per_epoch

        if num_epochs == 1:
            separate_final_epoch = False
            samples_without_final_epoch = 0
        else:
            samples_without_final_epoch = (
                (num_epochs - 1) * num_tokens_per_epoch - extra_token
            ) // self.config.sequence_length
            samples_from_final_epoch = self.num_samples - samples_without_final_epoch
            samples_per_epoch = (num_tokens_per_epoch - extra_token) // self.config.sequence_length

            # Keep a small final epoch separate from the main shuffled range.
            threshold = 0.80
            separate_final_epoch = samples_from_final_epoch < int(threshold * samples_per_epoch)
        return num_epochs, separate_final_epoch, samples_without_final_epoch

    def _build_document_sample_shuffle_indices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build or load the document, sample, and shuffle indices.

        The document index:
            -- 1-D
            -- An ordered array of document ids

        The sample index:
            -- 2-D
            -- The document indices and offsets which mark the start of every sample

        The shuffle index:
            -- 1-D
            -- A random permutation of index range of the sample index

        Returns:
            The document, sample, and shuffle index arrays.
        """
        # pylint: disable=too-many-locals
        cache_directory = self.config.path_to_cache
        if cache_directory is None:
            cache_directory = os.path.join(self.dataset.path_prefix, "cache", f"{type(self).__name__}_indices")
        cache_key = f"{self.unique_description_hash}-{type(self).__name__}"

        # drop last for train/test, valid drop depended on config
        if self.index_split.name.lower() == "valid":
            drop_last_partial_sequence = self.config.drop_last_partial_validation_sequence
        else:
            drop_last_partial_sequence = True

        cache_paths = {
            "description": os.path.join(cache_directory, f"{cache_key}-description.txt"),
            "document": os.path.join(cache_directory, f"{cache_key}-document_index.npy"),
            "sample": os.path.join(cache_directory, f"{cache_key}-sample_index.npy"),
            "shuffle": os.path.join(cache_directory, f"{cache_key}-shuffle_index.npy"),
        }

        # read from cache
        cache_hit = all(os.path.isfile(path) for path in cache_paths.values())
        if cache_hit:
            logger.debug("Loading indexed sample cache: key=%s, directory=%s", cache_key, cache_directory, enabled=True)
            document_index = np.load(cache_paths["document"], mmap_mode="r")
            sample_index = np.load(cache_paths["sample"], mmap_mode="r")
            shuffle_index = np.load(cache_paths["shuffle"], mmap_mode="r")

            return document_index, sample_index, shuffle_index

        # build cache
        start_time = time.time()
        num_tokens_per_epoch = int(np.sum(self.dataset.sequence_lengths[self.indices]))
        if num_tokens_per_epoch <= 1:
            raise ValueError("The selected indexed split must contain at least two tokens")

        num_epochs, separate_final_epoch, samples_without_final_epoch = self._plan_epochs(num_tokens_per_epoch)
        random_state = RandomState(self.config.random_seed)

        # Shuffle the repeated document IDs, optionally isolating the final epoch.
        document_index = _build_document_index(self.indices, num_epochs, random_state, separate_final_epoch)

        # Convert the shuffled token stream into fixed-length sample boundaries in C++.
        # Keep the optional C++ extension out of the pre-packed MindRecord path.
        from hyper_parallel.data.offline.helpers import build_sample_index  # pylint: disable=C0415

        sample_index = build_sample_index(
            self.dataset.sequence_lengths,
            document_index,
            self.config.sequence_length,
            num_epochs,
            num_tokens_per_epoch,
            drop_last_partial_sequence,
            self.config.add_extra_token_to_sequence,
        )

        # Shuffle samples without mixing an isolated final epoch into the main range.
        if separate_final_epoch:
            shuffle_index = _build_shuffle_index(samples_without_final_epoch, sample_index.shape[0] - 1, random_state)
        else:
            shuffle_index = _build_shuffle_index(sample_index.shape[0] - 1, sample_index.shape[0] - 1, random_state)

        os.makedirs(cache_directory, exist_ok=True)
        np.save(cache_paths["document"], document_index)
        np.save(cache_paths["sample"], sample_index)
        np.save(cache_paths["shuffle"], shuffle_index)
        # Write the description last so readers treat it as the cache completion marker.
        with open(cache_paths["description"], "w", encoding="utf-8") as description_file:
            description_file.write(self.unique_description)

        logger.debug(
            "Built indexed sample cache: samples=%d, epochs=%d, elapsed=%.4f seconds",
            self.num_samples, num_epochs, time.time() - start_time,
        )
        return document_index, sample_index, shuffle_index

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: IndexedDataReader) -> int:
        """Return the number of low-level sequences available for splitting."""
        return int(low_level_dataset.sequence_lengths.shape[0])

    @staticmethod
    def build_low_level_dataset(
        dataset_path: str,
        config: GPTDatasetConfig,
    ) -> IndexedDataReader:
        """Open the low-level indexed token reader."""
        return IndexedDataReader(dataset_path, mmap=config.mmap_bin_files)

    def __len__(self) -> int:
        """Return the number of complete fixed-length samples."""
        return int(self.sample_index.shape[0] - 1)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Read, shift, and mask one shuffled GPT sample."""
        text, _, document_lengths = self._query_document_sample_shuffle_indices(index)

        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].copy()
            labels = text[1:].copy()
        else:
            tokens = text.copy()
            labels = np.roll(text, shift=-1)
            labels[-1] = self._pad_token_id

        valid_length = min(tokens.size, sum(document_lengths))
        document_boundaries = None
        if self.config.inter_document_masking:
            document_lengths = [length for length in document_lengths if length > 0]

            # The extra token produces the shifted labels. Subtract it if it was
            # read from the last document part so cu_seq_lens indexes the input
            # tokens. An extra token supplied by padding is outside document_lengths.
            if self.config.add_extra_token_to_sequence and sum(document_lengths) > tokens.size:
                document_lengths[-1] -= 1
                if document_lengths[-1] == 0:
                    document_lengths.pop()

            # Fold sample padding into the last document so cu_seq_lens[-1]
            # equals the input sequence length.
            shortfall = tokens.size - sum(document_lengths)
            if shortfall > 0:
                if document_lengths:
                    document_lengths[-1] += shortfall
                else:
                    document_lengths.append(shortfall)
            document_boundaries = np.cumsum([0] + document_lengths, dtype=np.int32)

        ltor_fields = self._build_ltor_fields(tokens, labels, document_boundaries)

        # For padded sequences, ensure the embedding layer can map the token ID
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = IGNORE_INDEX

        if np.any(tokens < 0) or np.any(tokens >= len(self.config.tokenizer)):
            raise ValueError("An input token is out of bounds of the tokenizer vocabulary")

        raw_sample = {
            "input_ids": tokens,
            "labels": labels,
        }
        raw_sample.update(ltor_fields)

        if document_boundaries is not None:
            # Pad cu_seq_lens to a fixed length so default_collate can stack
            # samples with different numbers of documents. The boundary resolver
            # strips trailing entries that repeat the sequence length.
            boundaries = np.full(tokens.size + 1, tokens.size, dtype=np.int32)
            boundaries[:document_boundaries.size] = document_boundaries
            raw_sample["cu_seq_lens"] = boundaries

        ref = SampleRef(int(index), source=self.dataset_path)
        row = RowLayout.single(ref, tokens.size, document_boundaries, valid_length=valid_length)
        return TokenData(raw_sample, layout=BatchLayout((row,), tokens.size))

    def _query_document_sample_shuffle_indices(
        self,
        index: int,
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Get the text (token ids) and document ids for a given index

        Args:
            index (int): The index into the dataset

        Returns:
            The text ids, document ids, and per-document token counts (before any padding).
        """
        shuffled_index = int(self.shuffle_index[index])
        begin_document, begin_offset = self.sample_index[shuffled_index]
        end_document, end_offset = self.sample_index[shuffled_index + 1]

        document_ids = []
        sample_parts = []

        # Read one contiguous slice when the sample stays within a document.
        if begin_document == end_document:
            document_id = int(self.document_index[begin_document])
            document_ids.append(document_id)
            sample_parts.append(
                self.dataset.get(
                    document_id,
                    offset=int(begin_offset),
                    length=int(end_offset - begin_offset + self.config.add_extra_token_to_sequence),
                )
            )

        # Concatenate slices when the sample crosses document boundaries.
        else:
            for document_position in range(int(begin_document), int(end_document) + 1):
                document_id = int(self.document_index[document_position])
                document_ids.append(document_id)
                offset = 0 if document_position > begin_document else int(begin_offset)
                length = (
                    None
                    if document_position < end_document
                    else int(end_offset + self.config.add_extra_token_to_sequence)
                )
                sample_parts.append(self.dataset.get(document_id, offset=offset, length=length))

        # Retained partial samples still need the configured fixed length.
        length = sum(map(len, sample_parts))
        document_lengths = [len(p) for p in sample_parts]

        if length < (self.config.sequence_length + self.config.add_extra_token_to_sequence):
            sample_parts.append(
                [self._pad_token_id]
                * (self.config.sequence_length + self.config.add_extra_token_to_sequence - length)
            )

        text = np.asarray(np.concatenate(sample_parts), dtype=np.int64)

        return text, np.asarray(document_ids, dtype=np.int64), document_lengths


class GPTFromMRDataset(_IndexedPretrainDataset):
    """GPT Dataset for pre-packed samples converted from MindRecord.

    Each entry in the underlying indexed Dataset represents a complete pre-packed
    training sample. Samples are read directly without rebuilding document, sample,
    or shuffle indices.

    Args:
        dataset: The indexed Dataset containing pre-packed samples converted from MindRecord.

        dataset_path: The path to the underlying indexed Dataset.

        indices: The indices of the pre-packed samples exposed by this Dataset.

        num_samples: The number of pre-packed samples to draw from the indexed Dataset.

        index_split: The Dataset split associated with ``indices``.

        config: The GPT-specific Dataset configuration.
    """

    def _finalize(self) -> None:
        """Validate the low-level Dataset and the pre-cut record lengths."""
        if self.dataset is None or self.indices is None:
            raise ValueError("GPTFromMRDataset requires a low-level Dataset and split indices")

        if not isinstance(self.config, GPTDatasetConfig):
            raise ValueError("GPTFromMRDataset requires GPTDatasetConfig")

        if not self.config.skip_data_check:
            expected_length = self.config.sequence_length + self.config.add_extra_token_to_sequence
            if not np.all(self.dataset.sequence_lengths == expected_length):
                raise ValueError(
                    "All pre-cut records must match sequence_length + add_extra_token_to_sequence; "
                    f"expected {expected_length}, got {self.dataset.sequence_lengths.tolist()}"
                )
        if self.num_samples > len(self.indices):
            raise ValueError(
                "Requested samples exceed the pre-cut records in this split: "
                f"requested {self.num_samples}, available {len(self.indices)}"
            )

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: IndexedDataReader) -> int:
        """Return the number of pre-cut records available for splitting."""
        return int(low_level_dataset.sequence_lengths.shape[0])

    @staticmethod
    def is_multimodal() -> bool:
        """Return whether records contain multimodal sequence modes."""
        return False

    @staticmethod
    def is_split_by_sequence() -> bool:
        """Return whether train/validation/test boundaries use sequence indices."""
        return True

    @staticmethod
    def build_low_level_dataset(
        dataset_path: str,
        config: GPTDatasetConfig,
    ) -> IndexedDataReader:
        """Open a low-level reader for pre-cut records."""
        return IndexedDataReader(
            dataset_path,
            mmap=config.mmap_bin_files,
            reuse_index=config.reuse_idx,
        )

    def __len__(self) -> int:
        """Return the requested number of pre-cut records in this split."""
        return self.num_samples

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Read and shift one pre-cut record without dynamic concatenation."""
        sequence_id = int(self.indices[index])
        text = np.asarray(self.dataset[sequence_id], dtype=np.int64)
        if np.any(text == self._pad_token_id):
            raise ValueError("Pre-cut indexed Dataset records must be packed without padding")

        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].copy()
            labels = text[1:].copy()
        else:
            tokens = text.copy()
            labels = np.roll(text, shift=-1)
            labels[-1] = self._pad_token_id

        if np.any(tokens < 0) or np.any(tokens >= len(self.config.tokenizer)):
            raise ValueError("An input token is out of bounds of the tokenizer vocabulary")

        ltor_fields = self._build_ltor_fields(tokens, labels)

        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = IGNORE_INDEX

        raw_sample = {
            "input_ids": tokens,
            "labels": labels,
        }
        raw_sample.update(ltor_fields)

        return TokenData(raw_sample, ref=SampleRef(sequence_id, source=self.dataset_path))


def _get_ltor_masks_and_position_ids_from_eod(
    tokens: np.ndarray,
    config: GPTDatasetConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build LTR fields by locating EOD tokens in the input sequence.

    Args:
        tokens: Token IDs for one fixed-length Indexed sample.
        config: Indexed Dataset runtime-field configuration.

    Returns:
        Attention mask, loss mask, and position IDs.
    """
    seq_length = tokens.size
    eod_token = getattr(config.tokenizer, "eod", None)
    attention_mask = np.tril(np.ones((seq_length, seq_length)))[None, :, :]

    # Loss mask.
    loss_mask = np.ones(seq_length, dtype=np.float32)
    if config.eod_mask_loss and eod_token is not None:
        loss_mask[tokens == eod_token] = 0.0

    # Position ids.
    position_ids = np.arange(seq_length, dtype=np.int64)
    if (config.reset_position_ids or config.reset_attention_mask) and eod_token is not None:
        next_indices = np.flatnonzero(tokens == eod_token) + 1
        prev_index = 0

        for next_index in next_indices:
            next_index = int(next_index)

            if config.reset_attention_mask:
                attention_mask[0, next_index:, :next_index] = 0

            if config.reset_position_ids:
                position_ids[next_index:] -= next_index - prev_index
                prev_index = next_index

    # Convert attention mask to binary:
    attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


def _get_ltor_masks_and_position_ids_from_boundaries(
    tokens: np.ndarray,
    config: GPTDatasetConfig,
    document_boundaries: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build document-isolated LTR fields for Indexed packing without EOD tokens.

    Args:
        tokens: Token IDs for one fixed-length Indexed sample.
        config: Indexed Dataset runtime-field configuration.
        document_boundaries: Leading-zero input boundaries built from Indexed lengths.

    Returns:
        Attention mask, loss mask, and positions reset within each document.
    """
    seq_length = tokens.size
    attention_mask = np.tril(np.ones((seq_length, seq_length)))[None, :, :]
    loss_mask = np.ones(seq_length, dtype=np.float32)
    eod_token = getattr(config.tokenizer, "eod", None)

    if config.eod_mask_loss and eod_token is not None:
        loss_mask[tokens == eod_token] = 0.0

    # Reset position IDs per document.
    position_ids = np.empty(seq_length, dtype=np.int64)
    for start, end in zip(document_boundaries[:-1], document_boundaries[1:]):
        attention_mask[0, start:end, :start] = 0
        position_ids[start:end] = np.arange(end - start, dtype=np.int64)

    attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


class SFTFromMRDataset:
    """Prepared Arrow records with authoritative next-token labels and boundaries.

    Each row is kept intact, without tokenization, shifting, EOS insertion or
    truncation. Field names can be mapped inside ``low_level_dataset`` using
    input_ids_key, labels_key, boundaries_key and loss_mask_key. The default
    boundary column is ``cu_seq_lens``. The reader tries the other standard spelling
    (``cu_seq_lens`` or ``cu_seqlens``) when the selected standard column is missing.
    Missing boundaries mean one document. Optional binary loss_mask is folded into owned labels.
    """

    def __init__(
        self, dataset: ArrowDataReader, dataset_path: str, indices: np.ndarray,
        num_samples: int, index_split: Any, config: GPTDatasetConfig,
    ) -> None:
        """Store whole-record sampling inputs without building GPT packing caches."""
        self.dataset = dataset
        self.indices = indices
        self.num_samples = num_samples
        self.config = config
        self.unique_identifiers = self.build_unique_identifiers(dataset_path, num_samples, index_split, config)
        if self.config.simple_blend not in ("inter", "intra"):
            raise ValueError("Prepared Arrow datasets require simple_blend='inter' or 'intra'")
        if self.num_samples > len(self.indices):
            raise ValueError("Requested samples exceed prepared records in this split")

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: ArrowDataReader) -> int:
        """Split by complete records rather than by inner documents."""
        return len(low_level_dataset)

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config: GPTDatasetConfig) -> ArrowDataReader:
        """Open the Arrow reader used by the existing split builder."""
        del config
        return ArrowDataReader(dataset_path)

    @classmethod
    def build_unique_identifiers(
        cls, dataset_path: str, num_samples: int, index_split: Any, config: GPTDatasetConfig,
    ) -> dict[str, Any]:
        """Identify the record view without opening Arrow files during lazy setup."""
        return {"class": cls.__name__, "dataset_path": dataset_path, "num_samples": num_samples,
                "index_split": index_split.name.lower(), "split": config.split,
                "dataset_options": config.dataset_options}

    def __len__(self) -> int:
        """Return the requested record count."""
        return self.num_samples

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        """Read labels unchanged except for explicit binary mask suppression."""
        sample = self.dataset[int(self.indices[index])]
        fields = self.config.dataset_options
        tokens = np.asarray(sample[fields.get("input_ids_key", "input_ids")])
        labels = np.asarray(sample[fields.get("labels_key", "labels")])
        boundaries_key = fields.get("boundaries_key", "cu_seq_lens")
        if boundaries_key not in sample:
            boundaries_key = _SFT_BOUNDARY_ALIASES.get(boundaries_key, boundaries_key)
        boundaries = np.asarray(sample.get(boundaries_key, [0, tokens.size]))
        boundaries = self._validate_record_layout(tokens, labels, boundaries, int(self.indices[index]))
        if (np.any(tokens < 0) or np.any(tokens >= self.config.tokenizer.vocab_size)
                or np.any((labels < 0) & (labels != IGNORE_INDEX))
                or np.any(labels >= self.config.tokenizer.vocab_size)):
            raise ValueError("Prepared token/label IDs must fit the vocabulary; ignored labels must be -100")
        # Arrow buffers may be shared/read-only; never modify their supervision in place.
        labels = labels.astype(np.int64, copy=True)
        mask = sample.get(fields.get("loss_mask_key", "loss_mask"))
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != labels.shape or not np.isin(mask, (0, 1)).all():
                raise ValueError("loss_mask must be binary and match labels")
            labels[mask == 0] = IGNORE_INDEX
        if not np.any(labels != IGNORE_INDEX):
            raise ValueError("Prepared record has no effective targets")
        ref = SampleRef(int(self.indices[index]), source=self.unique_identifiers.get("dataset_path"))
        return TokenData({"input_ids": tokens.astype(np.int64), "labels": labels,
                          "cu_seq_lens": boundaries.astype(np.int32)}, ref=ref)

    def _validate_record_layout(
        self, tokens: np.ndarray, labels: np.ndarray, boundaries: np.ndarray, record_index: int,
    ) -> np.ndarray:
        """Check record shapes, configured length and internal document boundaries."""
        if (tokens.ndim != 1 or not tokens.size or labels.shape != tokens.shape
                or tokens.dtype.kind not in "iu" or labels.dtype.kind not in "iu"):
            raise ValueError("Prepared tokens and labels must be matching nonempty 1D integer arrays")
        if not self.config.skip_data_check and tokens.size != self.config.sequence_length:
            raise ValueError(
                "Prepared record must match seq_length; "
                f"record {record_index}: expected {self.config.sequence_length}, got {tokens.size}"
            )
        boundaries = boundaries[boundaries != -1] if boundaries.ndim == 1 else boundaries
        if (boundaries.ndim != 1 or boundaries.dtype.kind not in "iu" or boundaries.size < 2
                or boundaries[0] != 0 or boundaries[-1] != tokens.size
                or np.any(boundaries[1:] <= boundaries[:-1]) or tokens.size > np.iinfo(np.int32).max):
            raise ValueError("Document boundaries must strictly increase from zero to token count")
        return boundaries
