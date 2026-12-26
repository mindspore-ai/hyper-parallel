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
"""Prepare K3 image coordinates and supervision before the shared CP split."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import local_sequence_offsets
from hyper_parallel.data.batching import OmniParallelBatch, TextParallelBatch, build_omni_collate_fn
from hyper_parallel.models.kimi_k3.data.packed_runtime import align_targets, global_image_starts


class KimiK3OmniCollator:
    """Preserve each image's source row when collating K3 samples."""

    def __init__(
        self, mesh_context: Any | None = None, pad_to_length: bool = True, max_seq_len: int | None = None,
    ) -> None:
        """Use the shared Omni padding and alignment policy."""
        self.collate = build_omni_collate_fn(
            mesh_context=mesh_context, pad_to_length=pad_to_length, max_seq_len=max_seq_len,
        )

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Associate concatenated image starts with their original rows."""
        # Raw Omni samples may omit the per-token mask supplied by the K3 transform.
        model_samples = [
            sample if "token_valid_mask" in sample else
            dict(sample, token_valid_mask=torch.ones_like(sample["input_ids"], dtype=torch.bool))
            for sample in model_samples
        ]
        batch = dict(self.collate(model_samples))
        if len(model_samples) > 1 and "image_token_starts" in batch and "image_batch_indices" not in batch:
            batch["image_batch_indices"] = torch.cat([
                torch.full_like(sample["image_token_starts"], row)
                for row, sample in enumerate(model_samples) if "image_token_starts" in sample
            ])
        return batch


def _prepare_dense_rows(batch: dict[str, Any]) -> None:
    """Reject document resets and non-causal padding before CP can hide either one."""
    ids = batch["input_ids"]
    valid = batch.get("token_valid_mask")
    if valid is not None:
        if valid.shape != ids.shape or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Dense K3 requires right-padded rows")
    boundaries = batch.pop("cu_seq_lens", None)
    if boundaries is not None:
        # OmniCollator also emits boundaries between a conversation and its padding.
        offsets = local_sequence_offsets(boundaries, ids.numel())
        for end in offsets[1:-1]:
            if end % ids.shape[1] and (valid is None or valid.flatten()[end]):
                raise ValueError("Dense K3 expects one document per row. Use KimiK3PackedRuntime for packed data.")
    global_image_starts(batch)


def _align_raw_targets(batch: dict[str, Any], *, dense: bool = False) -> None:
    """Shift raw labels and weights together while the complete documents are available."""
    if not dense and batch.get("cu_seq_lens") is None:
        raise ValueError("Raw packed labels require global cu_seq_lens before CP sharding")
    offsets = () if dense else local_sequence_offsets(batch["cu_seq_lens"], batch["input_ids"].numel())
    batch["shift_labels"] = align_targets(batch["labels"], offsets)
    for field in ("loss_mask", "stream_loss_mask"):
        if field in batch:
            batch[field] = align_targets(batch[field], offsets, fill=0)


class KimiK3OmniBatch(OmniParallelBatch):
    """Align supervision for both K3 conversations and raw packed Omni batches."""

    def __call__(
        self, data_iterator: Any, *, external_batch: Mapping[str, Any] | None = None, mpipe_owner: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Require the same MPipe routing policy for the Trainer and the data source."""
        if (mpipe_owner is not None) != (self.mpipe_mesh is not None):
            raise ValueError("Enable dataloader.get_batch.mpipe only together with pipeline.schedule=mpipe")
        if mpipe_owner is not None and self.mpipe_mesh.get_local_rank() == mpipe_owner:
            source = next(data_iterator) if external_batch is None else external_batch
            external_batch = self._check_owner_media(source, mpipe_owner)
        return super().__call__(data_iterator, external_batch=external_batch, mpipe_owner=mpipe_owner)

    def _check_owner_media(self, source: Mapping[str, Any], owner: int) -> Mapping[str, Any]:
        """Share a geometry failure through the normal batch broadcast before any rank enters P2P."""
        pixels, grid = source.get("pixel_values"), source.get("image_grid_thw")
        if pixels is None and grid is None:
            return source
        if (torch.is_tensor(pixels) and pixels.ndim == 4 and torch.is_tensor(grid)
                and grid.ndim == 2 and grid.shape[1] == 3 and grid.shape[0] > 0
                and grid.dtype in (torch.int32, torch.int64) and int(grid.prod(-1).sum()) == pixels.shape[0]):
            return source
        shape = tuple(pixels.shape) if torch.is_tensor(pixels) else None
        geometry = grid.tolist() if torch.is_tensor(grid) else None
        return {"_k3_media_error": (
            f"K3 MPipe batch {self._batch_index + 1}, owner {owner}: inconsistent pixel_values {shape} "
            f"and image_grid_thw {geometry}"
        )}

    # Bind the base static hook to select the runtime before CP slicing.
    # pylint: disable-next=arguments-differ
    def _normalize_source_batch(self, source_batch: Mapping[str, Any]) -> dict[str, Any]:
        if "_k3_media_error" in source_batch:
            raise ValueError(source_batch["_k3_media_error"])
        if "shift_labels" in source_batch and "loss_mask" not in source_batch:
            source_batch = {**source_batch, "loss_mask": source_batch["shift_labels"] >= 0}
        batch = super()._normalize_source_batch(source_batch)
        adapter = self.runtime_input_adapter
        dense = adapter is not None and not adapter.requires_flattened_packed_batch
        if dense:
            _prepare_dense_rows(batch)
        if "shift_labels" not in batch:
            _align_raw_targets(batch, dense=dense)
        return batch


class KimiK3TextBatch(TextParallelBatch):
    """Align raw text before CP while keeping pre-shifted indexed labels intact."""

    def _read_source_batch(self, data_iterator: Any) -> Mapping[str, Any] | None:
        source = super()._read_source_batch(data_iterator)
        if source is None or self.labels_are_shifted or "shift_labels" in source:
            return source
        batch = dict(source, cu_seq_lens=self.boundary_resolver.resolve(source),
                     loss_mask=self._build_loss_mask(source))
        _align_raw_targets(batch)
        return batch
