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
"""GLM text and image targets, aligned before CP partitions the sequence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from hyper_parallel.data.batching import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.packed_runtime import pack_documents
from hyper_parallel.data.constants import IGNORE_INDEX, OMNI_CP_TOKEN_FIELDS
from hyper_parallel.data.omni import OmniDataTransform
from hyper_parallel.data.parallel import CPBatchSharder, TPBatchBroadcaster

from .image_metadata import defer_source_batch_error, derive_image_token_starts
from .packed import document_targets


def _with_mtp(batch: dict[str, Any], targets: torch.Tensor) -> dict[str, Any]:
    """Build second-token targets and replicated counts before sharding."""
    future = F.pad(targets[:, 1:], (0, 1), value=IGNORE_INDEX)
    counts = torch.stack((targets.ne(IGNORE_INDEX).sum(), future.ne(IGNORE_INDEX).sum()))
    if targets.size(0) > 1:
        batch = dict(batch, lm_row_counts=targets.ne(IGNORE_INDEX).sum(1),
                     mtp_row_counts=future.ne(IGNORE_INDEX).sum(1))
    return dict(batch, shift_labels=targets, mtp_input_ids=F.pad(batch["input_ids"][:, 1:], (0, 1)),
                mtp_labels=future, mtp_counts=counts)


class _MTPBroadcaster(TPBatchBroadcaster):
    """Preserve the future token across CP cuts when only one TP rank reads a row."""

    def broadcast(self, cp_local_batch: Mapping[str, Any] | None, cu_seq_lens: Any = None,
                  *, broadcast_all_fields: bool = False) -> dict[str, Any]:
        """Broadcast the CP slice including its global target counts.

        Args:
            cp_local_batch: Token fields already sliced along CP.
            cu_seq_lens: Global document offsets.
            broadcast_all_fields: The combined layout always requires every MTP field.
        """
        del broadcast_all_fields
        if cp_local_batch is not None:
            cp_local_batch = dict(cp_local_batch, cu_seq_lens=cu_seq_lens)
        return super().broadcast(cp_local_batch, broadcast_all_fields=True)


class Glm5NextBatch(TextParallelBatch):
    """Extend the standard indexed text pipeline with global next-token targets."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Keep target counts replicated while slicing all token-aligned fields."""
        super().__init__(*args, **kwargs)
        if not self.labels_are_shifted:
            raise ValueError("GLM MTP requires pre-shifted indexed labels")
        fields = frozenset(("input_ids", "labels", "position_ids", "shift_labels", "loss_mask",
                            "token_valid_mask", "mtp_input_ids", "mtp_labels"))
        self.cp_sharder = CPBatchSharder(self.parallel_context, token_fields=fields)
        adapter = self.runtime_input_adapter
        self._packed_documents = adapter is not None and adapter.flattened_documents
        if self.parallel_context.tp_world_size > 1 and (
                self.parallel_context.cp_world_size > 1 or self._packed_documents):
            self.tp_broadcaster = _MTPBroadcaster(self.parallel_context, self.device)

    def _read_source_batch(self, data_iterator: Any) -> dict[str, torch.Tensor] | None:
        batch = super()._read_source_batch(data_iterator)
        if batch is None:
            return None
        if self._packed_documents:
            offsets = self.boundary_resolver.resolve(batch)
            packed = document_targets(pack_documents(batch, offsets, shifted=True))
            counts = packed["loss_mask"].reshape(self.parallel_context.cp_world_size, -1).sum(1)
            packed["empty_lm_shard"] = (counts == 0).any()
            return packed
        targets = batch.get("shift_labels", batch["labels"])
        if "loss_mask" in batch:
            targets = targets.masked_fill(~batch["loss_mask"].bool(), IGNORE_INDEX)
        if self.parallel_context.tp_world_size > 1 and self.parallel_context.cp_world_size == 1:
            # Text TP broadcasts shift_labels but not model-specific fields. With CP1
            # every rank can derive the second shift from the same complete row.
            return dict(batch, shift_labels=targets)
        return _with_mtp(batch, targets)

    def _build_runtime_inputs(self, parallel_batch: Mapping[str, Any]) -> dict[str, Any]:
        inputs = super()._build_runtime_inputs(parallel_batch)
        if self._packed_documents:
            inputs["empty_lm_shard"] = bool(parallel_batch["empty_lm_shard"])
            inputs.update({key: parallel_batch[key] for key in (
                "mtp_input_ids", "mtp_labels", "mtp_counts", "document_counts")})
            return inputs
        if self.parallel_context.tp_world_size > 1 and self.parallel_context.cp_world_size == 1:
            parallel_batch = _with_mtp(parallel_batch, parallel_batch["shift_labels"])
        for name in ("mtp_input_ids", "mtp_labels", "mtp_counts"):
            inputs[name] = parallel_batch[name]
        if "lm_row_counts" in parallel_batch:
            inputs["lm_row_counts"] = parallel_batch["lm_row_counts"]
            inputs["mtp_row_counts"] = parallel_batch["mtp_row_counts"]
        return inputs


class Glm5NextFeatureTransform(OmniDataTransform):
    """Read preprocessed continuous image-caption rows with unshifted labels."""

    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Accept manifest records that point to local tensor files.

        Args:
            sample: Candidate entry from the dataset manifest.
        """
        return isinstance(sample.get("features"), str)

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Keep the original image patches and supervision without re-tokenization.

        Args:
            sample: Manifest entry with a path to the preprocessed row.
        """
        row = load_file(sample["features"])
        if row["input_ids"].numel() > self.max_seq_len:
            raise ValueError("GLM feature row exceeds max_seq_len")
        # Preserve the real per-row end before Omni pads a group of unequal rows.
        if "attention_mask" not in row:
            row["attention_mask"] = torch.ones_like(row["input_ids"], dtype=torch.bool)
        return row


class Glm5NextOmniBatch(OmniParallelBatch):
    """Align causal targets and image feature ownership on the complete Omni row."""

    def __init__(self, *, image_token_id: int, mtp: bool = False,
                 spatial_merge_size: int = 2, **kwargs: Any) -> None:
        """Keep image patches and counts replicated while partitioning token fields."""
        super().__init__(**kwargs)
        if not isinstance(image_token_id, int) or isinstance(image_token_id, bool) or image_token_id < 0:
            raise ValueError("Expected a nonnegative image_token_id")
        self.image_token_id = image_token_id
        self.mtp = mtp
        self._image_config = {"image_token_id": image_token_id, "spatial_merge_size": spatial_merge_size}
        fields = OMNI_CP_TOKEN_FIELDS | {"mtp_input_ids", "mtp_labels", "kl_query_mask"}
        self.cp_sharder = CPBatchSharder(self.parallel_context, token_fields=fields)

    def _prepare_encoder_source(self, batch: dict[str, Any]) -> None:
        """Derive row coordinates before CP slicing and defer failures to the transport agreement."""
        ids = batch["input_ids"]
        try:
            _normalize_padding(batch, self.parallel_context)
            if "shift_labels" in batch:
                raise ValueError("GLM Omni expects unshifted labels")
            if "image_feature_indices" in batch:
                raise ValueError("Encoder Parallel cannot consume native image_feature_indices")
            starts = derive_image_token_starts(batch, self._image_config)
            if starts is not None:
                batch["image_token_starts"] = starts
        except (ValueError, TypeError, KeyError) as exc:
            defer_source_batch_error(batch, str(exc))
            # The sharder validates boundaries before transport. Use a safe span
            # only for rejected batches so peers can reach the same collective.
            if "cu_seq_lens" in batch:
                batch["cu_seq_lens"] = ids.new_tensor([0, ids.numel()], dtype=torch.int32)
        if "position_ids" not in batch:
            ids = batch["input_ids"]
            batch["position_ids"] = torch.arange(ids.size(1), device=ids.device).expand_as(ids).contiguous()

    # The base helper is static. Binding self keeps its one-batch call signature and supplies the CP rank.
    # pylint: disable-next=arguments-differ
    def _normalize_source_batch(self, source_batch: Mapping[str, Any]) -> dict[str, Any]:
        batch = super()._normalize_source_batch(source_batch)
        context = self.parallel_context
        adapter = getattr(self.runtime_input_adapter, "inner", self.runtime_input_adapter)
        packed = adapter is not None and adapter.flattened_documents
        if packed:
            try:
                batch = self._pack_images(batch)
            except (ValueError, TypeError, KeyError) as exc:
                if self.batch_transport is None:
                    raise
                defer_source_batch_error(batch, str(exc))
                ids = batch["input_ids"]
                batch["cu_seq_lens"] = ids.new_tensor([0, ids.numel()], dtype=torch.int32)
                return batch
        elif self.batch_transport is not None:
            self._prepare_encoder_source(batch)
        else:
            _normalize_padding(batch, context)
            if "shift_labels" in batch:
                raise ValueError("GLM Omni expects unshifted labels")
        if packed:
            targets = batch["shift_labels"]
        else:
            targets = self._shift_dense_targets(batch)
            if context.cp_world_size == 1:
                return _with_mtp(batch, targets) if self.mtp else batch
        if self.batch_transport is None and "pixel_values_videos" in batch:
            raise ValueError("GLM Omni CP supports images only")
        self._set_shard_metadata(batch, targets)
        if packed:
            return document_targets(batch)
        return _with_mtp(batch, targets) if self.mtp else batch

    def _shift_dense_targets(self, batch: dict[str, Any]) -> torch.Tensor:
        """Shift supervision within each row before splitting the sequence."""
        supervised = batch["labels"].masked_fill(~batch["loss_mask"].bool(), IGNORE_INDEX)
        targets = F.pad(supervised[:, 1:], (0, 1), value=IGNORE_INDEX)
        batch.update(shift_labels=targets, loss_mask=targets.ne(IGNORE_INDEX))
        if not self.mtp and targets.size(0) > 1:
            batch["lm_row_counts"] = targets.ne(IGNORE_INDEX).sum(1)
        return targets

    def _set_shard_metadata(self, batch: dict[str, Any], targets: torch.Tensor) -> None:
        """Track local image indices and detect shards without supervised tokens."""
        context = self.parallel_context
        ids = batch["input_ids"]
        if context.cp_world_size > 1 and self.batch_transport is None and "pixel_values" in batch:
            # Number features in HF's row-major scatter order, even for split images.
            mask = ids.eq(self.image_token_id)
            indices = mask.long().flatten().cumsum(0).view_as(ids).masked_fill(~mask, 0)
            local = indices.chunk(context.cp_world_size, dim=1)[context.cp_rank]
            batch["image_feature_indices"] = local[local > 0] - 1
        # A prompt-only shard has no LM labels. Sum CE there instead of taking an empty mean.
        counts = targets.ne(IGNORE_INDEX).reshape(ids.size(0), context.cp_world_size, -1).sum((0, 2))
        if (counts == 0).any():
            batch["empty_lm_shard"] = True

    def _pack_images(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Resolve visual spans in source coordinates before switching to a single CP stream."""
        if "shift_labels" in batch or "image_feature_indices" in batch:
            raise ValueError("Packed GLM Omni expects unshifted labels and global image placeholders")
        ids = batch["input_ids"]
        offsets = batch["cu_seq_lens"]
        mask = batch.pop("attention_mask", None)
        if mask is not None:
            if mask.shape != ids.shape or (mask[:, 1:] > mask[:, :-1]).any():
                raise ValueError("Packed GLM requires right padding")
            batch["loss_mask"] = batch["loss_mask"].bool() & mask.bool()
            ends = mask.long().sum(1) + torch.arange(ids.size(0), device=ids.device) * ids.size(1)
            if not torch.isin(ends, offsets).all():
                raise ValueError("Padding must occupy a separate packed segment")
        starts = derive_image_token_starts(batch, self._image_config)
        if starts is None:
            starts = batch.get("image_token_starts")
        packed = pack_documents(batch, offsets, shifted=False, fields=OMNI_CP_TOKEN_FIELDS)
        if starts is not None:
            if starts.ndim == 2:
                starts = starts[:, 0] * ids.size(1) + starts[:, 1]
            sizes = batch["image_grid_thw"].prod(-1) // self._image_config["spatial_merge_size"] ** 2
            ends = offsets[torch.searchsorted(offsets, starts, right=True)]
            if (starts + sizes > ends).any():
                raise ValueError("A GLM image cannot span multiple packed documents")
            if self.batch_transport is not None:
                packed["image_token_starts"] = starts
            else:
                packed.pop("image_token_starts", None)
        return packed


def _row_boundaries(ids: torch.Tensor, mask: torch.Tensor | None) -> set[int]:
    """Include both real token ends and padded row ends."""
    allowed = set(range(0, ids.numel() + 1, ids.size(1)))
    if mask is not None:
        allowed.update(i * ids.size(1) + n for i, n in enumerate(mask.sum(1).tolist()))
    return allowed


def _normalize_padding(batch: dict[str, Any], context: Any) -> None:
    """Allow one continuous row per example and isolate the collator's right padding."""
    ids = batch["input_ids"]
    mask = batch.get("attention_mask")
    ends = batch.get("cu_seq_lens")
    if ends is not None:
        # The collator emits an extra segment for a padded suffix, never a second document.
        boundaries = set(ends.tolist())
        allowed = _row_boundaries(ids, mask)
        if boundaries != allowed or ends.numel() != len(allowed) or (ends[1:] <= ends[:-1]).any():
            raise ValueError(f"Invalid GLM row boundaries or packed documents; boundaries={ends[:16].tolist()}")
    if mask is None or bool(mask.all()):
        return
    if mask.shape != ids.shape or not mask[:, 0].all() or (mask[:, 1:] > mask[:, :-1]).any():
        raise ValueError("GLM Omni requires right padding")
    # TP (including SP) still requires the collator's sequence alignment without CP.
    if context.cp_world_size == context.tp_world_size == 1 and ids.size(0) == 1:
        length = int(mask.sum())
        for name in OMNI_CP_TOKEN_FIELDS.intersection(batch):
            batch[name] = batch[name][:, :length]
        batch.pop("cu_seq_lens", None)
        return
    # KDA and causal KPool cannot propagate a suffix into the real prefix. Mask its
    # targets and exclude its queries from both the trunk and MTP indexer objectives.
    batch.pop("attention_mask")
    batch["loss_mask"] = batch["loss_mask"].bool() & mask.bool()
    batch["kl_query_mask"] = mask.bool()
    batch["kl_valid_count"] = mask.sum(1) if ids.size(0) > 1 else mask.sum()
