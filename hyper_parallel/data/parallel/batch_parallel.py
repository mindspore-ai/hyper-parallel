# Copyright 2025-2026 Huawei Technologies Co., Ltd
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
# pylint: disable=missing-apache-license-header

"""data.parallel.batch_parallel: CP-aware batch sharding.

``shard_batch_for_cp``: data-pipeline CP sharding (aligned with the THD
contract of the 02 collater); ``_shard_seq_lens_for_cp`` recomputes
seq_lens/seq_lens_padded per CP rank. ``CPBatchSharder`` slices
``input_ids``/``labels`` along the sequence dimension, optionally by packed ownership, and
``TPBatchBroadcaster`` moves the CP-local tensors and global sequence
boundaries to the target device, broadcasting metadata and tensor fields
to peer TP ranks (the canonical batch exists only on TP rank zero for the
active CP coordinate).

Split out of components/distributed/cp_utils.py in stage 4e; merged with
components/datasets/parallel/batch_parallel.py in stage 6 (05 §11.2).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.context_parallel.packed_layout import PackedCPLayout


def _pad_batch_for_cp(batch: dict[str, Any], pad_len: int) -> dict[str, Any]:
    """Pad sequence-dimension tensor fields for context parallelism."""
    padded = dict(batch)
    if pad_len <= 0:
        return padded

    pad_values = {"labels": -100, "input_ids": 0, "attention_mask": 0}
    for key, value in batch.items():
        if key == "qkv_format" or not isinstance(value, torch.Tensor) or value.ndim < 1:
            continue
        if key in ("seq_lens", "seq_lens_padded"):
            continue  # recomputed separately, not padded
        if key == "position_ids":
            # position_ids increment-pad: continue incrementing from the last value
            last = value[..., -1:].to(torch.long)
            increment = torch.arange(1, pad_len + 1, device=value.device,
                                     dtype=value.dtype)
            increment = increment.reshape(*([1] * (value.ndim - 1)), pad_len)
            pad_block = increment.expand(*value.shape[:-1], pad_len) + last
        else:
            shape = list(value.shape)
            shape[-1] = pad_len
            pad_block = torch.full(shape, pad_values.get(key, 0),
                                   dtype=value.dtype, device=value.device)
        padded[key] = torch.cat([value, pad_block], dim=-1)
    return padded


def shard_batch_for_cp(batch: dict[str, Any], cp_mesh: DeviceMesh) -> dict[str, Any]:
    """Shard the sequence-dim tensors of a batch along the CP mesh
    (05 §6.3.4 canonical).

    Contract (aligned with the 02 collater output):
      - input_ids/labels/position_ids: [B, S] int64
      - seq_lens / seq_lens_padded: [B, max_num_packs] int64, padded with the
        -1000 sentinel
      - qkv_format: "thd" (passthrough)

    Sharding strategy: pad to a multiple of 2*cp, then slice the token
    interval [cp_rank*chunk, (cp_rank+1)*chunk); the seq_lens family is
    recomputed separately (_shard_seq_lens_for_cp).

    Args:
        batch: Canonical token batch to shard.
        cp_mesh: Context-parallel process mesh.
    """
    cp_size = cp_mesh.size()
    if cp_size <= 1:
        return batch

    cp_rank = cp_mesh.get_local_rank()
    seq_len = batch["input_ids"].shape[1]
    pad_len = (-seq_len) % (cp_size * 2)
    chunk = (seq_len + pad_len) // cp_size
    lo = cp_rank * chunk
    hi = lo + chunk
    slc = slice(lo, hi)

    padded = _pad_batch_for_cp(batch, pad_len)

    out = {}
    for k, v in padded.items():
        if k in ("seq_lens", "seq_lens_padded"):
            continue
        if k == "qkv_format":
            out[k] = v
        elif isinstance(v, torch.Tensor) and v.ndim >= 1:
            out[k] = v[..., slc]
        else:
            out[k] = v

    if "seq_lens" in batch and "seq_lens_padded" in batch:
        out["seq_lens"], out["seq_lens_padded"] = _shard_seq_lens_for_cp(
            batch["seq_lens"], batch["seq_lens_padded"],
            cp_rank=cp_rank, chunk=chunk,
        )
    return out


def _shard_seq_lens_row(row_lens, row_padded, lo, hi):
    """Recompute one sample's pack lengths inside a CP shard."""
    local_lens, local_padded = [], []
    offset = 0
    for raw_len, raw_pad in zip(row_lens, row_padded):
        if raw_len == -1000:
            break
        pack_start = offset
        pack_end = offset + raw_pad
        offset = pack_end
        inter_start = max(pack_start, lo)
        inter_end = min(pack_end, hi)
        if inter_start >= inter_end:
            continue
        local_actual = max(min(pack_start + raw_len, hi) - max(pack_start, lo), 0)
        local_pad = inter_end - inter_start
        if local_actual > 0 or local_pad > 0:
            local_lens.append(local_actual)
            local_padded.append(local_pad)
    return local_lens, local_padded


def _shard_seq_lens_for_cp(seq_lens, seq_lens_padded, *, cp_rank: int, chunk: int):
    """Recompute seq_lens/seq_lens_padded per CP shard (preserving the -1000
    sentinel semantics).

    Walk the cumulative pack offsets of each sample (accumulated by
    seq_lens_padded); for each pack:
    - fully inside [lo, hi): kept as-is;
    - crossing the boundary: truncated to [lo, hi), with the actual /
      padding-inclusive lengths recomputed after truncation;
    - fully outside: skipped.
    The output is shifted to the local coordinate system; when
    max_local_packs=0 it is set to 1 to avoid an empty tensor.
    """
    lo = cp_rank * chunk
    hi = lo + chunk

    local_lens_b, local_lens_padded_b = [], []
    max_local_packs = 0
    for b in range(seq_lens.shape[0]):
        local_lens, local_padded = _shard_seq_lens_row(
            seq_lens[b].tolist(), seq_lens_padded[b].tolist(), lo, hi,
        )
        local_lens_b.append(local_lens)
        local_lens_padded_b.append(local_padded)
        max_local_packs = max(max_local_packs, len(local_lens))

    if max_local_packs == 0:
        max_local_packs = 1

    out_lens = torch.full((seq_lens.shape[0], max_local_packs), -1000,
                          dtype=seq_lens.dtype, device=seq_lens.device)
    out_padded = torch.full((seq_lens.shape[0], max_local_packs), -1000,
                            dtype=seq_lens_padded.dtype, device=seq_lens.device)
    for b in range(seq_lens.shape[0]):
        n = len(local_lens_b[b])
        if n > 0:
            out_lens[b, :n] = torch.tensor(
                local_lens_b[b], dtype=seq_lens.dtype, device=seq_lens.device)
            out_padded[b, :n] = torch.tensor(
                local_lens_padded_b[b], dtype=seq_lens_padded.dtype, device=seq_lens.device)
    return out_lens, out_padded


# ── DataLoader batch distribution (merged from components/datasets/parallel/batch_parallel.py, 05 §11.2) ──


def _validate_packed_boundaries(input_ids: torch.Tensor, cu_seq_lens: torch.Tensor) -> list[int]:
    """Validate document offsets before flattening destroys the original row shape."""
    if input_ids.ndim != 2:
        raise ValueError("Packed input_ids must have shape [batch, sequence]")
    batch_size, sequence_length = input_ids.shape
    if (not isinstance(cu_seq_lens, torch.Tensor) or cu_seq_lens.ndim != 1
            or cu_seq_lens.dtype not in (torch.int32, torch.int64)):
        raise ValueError("cu_seq_lens must be a 1D integer tensor before flattening")
    boundaries = cu_seq_lens.tolist()
    if (not boundaries or boundaries[0] != 0 or boundaries[-1] != input_ids.numel()
            or any(end <= start for start, end in zip(boundaries, boundaries[1:]))):
        raise ValueError("cu_seq_lens must strictly increase and cover the complete packed batch")
    boundary_set = set(boundaries)
    if any(row * sequence_length not in boundary_set for row in range(1, batch_size)):
        raise ValueError("cu_seq_lens must include every packed row boundary before flattening")

    return boundaries


def flatten_packed_batch(
        batch: Mapping[str, Any],
        cu_seq_lens: torch.Tensor,
        *,
        reset_position_ids: bool,
        labels_are_shifted: bool,
        token_fields: frozenset[str] | None = None,
        generate_position_ids: bool = True,
) -> dict[str, Any]:
    """Flatten packed token rows before CP without changing sampling or documents.

    Args:
        batch: Global batch with token fields shaped ``[B, S]``. Media coordinates
            must already use the flattened token coordinate system.
        cu_seq_lens: Global document offsets, including every original row end.
        reset_position_ids: Restart generated positions at document boundaries.
        labels_are_shifted: Whether labels already match their predicting token.
        token_fields: Additional aligned token fields, including modality tags.
        generate_position_ids: Generate missing positions unless owned by the runtime adapter.

    Returns:
        A new mapping with token fields shaped ``[1, B * S]``. Existing positions,
        ignored targets and padding validity retain their original token order.
        Unshifted labels additionally produce row-local ``shift_labels`` so loss
        shifting cannot join two rows or lose a target at a new CP boundary.
        Host metadata ``logical_batch_size`` retains the original row count for
        Trainer accounting after the physical batch dimension becomes one.
    """
    input_ids = batch["input_ids"]
    boundaries = _validate_packed_boundaries(input_ids, cu_seq_lens)
    batch_size, sequence_length = input_ids.shape

    prepared = dict(batch)
    prepared["logical_batch_size"] = batch.get("logical_batch_size", batch_size)
    if generate_position_ids and "position_ids" not in prepared:
        if reset_position_ids:
            positions = torch.arange(input_ids.numel(), device=input_ids.device, dtype=torch.long)
            for start, end in zip(boundaries, boundaries[1:]):
                positions[start:end] -= start
            prepared["position_ids"] = positions.reshape(input_ids.shape)
        else:
            prepared["position_ids"] = torch.arange(
                sequence_length, device=input_ids.device, dtype=torch.long,
            ).expand(batch_size, -1)
    if not labels_are_shifted and "shift_labels" not in prepared:
        labels = prepared["labels"]
        shifted = torch.full_like(labels, -100)
        shifted[:, :-1] = labels[:, 1:]
        prepared["shift_labels"] = shifted
        for field in ("loss_mask", "stream_loss_mask"):
            if field in prepared:
                mask = torch.zeros_like(prepared[field])
                mask[:, :-1] = prepared[field][:, 1:]
                prepared[field] = mask

    fields = {"input_ids", "labels", "position_ids", "shift_labels", "token_valid_mask",
              "loss_mask", "stream_loss_mask"}
    fields.update(token_fields or ())
    for field in fields:
        value = prepared.get(field)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor) or value.shape != input_ids.shape:
            raise ValueError(f"Packed token field {field!r} must match input_ids shape")
        prepared[field] = value.reshape(1, -1)
    return prepared


class CPBatchSharder:
    """Select CP token intervals, optionally using a precomputed packed text layout."""

    def __init__(
            self,
            parallel_context: DataLoaderParallelContext,
            token_fields: frozenset[str] | None = None,
    ) -> None:
        """Initialize context-parallel batch sharding.

        Args:
            parallel_context: DataLoader and TP/CP topology information.
            token_fields: Optional sequence fields to slice.
                When supplied, fields not listed here remain complete on each CP rank.
        """
        self.parallel_context = parallel_context
        self.token_fields = token_fields

    def shard(
            self,
            canonical_batch: Mapping[str, Any] | None,
            *,
            layout: PackedCPLayout | None = None,
    ) -> dict[str, Any] | None:
        """Shard text tokens, positions, targets and optional masks along the sequence dim.

        Args:
            canonical_batch: Normalized complete batch on TP rank zero, or ``None`` elsewhere.
            layout: Optional equal-token packed layout for text fields.

        Returns:
            CP-local token fields on TP rank zero; global document offsets stay unsharded.
        """
        if canonical_batch is None:
            cp_batch = None
            return cp_batch

        if self.token_fields is not None:
            if layout is not None:
                raise ValueError("Packed CP layout is supported only for text batches")
            return self._shard_configured_fields(canonical_batch)

        input_ids = canonical_batch["input_ids"]
        cp_batch = {
            "input_ids": input_ids,
            "labels": canonical_batch["labels"],
        }

        for field in ("position_ids", "shift_labels", "loss_mask", "token_valid_mask"):
            if field in canonical_batch:
                value = canonical_batch[field]
                if not isinstance(value, torch.Tensor) or value.shape != input_ids.shape:
                    raise ValueError(f"CP token field {field!r} must match input_ids shape")
                if field == "token_valid_mask" and value.dtype != torch.bool:
                    raise ValueError("token_valid_mask must be a bool tensor matching input_ids")
                cp_batch[field] = value

        cp_size = self.parallel_context.cp_world_size
        if layout is not None:
            cp_batch = self._select_packed_rows(cp_batch, layout)
        elif cp_size > 1:
            seq_len = input_ids.shape[1]
            if seq_len % cp_size != 0:
                raise ValueError(f"seq_len ({seq_len}) must be divisible by cp_size ({cp_size})")

            cp_rank = self.parallel_context.cp_rank
            for field, value in cp_batch.items():
                local_value = torch.chunk(value, cp_size, dim=1)[cp_rank]
                cp_batch[field] = local_value.contiguous()

        if "logical_batch_size" in canonical_batch:
            cp_batch["logical_batch_size"] = canonical_batch["logical_batch_size"]
        return cp_batch

    def _select_packed_rows(self, batch: dict[str, torch.Tensor], layout: PackedCPLayout) -> dict[str, torch.Tensor]:
        """Select each field with the same permutation, transferring indices once per source device."""
        context = self.parallel_context
        if (layout.cp_rank, layout.cp_size) != (context.cp_rank, context.cp_world_size):
            raise ValueError("Packed CP layout must match the batch sharding coordinate")
        shape = (1, layout.cu_seq_lens[-1])
        if any(value.shape != shape for value in batch.values()):
            raise ValueError("Packed CP requires one complete record and aligned token fields")
        if "token_valid_mask" in batch and not bool(batch["token_valid_mask"].all()):
            raise ValueError("Packed CP requires full records without padding")
        indices = layout.local_token_indices
        devices = {value.device for value in batch.values()}
        rows = {device: indices.to(device) for device in devices}
        return {key: value.index_select(1, rows[value.device]) for key, value in batch.items()}

    @staticmethod
    def _extend_cu_seq_lens(cp_batch: dict[str, Any], sequence_length: int, pad_length: int) -> None:
        """Keep packed sequence boundaries aligned with token padding."""

        if "cu_seq_lens" not in cp_batch:
            return

        boundaries = cp_batch["cu_seq_lens"].reshape(-1)

        if int(boundaries[0]) != 0 or int(boundaries[-1]) != sequence_length:
            raise ValueError("cu_seq_lens must cover the complete CP input sequence")

        if pad_length:
            boundaries = torch.cat((boundaries, boundaries[-1:] + pad_length))

        cp_batch["cu_seq_lens"] = boundaries

    def _shard_configured_fields(self, canonical_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Slice aligned token fields and preserve global boundaries and media.

        Example:
            CP=2, TP=4: collate supplies [1, 24], then each CP rank
            receives [1, 12]. A length of 18 is rejected here.
        """
        cp_batch = dict(canonical_batch)
        cp_size = self.parallel_context.cp_world_size
        alignment = cp_size * self.parallel_context.tp_world_size

        if cp_size == 1 and alignment == 1:
            return cp_batch

        input_ids = cp_batch["input_ids"]

        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("Configured CP sharding requires input_ids with shape [batch, sequence]")

        sequence_length = input_ids.shape[1]

        if sequence_length % alignment:
            raise ValueError(
                f"sequence_length ({sequence_length}) must be divisible by tp_size * cp_size ({alignment}); "
                "align token fields in collate_fn before get_batch"
            )

        if "cu_seq_lens" in cp_batch:
            boundaries = cp_batch["cu_seq_lens"].reshape(-1)

            if boundaries.numel() < 2 or int(boundaries[0]) != 0 or int(boundaries[-1]) != input_ids.numel():
                raise ValueError("cu_seq_lens must cover the complete CP input batch")

            cp_batch["cu_seq_lens"] = boundaries

        chunk_length = sequence_length // cp_size
        local_start = self.parallel_context.cp_rank * chunk_length
        local_end = local_start + chunk_length

        # Slice each row's sequence axis; boundary and media metadata stay global.
        for field in self.token_fields:
            if field not in cp_batch:
                continue

            value = cp_batch[field]

            if not torch.is_tensor(value) or value.ndim != 2 or value.shape != input_ids.shape:
                raise ValueError(f"CP token field {field!r} must match input_ids shape")

            cp_batch[field] = value[:, local_start:local_end].contiguous()

        return cp_batch


class TPBatchBroadcaster:
    """Broadcast CP-local batch fields within one TP group."""

    def __init__(
            self,
            parallel_context: DataLoaderParallelContext,
            device: Any,
    ) -> None:
        """Initialize tensor-parallel batch transport.

        Args:
            parallel_context: DataLoader and TP/CP topology information.
            device: Device receiving the broadcast batch.
        """
        self.parallel_context = parallel_context
        self.device = device

    def broadcast(
            self,
            cp_local_batch: Mapping[str, Any] | None,
            cu_seq_lens: Any = None,
            *,
            broadcast_all_fields: bool = False,
    ) -> dict[str, Any]:
        """Broadcast CP-local fields and global boundaries across TP ranks.

        Args:
            cp_local_batch: CP-local fields on source owners, or ``None`` elsewhere.
                When ``tp_source_rank=None``, every rank already has its fields
                and this method only normalizes device and dtype.
            cu_seq_lens: Global sequence boundaries, unsharded across CP ranks.
            broadcast_all_fields: Preserve heterogeneous Omni fields and dtypes.

        Returns:
            Local batch populated on every TP rank.
        """
        if broadcast_all_fields:
            parallel_batch = self._broadcast_mapping(cp_local_batch)
            return parallel_batch

        tp_rank = self.parallel_context.tp_rank
        source_rank = self.parallel_context.tp_source_rank
        if source_rank is None or tp_rank == source_rank:
            field_dtypes = {"token_valid_mask": torch.bool, "loss_mask": torch.float32}
            parallel_batch = {
                field: value.to(self.device, dtype=field_dtypes.get(field, torch.int64), non_blocking=True)
                for field, value in cp_local_batch.items() if field != "logical_batch_size"
            }
            if "logical_batch_size" in cp_local_batch:
                parallel_batch["logical_batch_size"] = cp_local_batch["logical_batch_size"]
            local_cu_seq_lens = None
            if cu_seq_lens is not None:
                local_cu_seq_lens = cu_seq_lens.to(self.device, dtype=torch.int32, non_blocking=True)
        else:
            parallel_batch = None
            local_cu_seq_lens = None

        tp_size = self.parallel_context.tp_world_size
        if source_rank is None or tp_size <= 1:
            parallel_batch["cu_seq_lens"] = local_cu_seq_lens
            return parallel_batch

        parallel_batch, local_cu_seq_lens = self._broadcast_text_shapes(parallel_batch, local_cu_seq_lens)
        tp_group = self.parallel_context.tp_group

        # Broadcast only model fields that cannot be regenerated locally.
        for field in ("input_ids", "labels"):
            tensor = parallel_batch.get(field)
            if tensor is None:
                raise ValueError(f"parallel batch requires {field!r}")

            dist.broadcast(tensor, group=tp_group, group_src=source_rank)

        for field in ("token_valid_mask", "position_ids", "shift_labels", "loss_mask"):
            if field in parallel_batch:
                dist.broadcast(parallel_batch[field], group=tp_group, group_src=source_rank)

        # Packed boundaries remain global across CP ranks and variable in size.
        if local_cu_seq_lens is not None:
            dist.broadcast(local_cu_seq_lens, group=tp_group, group_src=source_rank)

        parallel_batch["cu_seq_lens"] = local_cu_seq_lens

        return parallel_batch

    def _broadcast_text_shapes(self, parallel_batch, local_cu_seq_lens):
        """Agree on optional token fields and dynamic shapes before allocating receivers."""
        tp_rank = self.parallel_context.tp_rank
        source_rank = self.parallel_context.tp_source_rank
        # Dynamic Online batches do not have a fixed local sequence length.
        # Broadcast compact shape metadata before receivers allocate tensors.
        optional_fields = {"token_valid_mask": torch.bool, "position_ids": torch.int64,
                           "shift_labels": torch.int64, "loss_mask": torch.float32}
        if tp_rank == source_rank:
            batch_size, seq_len = parallel_batch["input_ids"].shape
            num_boundaries = 0 if local_cu_seq_lens is None else local_cu_seq_lens.numel()
            batch_meta = torch.tensor(
                [batch_size, seq_len, num_boundaries,
                 sum(1 << i for i, field in enumerate(optional_fields) if field in parallel_batch),
                 parallel_batch.get("logical_batch_size", batch_size)],
                dtype=torch.int64,
                device=self.device,
            )
        else:
            batch_meta = torch.empty((5,), dtype=torch.int64, device=self.device)

        tp_group = self.parallel_context.tp_group
        dist.broadcast(batch_meta, group=tp_group, group_src=source_rank)

        # Non-source TP ranks allocate the same device shapes and dtypes.
        if tp_rank != source_rank:
            batch_size, seq_len, num_boundaries, optional_mask, logical_batch_size = batch_meta.tolist()
            shape = (batch_size, seq_len)
            parallel_batch = {
                "input_ids": torch.empty(shape, dtype=torch.int64, device=self.device),
                "labels": torch.empty(shape, dtype=torch.int64, device=self.device),
            }
            if logical_batch_size != batch_size:
                parallel_batch["logical_batch_size"] = logical_batch_size
            for i, (field, dtype) in enumerate(optional_fields.items()):
                if optional_mask & (1 << i):
                    parallel_batch[field] = torch.empty(shape, dtype=dtype, device=self.device)
            if num_boundaries > 0:
                local_cu_seq_lens = torch.empty((num_boundaries,), dtype=torch.int32, device=self.device)

        return parallel_batch, local_cu_seq_lens

    def _broadcast_mapping(self, cp_local_batch: Mapping[str, Any] | None) -> dict[str, Any]:
        """Broadcast variable-shaped Omni tensors and scalar metadata."""
        source_rank = self.parallel_context.tp_source_rank
        if source_rank is None or self.parallel_context.tp_world_size == 1:
            parallel_batch = self._move_mapping_to_device(cp_local_batch)
            return parallel_batch

        is_source = self.parallel_context.tp_rank == source_rank
        if is_source:
            parallel_batch = self._move_mapping_to_device(cp_local_batch)
            metadata = []
            for name, value in parallel_batch.items():
                if torch.is_tensor(value):
                    metadata.append((name, tuple(value.shape), value.dtype, None))
                else:
                    metadata.append((name, None, None, value))
        else:
            parallel_batch = {}
            metadata = None
        object_list = [metadata]
        dist.broadcast_object_list(
            object_list, group=self.parallel_context.tp_group, group_src=source_rank, device=self.device
        )
        for name, shape, dtype, value in object_list[0]:
            if shape is None:
                parallel_batch[name] = value
                continue
            if not is_source:
                parallel_batch[name] = torch.empty(shape, dtype=dtype, device=self.device)
            dist.broadcast(parallel_batch[name], group=self.parallel_context.tp_group, group_src=source_rank)
        return parallel_batch

    def _move_mapping_to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Transfer Omni tensors without changing their native dtypes."""
        return {
            field: value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
            for field, value in batch.items()
        }


def broadcast_batch_mapping(batch: Mapping[str, Any] | None, group: dist.ProcessGroup,
                            source_rank: int, device: Any) -> dict[str, Any]:
    """Broadcast heterogeneous decoder fields from their owner to a process group.

    Args:
        batch: Mapping at the source rank.
        group: Consumer process group.
        source_rank: Source index within the group.
        device: Target tensor device.
    """
    is_source = dist.get_rank(group) == source_rank
    if is_source:
        parallel_batch = {name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                          for name, value in batch.items()}
        metadata = []
        for name, value in parallel_batch.items():
            if torch.is_tensor(value):
                metadata.append((name, tuple(value.shape), value.dtype, None))
            else:
                metadata.append((name, None, None, value))
    else:
        parallel_batch = {}
        metadata = None
    object_list = [metadata]
    dist.broadcast_object_list(
        object_list, group=group, group_src=source_rank, device=device
    )
    for name, shape, dtype, value in object_list[0]:
        if shape is None:
            parallel_batch[name] = value
            continue
        if not is_source:
            parallel_batch[name] = torch.empty(shape, dtype=dtype, device=device)
        dist.broadcast(parallel_batch[name], group=group, group_src=source_rank)
    return parallel_batch
