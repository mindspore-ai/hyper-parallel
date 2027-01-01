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
"""Build one model and loss batch from a DataLoader iterator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from hyper_parallel.trainer.runtime.monitor.interface import report_statistics
from hyper_parallel.data.batching.runtime_input import (
    AttentionRuntime,
    IndexedBoundaryResolver,
    OnlineBoundaryResolver,
    PackedAttentionRuntime,
    RuntimeInputAdapter,
)
from hyper_parallel.data.parallel.batch_parallel import broadcast_batch_mapping, flatten_packed_batch
from hyper_parallel.data.constants import (
    OMNI_CP_TOKEN_FIELDS,
    OMNI_INTERNAL_FIELDS,
    OMNI_LOSS_INPUT_FIELDS,
)
from hyper_parallel.data.dataset_logging import get_dataset_logger
from hyper_parallel.data.offline.data_config import resolve_dataset_type
from hyper_parallel.data.offline.dataset import GPTDataset, SFTFromMRDataset
from hyper_parallel.data.parallel import (
    CPBatchSharder,
    DataLoaderParallelContext,
    TPBatchBroadcaster,
    create_dataloader_parallel_context,
)

logger = get_dataset_logger(__name__)


class OmniParallelBatch:
    """Validate collate-aligned Omni batches, shard over CP, and broadcast over TP."""

    def __init__(
            self,
            *,
            mesh_context: Any,
            device: Any,
            pp_shared_data: bool = False,
            mpipe: bool = False,
            runtime_input_adapter: RuntimeInputAdapter | None = None,
            dataloader_context: DataLoaderParallelContext | None = None,
            data_config: Mapping[str, Any] | None = None,
    ) -> None:
        """Create the DataLoader ownership and TP/CP transport context.

        Args:
            mesh_context: Trainer mesh exposing TP, CP, and PP sizes.
            device: Destination model device.
            pp_shared_data: Whether pipeline stages share the source batch.
            mpipe: Read vision payloads on their MPipe owner and share decoder fields.
            runtime_input_adapter: Provider of additional forward inputs.
            data_config: Dataset cache settings used by DataLoader ownership.
            dataloader_context: Shared ownership and transport policy from the Trainer.
        """
        # if encoder_dp:
        #     raise NotImplementedError("OmniParallelBatch encoder_dp image-bucket distribution is not implemented")

        if runtime_input_adapter is not None and not isinstance(runtime_input_adapter, RuntimeInputAdapter):
            raise TypeError("OmniParallelBatch runtime_input_adapter must be a RuntimeInputAdapter")

        if pp_shared_data:
            raise NotImplementedError("OmniParallelBatch does not support pp_shared_data")
        # Each PP coordinate reads the same deterministic DP sample stream;
        # TP broadcast and CP slicing remain local to that physical stage.

        source_config = data_config or {}
        self.parallel_context = dataloader_context or create_dataloader_parallel_context(
            mesh_context,
            data_index_cache=bool(source_config.get("data_index_cache", False)),
            shared_storage=not bool(source_config.get("no_shared_storage", False)),
        )
        if not self.parallel_context.distributed_enabled and (
                int(getattr(mesh_context, "tp_size", 1)) > 1 or int(getattr(mesh_context, "cp_size", 1)) > 1
        ):
            raise ValueError("OmniParallelBatch requires an initialized process group for TP or CP")

        self.mpipe_mesh = mesh_context.pp_mesh if mpipe else None
        self.device = device
        self.statistics_callback = None
        self.sequence_parallel = bool(mesh_context.sequence_parallel)
        self.runtime_input_adapter = runtime_input_adapter
        self.cp_sharder = CPBatchSharder(self.parallel_context, token_fields=OMNI_CP_TOKEN_FIELDS)
        self.tp_broadcaster = TPBatchBroadcaster(self.parallel_context, device)
        self.batch_transport = None
        self._batch_index = 0

    def __call__(
            self,
            data_iterator: Any,
            *,
            external_batch: Mapping[str, Any] | None = None,
            mpipe_owner: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read on source owners, slice for CP, and distribute only if needed."""
        self._batch_index += 1
        source_batch = None
        local_batch = None

        if self.parallel_context.build_on_rank():
            logger.debug("Omni get_batch: batch=%d source_read_begin", self._batch_index, enabled=True)
            source_batch = external_batch if external_batch is not None else next(data_iterator)
            if not isinstance(source_batch, Mapping):
                raise TypeError("Omni DataLoader must yield a mapping batch")

            if self.mpipe_mesh is not None:
                source_batch = self._mpipe_source_batch(source_batch, mpipe_owner)

        if source_batch is not None:
            normalized_batch = self._normalize_source_batch(source_batch)
            report_statistics("dataset", self, batch=normalized_batch)
            adapter = self.runtime_input_adapter
            if (adapter is not None and adapter.requires_flattened_packed_batch
                    and normalized_batch["input_ids"].shape[0] > 1):
                normalized_batch = flatten_packed_batch(
                    adapter.prepare_packed_batch(normalized_batch), normalized_batch["cu_seq_lens"],
                    reset_position_ids=False, labels_are_shifted=False, token_fields=OMNI_CP_TOKEN_FIELDS,
                    generate_position_ids="position_ids" not in adapter.runtime_input_fields(),
                )
            local_batch = self.cp_sharder.shard(normalized_batch)
            logger.debug(
                "Omni get_batch: batch=%d source_ready global_shape=%s local_shape=%s tp=%d cp=%d cp_rank=%d",
                self._batch_index, tuple(normalized_batch["input_ids"].shape),
                tuple(local_batch["input_ids"].shape), self.parallel_context.tp_world_size,
                self.parallel_context.cp_world_size, self.parallel_context.cp_rank, enabled=True,
            )

        transport_inputs = {}

        if self.batch_transport is None:
            device_batch = self.tp_broadcaster.broadcast(local_batch, broadcast_all_fields=True)
        elif self.mpipe_mesh is not None:
            device_batch, transport_inputs = self.batch_transport(
                local_batch, self.tp_broadcaster, mpipe_owner=mpipe_owner,
            )
        else:
            device_batch, transport_inputs = self.batch_transport(local_batch, self.tp_broadcaster)

        runtime_inputs = self._build_runtime_inputs(device_batch)
        model_inputs, loss_inputs = self._split_model_and_loss_inputs(device_batch)

        if set(transport_inputs).intersection((*device_batch, *runtime_inputs)):
            raise ValueError("batch transport cannot replace Omni model or runtime inputs")

        model_inputs.update(runtime_inputs)
        model_inputs.update(transport_inputs)
        # Shapes are host metadata; inspecting device tensor values here can stall collectives.
        logger.debug(
            "Omni get_batch: batch=%d transport_ready fields=%s runtime_fields=%s",
            self._batch_index,
            {field: tuple(value.shape) for field, value in device_batch.items() if torch.is_tensor(value)},
            list(runtime_inputs), enabled=True,
        )

        return model_inputs, loss_inputs

    def _mpipe_source_batch(self, batch: Mapping[str, Any], owner: int | None) -> Mapping[str, Any] | None:
        """Share decoder fields across stages while keeping image patches on the owner."""
        if owner is None:
            raise ValueError("MPipe batch requires its visual owner rank")
        is_owner = self.mpipe_mesh.get_local_rank() == owner
        if self.batch_transport is not None:
            # Encoder transport needs the owner's original CPU metadata before sharding.
            return batch if is_owner else None
        fields = dict(batch) if is_owner else None
        pixels = fields.pop("pixel_values", None) if fields is not None else None
        shared = broadcast_batch_mapping(fields, self.mpipe_mesh.get_group(), owner, self.device)
        if pixels is not None:
            shared["pixel_values"] = pixels
        return shared

    @staticmethod
    def _normalize_source_batch(source_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Validate required fields and derive the default loss mask."""
        batch = dict(source_batch)
        if "input_ids" not in batch:
            raise ValueError("Omni batch must contain input_ids")

        if "labels" not in batch:
            raise ValueError("Omni batch must contain labels")

        if "loss_mask" not in batch:
            batch["loss_mask"] = batch["labels"] >= 0
        if "cu_seq_lens" in batch:
            batch["cu_seq_lens"] = batch["cu_seq_lens"].reshape(-1)
        return batch

    def _build_runtime_inputs(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Call the configured model hook after TP/CP batch transport."""
        if self.runtime_input_adapter is None:
            return {}

        runtime_inputs = self.runtime_input_adapter.build(
            batch=batch, parallel_context=self.parallel_context,
            options={"sequence_parallel": self.sequence_parallel},
        )
        collisions = set(batch).intersection(runtime_inputs)
        if collisions:
            raise ValueError(
                "runtime inputs cannot replace Omni model inputs: "
                f"{sorted(collisions)}"
            )

        return runtime_inputs

    @staticmethod
    def _split_model_and_loss_inputs(
            batch: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Keep processor fields as model inputs and isolate internal metadata."""
        model_inputs = {}
        loss_inputs = {}
        for field, value in batch.items():
            if field not in OMNI_INTERNAL_FIELDS:
                model_inputs[field] = value
            if field in OMNI_LOSS_INPUT_FIELDS:
                loss_inputs[field] = value
        return model_inputs, loss_inputs


class TextParallelBatch:
    """Define the DataLoader-to-forward-batch processing boundary.

    The runtime reads data only on TP rank zero at every CP coordinate, keeps
    global sequence boundaries, shards token fields for CP, broadcasts the
    local fields across TP, and then builds common attention inputs.
    """

    def __init__(
            self,
            mesh_context: Any,
            device: Any,
            tokenizer: Any,
            data_config: Mapping[str, Any],
            pp_shared_data: bool,
            *,
            source_type: str,
            attention_mode: str = "dense",
            causal: bool = True,
            sliding_window: int | None = None,
            reset_position_ids: bool = False,
            reset_attention_mask: bool = False,
            eod_mask_loss: bool = False,
            runtime_input_adapter: RuntimeInputAdapter | None = None,
            dataloader_context: DataLoaderParallelContext | None = None,
    ) -> None:
        """Initialize the batch runtime and its parallel execution context.

        Args:
            mesh_context: Trainer mesh used to create DataLoader parallel state.
            device: Device receiving the DataLoader batch.
            tokenizer: Tokenizer providing EOD and padding token semantics.
            data_config: Dataset options used to build runtime LTR fields.
            pp_shared_data: Whether pipeline stages share the prepared batch.
            source_type: ``online``, ``offline``, or ``packed_text`` batch contract.
                Packed text provides input_ids, shifted labels, and explicit cu_seq_lens.
            attention_mode: ``dense`` or ``compressed`` attention representation.
            causal: Whether attention uses left-to-right causal semantics.
            sliding_window: Sliding-window size, or ``None`` for full attention.
            reset_position_ids: Whether positions restart at sequence boundaries.
            reset_attention_mask: Whether EOD starts an independent attention sequence.
            eod_mask_loss: Whether EOD tokens are excluded from the loss.
            runtime_input_adapter: Optional model-owned forward-input extension.
            dataloader_context: Shared ownership and transport policy from the Trainer.
        """
        # pylint: disable=too-many-locals

        self.parallel_context = dataloader_context or create_dataloader_parallel_context(
            mesh_context,
            data_index_cache=bool(data_config.get("data_index_cache", False)),
            shared_storage=not bool(data_config.get("no_shared_storage", False)),
        )
        self.device = device
        self.statistics_callback = None
        self.tokenizer = tokenizer
        self.data_config = dict(data_config)
        self.source_type = source_type
        self.causal = causal
        self.sliding_window = sliding_window

        if runtime_input_adapter is not None and not isinstance(
                runtime_input_adapter, RuntimeInputAdapter
        ):
            raise TypeError("TextParallelBatch runtime_input_adapter must be a RuntimeInputAdapter")

        self.runtime_input_adapter = runtime_input_adapter
        self._batch_flow_logged = False

        self.boundary_resolver = self._build_boundary_resolver(source_type, tokenizer)

        self.pp_shared_data = pp_shared_data
        self.labels_are_shifted = bool(self.data_config.get("labels_are_shifted", True))
        create_attention_mask = bool(
            self.data_config.get("create_attention_mask_in_dataloader", attention_mode == "dense")
        )
        self.eod_mask_loss = eod_mask_loss or bool(self.data_config.get("eod_mask_loss", False))
        self.is_sft_dataset = self._check_offline_dataset()
        self._validate_attention_inputs(attention_mode, create_attention_mask)
        if self.balance_cp_inputs:
            self._validate_packed_cp_inputs(mesh_context, pp_shared_data, attention_mode, causal, sliding_window)
        self.cp_sharder = CPBatchSharder(self.parallel_context)
        self.tp_broadcaster = TPBatchBroadcaster(self.parallel_context, device)

        self.reset_position_ids = (
            reset_position_ids or bool(self.data_config.get("reset_position_ids", False))
            or source_type == "packed_text"
            or bool(self.data_config.get("inter_document_masking", False))
        )
        resolved_reset_attention_mask = (
            reset_attention_mask
            or bool(self.data_config.get("reset_attention_mask", False))
            or source_type in {"online", "packed_text"}
            or self.is_sft_dataset
            or bool(self.data_config.get("inter_document_masking", False))
        )
        self.attention_runtime = AttentionRuntime(
            mode=attention_mode,
            create_mask=create_attention_mask,
            reset_mask=resolved_reset_attention_mask,
            sliding_window=sliding_window,
        )

    @staticmethod
    def _build_boundary_resolver(source_type: str, tokenizer: Any) -> OnlineBoundaryResolver | IndexedBoundaryResolver:
        """Select sequence-boundary handling for the source's input_ids batch."""

        if source_type in {"online", "packed_text"}:
            boundary_resolver = OnlineBoundaryResolver()
            return boundary_resolver

        if source_type == "offline":
            boundary_resolver = IndexedBoundaryResolver(getattr(tokenizer, "eod", None))
            return boundary_resolver

        raise ValueError(f"Unsupported batch source type: {source_type!r}")

    @property
    def balance_cp_inputs(self) -> bool:
        """Whether this adapter changes token ownership before the model runs."""
        return (isinstance(self.runtime_input_adapter, PackedAttentionRuntime)
                and self.runtime_input_adapter.cp_load_balance != "none")

    def _validate_packed_cp_inputs(self, mesh_context: Any, pp_shared_data: bool, attention_mode: str,
                                   causal: bool, sliding_window: int | None) -> None:
        """Reject token sharding when the surrounding parallel axes cannot preserve the layout."""
        if (self.parallel_context.tp_world_size != 1 or self.parallel_context.cp_world_size < 2
                or pp_shared_data or getattr(mesh_context, "pp_size", 1) != 1):
            raise ValueError("Packed CP input balancing requires CP > 1, TP = PP = 1 and no shared pipeline data")
        if attention_mode != "compressed" or not causal or sliding_window is not None:
            raise ValueError("Packed CP input balancing requires compressed full causal attention")

    def _check_offline_dataset(self) -> bool:
        """Validate the indexed label contract and identify prepared SFT records."""
        dataset_spec = self.data_config.get("low_level_dataset")
        if self.source_type != "offline" or dataset_spec is None:
            return False
        dataset_type = resolve_dataset_type(dataset_spec)
        if (dataset_type is GPTDataset and not self.labels_are_shifted
                and isinstance(self.runtime_input_adapter, PackedAttentionRuntime)):
            raise ValueError("Indexed GPT records already carry next-token targets, use labels_are_shifted=True")
        return issubclass(dataset_type, SFTFromMRDataset)

    def _validate_attention_inputs(self, attention_mode: str, create_attention_mask: bool) -> None:
        """Require shifted labels and document isolation for prepared text records."""

        if self.source_type == "packed_text":
            if not self.labels_are_shifted:
                raise ValueError("Packed text batches require shifted labels; labels_are_shifted must be True")
            if not create_attention_mask or (attention_mode == "compressed" and self.runtime_input_adapter is None):
                raise ValueError(
                    "Packed text batches require document-boundary attention: enable "
                    "create_attention_mask_in_dataloader and supply a runtime_input_adapter for compressed attention"
                )

        if self.is_sft_dataset:
            if not self.labels_are_shifted or self.eod_mask_loss or not self.causal:
                raise ValueError("Prepared records require shifted labels, causal attention and eod_mask_loss=False")

            if (attention_mode == "compressed" or not create_attention_mask) and self.runtime_input_adapter is None:
                raise ValueError("Prepared records without a dense mask require a boundary-aware runtime adapter")

    def __call__(
            self,
            data_iterator: Any,
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """Build model and loss inputs for one forward-backward step.

        Args:
            data_iterator: Iterator yielding one collated Indexed or Online batch.

        Returns:
            Model inputs and loss inputs for one forward-backward step.
        """
        canonical_batch = self._read_source_batch(data_iterator)
        cu_seq_lens = self._resolve_sequence_boundaries(canonical_batch)
        if canonical_batch is not None:
            report_statistics(
                "dataset", self, batch={**canonical_batch, "cu_seq_lens": cu_seq_lens},
                labels_are_shifted=self.labels_are_shifted,
                eod_mask_loss=self.eod_mask_loss, eod_token_id=getattr(self.tokenizer, "eod", None),
            )
        cp_input = canonical_batch
        packed_text = isinstance(self.runtime_input_adapter, PackedAttentionRuntime) and (
            self.source_type == "packed_text" or self.balance_cp_inputs
        )
        if (canonical_batch is not None and self.runtime_input_adapter is not None
                and (packed_text or self.runtime_input_adapter.requires_flattened_packed_batch)
                and canonical_batch["input_ids"].shape[0] > 1):
            if not self.labels_are_shifted and "shift_labels" not in canonical_batch:
                cp_input = {**canonical_batch, "loss_mask": self._build_loss_mask(canonical_batch)}
            cp_input = flatten_packed_batch(
                self.runtime_input_adapter.prepare_packed_batch(cp_input), cu_seq_lens,
                reset_position_ids=self.reset_position_ids, labels_are_shifted=self.labels_are_shifted,
                generate_position_ids=not (packed_text and self.reset_position_ids),
            )
        if self.balance_cp_inputs:
            parallel_batch = self._balanced_text_batch(cp_input, cu_seq_lens)
        else:
            cp_local_batch = self.cp_sharder.shard(cp_input)
            parallel_batch = self.tp_broadcaster.broadcast(cp_local_batch, cu_seq_lens)
        self._log_batch_flow(canonical_batch, parallel_batch)

        if "position_ids" not in parallel_batch:
            parallel_batch["position_ids"] = self._build_local_position_ids(
                parallel_batch["input_ids"], parallel_batch["cu_seq_lens"],
            )

        loss_mask = self._build_loss_mask(parallel_batch)
        parallel_batch["loss_mask"] = loss_mask
        runtime_inputs = self._build_runtime_inputs(parallel_batch)

        model_inputs, loss_inputs = self._split_model_and_loss_inputs(
            parallel_batch,
            runtime_inputs,
        )

        return model_inputs, loss_inputs

    def _balanced_text_batch(self, batch: Mapping[str, Any], cu_seq_lens: torch.Tensor) -> dict[str, Any]:
        """Shift in logical order, then select one rank's physical token and position rows."""
        if batch.get("attention_mask") is not None:
            raise ValueError("Packed CP input balancing does not accept an explicit attention mask")
        boundaries = tuple(cu_seq_lens.tolist())
        layout = self.runtime_input_adapter.build_cp_layout(
            boundaries, self.parallel_context, self.device,
        )
        if not self.labels_are_shifted and "shift_labels" not in batch:
            batch = flatten_packed_batch(
                {**batch, "loss_mask": self._build_loss_mask(batch)}, cu_seq_lens,
                reset_position_ids=self.reset_position_ids, labels_are_shifted=False, generate_position_ids=False,
            )
        local = self.cp_sharder.shard(batch, layout=layout)
        if "position_ids" not in local:
            local["position_ids"] = layout.position_ids(self.reset_position_ids)
        # PackedAttentionRuntime reads the host tuple. Avoid a device round trip for offsets.
        result = self.tp_broadcaster.broadcast(local)
        result["cu_seq_lens"] = cu_seq_lens
        result["packed_cp_layout"] = layout
        return result

    def _build_runtime_inputs(
            self,
            parallel_batch: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Build common attention inputs plus a model-owned extension."""
        runtime_inputs = self.attention_runtime.build(
            batch=parallel_batch,
            parallel_context=self.parallel_context,
        )
        if self.runtime_input_adapter is None:
            return runtime_inputs

        model_runtime_inputs = self.runtime_input_adapter.build(
            batch=parallel_batch,
            parallel_context=self.parallel_context,
            options={
                "source_type": self.source_type,
                "attention_mode": self.attention_runtime.mode,
                "causal": self.causal,
                "sliding_window": self.sliding_window,
            },
        )
        collisions = set(runtime_inputs).intersection(model_runtime_inputs)
        if collisions:
            raise ValueError(
                "model runtime inputs cannot replace common attention inputs: "
                f"{sorted(collisions)}"
            )

        runtime_inputs.update(model_runtime_inputs)
        return runtime_inputs

    def _log_batch_flow(
            self,
            canonical_batch: Mapping[str, Any] | None,
            parallel_batch: Mapping[str, Any],
    ) -> None:
        """Log the resolved source and parallel batch shapes once."""
        if not self._batch_flow_logged:
            source_shape = None if canonical_batch is None else tuple(canonical_batch["input_ids"].shape)
            local_shape = tuple(parallel_batch["input_ids"].shape)
            num_boundaries = 0 if parallel_batch["cu_seq_lens"] is None else parallel_batch["cu_seq_lens"].numel()
            logger.debug(
                "Parallel batch flow: source=%s, tp_rank=%d/%d, cp_rank=%d/%d, "
                "source_owner=%s, source_shape=%s, local_shape=%s, global_boundaries=%d",
                self.source_type,
                self.parallel_context.tp_rank,
                self.parallel_context.tp_world_size,
                self.parallel_context.cp_rank,
                self.parallel_context.cp_world_size,
                canonical_batch is not None,
                source_shape,
                local_shape,
                num_boundaries,
                enabled=True,
            )
            self._batch_flow_logged = True

    def _read_source_batch(self, data_iterator: Any) -> Mapping[str, Any] | None:
        """Advance the source only on ranks selected by the shared context."""
        if self.parallel_context.build_on_rank():
            source_batch = next(data_iterator)
        else:
            source_batch = None

        return source_batch

    def _resolve_sequence_boundaries(
            self,
            canonical_batch: Mapping[str, Any] | None,
    ) -> Any:
        """Resolve global leading-zero cumulative sequence boundaries."""
        if canonical_batch is None:
            return None
        offsets = canonical_batch.get("cu_seq_lens")
        # Native default collation keeps a row dimension even for one packed record.
        if self.balance_cp_inputs or (
            self.source_type == "packed_text" and isinstance(self.runtime_input_adapter, PackedAttentionRuntime)
            and (canonical_batch["input_ids"].shape[0] > 1 or getattr(offsets, "ndim", 0) == 2)
        ):
            # Validate before an adapter can cast fractional offsets or infer boundaries from EOD.
            ids = canonical_batch["input_ids"]
            if ids.ndim != 2 or ids.numel() == 0:
                raise ValueError("Packed CP input balancing requires nonempty [batch, sequence] input_ids")
            if not isinstance(offsets, torch.Tensor) or offsets.dtype not in (torch.int32, torch.int64):
                raise ValueError("Packed CP input balancing requires explicit integer global cu_seq_lens")
            if offsets.ndim == 1 and ids.shape[0] > 1:
                # Keep the original precision until flatten_packed_batch validates every row boundary.
                return offsets
            if offsets.ndim == 1:
                offsets = offsets.unsqueeze(0)
            if offsets.ndim != 2:
                raise ValueError("Packed CP requires global or per-row cu_seq_lens")
            return IndexedBoundaryResolver(None).resolve({"input_ids": ids, "cu_seq_lens": offsets})
        return self.boundary_resolver.resolve(canonical_batch)

    def _build_local_position_ids(
            self,
            input_ids: Any,
            cu_seq_lens: Any,
    ) -> Any:
        """Build position IDs for the current CP slice on every TP rank.

        Packed boundaries define the position semantics. CP only determines
        which global sequence interval is materialized by this rank.
        """
        # pylint: disable=too-many-locals
        batch_size, local_seq_len = input_ids.shape
        cp_size = self.parallel_context.cp_world_size
        global_seq_len = local_seq_len * cp_size
        cp_rank = self.parallel_context.cp_rank
        cp_seq_start = cp_rank * local_seq_len
        cp_seq_end = cp_seq_start + local_seq_len

        # This produces the same values as building global [B, S] positions
        # and then taking the CP slice, without allocating the global tensor.
        position_ids = torch.arange(
            cp_seq_start, cp_seq_end, dtype=torch.int64, device=input_ids.device
        )
        local_position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        if self.reset_position_ids:
            local_position_ids = local_position_ids.clone()
            boundaries = cu_seq_lens.tolist()
            for seq_start, seq_end in zip(boundaries[:-1], boundaries[1:]):
                seq_len = seq_end - seq_start
                batch_idx, seq_start_in_batch = divmod(seq_start, global_seq_len)
                seq_end_in_batch = seq_start_in_batch + seq_len
                # Intersect the sequence with the current CP slice.
                slice_start = max(seq_start_in_batch, cp_seq_start)
                slice_end = min(seq_end_in_batch, cp_seq_end)
                if slice_start >= slice_end:
                    continue

                local_start = slice_start - cp_seq_start
                local_end = slice_end - cp_seq_start
                local_position_ids[batch_idx, local_start:local_end] -= seq_start_in_batch

        local_position_ids = local_position_ids.contiguous()

        return local_position_ids

    def _build_loss_mask(self, parallel_batch: Mapping[str, Any]) -> Any:
        """Build the local loss mask from labels and input IDs."""
        targets = parallel_batch.get("shift_labels", parallel_batch["labels"])
        loss_mask = (targets >= 0).to(dtype=torch.int64)
        if "loss_mask" in parallel_batch:
            loss_mask = loss_mask * parallel_batch["loss_mask"]

        # A source-side label shift already shifted the EOD/supervision mask.
        if self.eod_mask_loss and (self.labels_are_shifted or "shift_labels" not in parallel_batch):
            eod_token_id = getattr(self.tokenizer, "eod", None)

            if eod_token_id is not None:
                loss_mask = loss_mask.masked_fill(parallel_batch["input_ids"] == eod_token_id, 0)

        return loss_mask

    def _split_model_and_loss_inputs(
            self,
            parallel_batch: Mapping[str, Any],
            runtime_inputs: Mapping[str, Any] | None = None,
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """Split forward fields from loss and token-accounting fields."""
        model_inputs = {
            "input_ids": parallel_batch["input_ids"],
            "labels": parallel_batch["labels"],
            "position_ids": parallel_batch["position_ids"],
        }
        if "shift_labels" in parallel_batch or self.labels_are_shifted:
            targets = parallel_batch.get("shift_labels", parallel_batch["labels"])
            if isinstance(self.runtime_input_adapter, PackedAttentionRuntime):
                # Transformers computes the numerator from shift_labels inside the model.
                # Keep the reader's labels intact and use the same exclusions as the Trainer count.
                targets = targets.masked_fill(parallel_batch["loss_mask"] == 0, -100)
            model_inputs["shift_labels"] = targets

        runtime_inputs = runtime_inputs or {}
        collisions = set(model_inputs).intersection(runtime_inputs)
        if collisions:
            raise ValueError(
                "runtime inputs cannot replace framework-owned model inputs: "
                f"{sorted(collisions)}"
            )

        model_inputs.update(runtime_inputs)

        loss_inputs = {
            "labels": parallel_batch["labels"],
            "loss_mask": parallel_batch["loss_mask"],
        }
        if "shift_labels" in model_inputs:
            loss_inputs["shift_labels"] = model_inputs["shift_labels"]
        if "logical_batch_size" in parallel_batch:
            loss_inputs["logical_batch_size"] = parallel_batch["logical_batch_size"]

        return model_inputs, loss_inputs
