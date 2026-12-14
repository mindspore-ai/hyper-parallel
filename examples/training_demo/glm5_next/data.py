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
"""GLM batching for globally shifted targets across contiguous CP shards."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from hyper_parallel.data.batching import OmniParallelBatch
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.data.constants import IGNORE_INDEX, OMNI_CP_TOKEN_FIELDS
from hyper_parallel.data.parallel import CPBatchSharder, DataLoaderParallelContext
from hyper_parallel.models.glm5_next.modeling_glm5_next import document_bounds, future_positions


class Glm5NextBatch(OmniParallelBatch):
    """Align the GLM training targets before Omni context-parallel sharding."""

    def __init__(
            self,
            *,
            mesh_context: Any,
            device: Any,
            pp_shared_data: bool = False,
            runtime_input_adapter: RuntimeInputAdapter | None = None,
            dataloader_context: DataLoaderParallelContext | None = None,
            data_config: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize Omni transport with GLM's two additional CP token fields."""
        super().__init__(
            mesh_context=mesh_context,
            device=device,
            pp_shared_data=pp_shared_data,
            runtime_input_adapter=runtime_input_adapter,
            dataloader_context=dataloader_context,
            data_config=data_config,
        )
        self.cp_sharder = CPBatchSharder(
            self.parallel_context, token_fields=OMNI_CP_TOKEN_FIELDS.union(("shift_labels", "mtp_labels")),
        )

    def _normalize_source_batch(self, source_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Align t+1 and t+2 while the neighboring tokens still share a row."""
        batch = super()._normalize_source_batch(source_batch)
        labels = batch["labels"]
        mask = batch.get("attention_mask")
        valid = torch.ones_like(labels, dtype=torch.bool) if mask is None else mask.bool()
        labels = labels.masked_fill(~valid | ~batch["loss_mask"].bool(), IGNORE_INDEX)
        offsets = document_bounds(labels.shape[1], batch.get("cu_seq_lens"))
        shift_labels = future_positions(labels, offsets, 1, IGNORE_INDEX).masked_fill(~valid, IGNORE_INDEX)
        mtp_labels = future_positions(labels, offsets, 2, IGNORE_INDEX)
        next_valid = future_positions(valid, offsets, 1, 0)
        mtp_labels = mtp_labels.masked_fill(~(valid & next_valid), IGNORE_INDEX)
        batch.update(
            attention_mask=valid,
            cu_seq_lens=torch.tensor(offsets, dtype=torch.int32, device=labels.device),
            shift_labels=shift_labels,
            mtp_labels=mtp_labels,
            loss_normalizer=torch.stack((shift_labels.ne(IGNORE_INDEX).sum(), mtp_labels.ne(IGNORE_INDEX).sum())),
        )
        return batch

    def _split_model_and_loss_inputs(self, batch: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Use the valid input-token budget for Trainer loss weighting."""
        model_inputs, loss_inputs = super()._split_model_and_loss_inputs(batch)
        valid = batch["attention_mask"]
        loss_inputs["shift_labels"] = torch.zeros_like(batch["shift_labels"]).masked_fill(~valid, IGNORE_INDEX)
        loss_inputs["loss_mask"] = valid
        return model_inputs, loss_inputs


class Glm5NextRuntimeInputs(RuntimeInputAdapter):
    """Expose global packed document boundaries after transport."""

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the forward-only inputs derived after transport."""
        return ("packed_doc_bounds",)

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Forward global document boundaries."""
        del context
        return {"packed_doc_bounds": batch["cu_seq_lens"]}
