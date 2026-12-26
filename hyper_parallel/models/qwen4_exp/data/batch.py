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
"""Global media inputs for the Qwen4 Exp decoder's internal context split."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch

from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.parallel import CPBatchSharder


def _rejected_batch(error: Exception) -> dict[str, Any]:
    # Omni inspects the shape before transport agrees on source errors across ranks.
    return {"input_ids": torch.empty(1, 0, dtype=torch.long), "_qwen_decoder_error": str(error)}


class _DecoderSharder(CPBatchSharder):
    """Keep ordinary batches global and expose local IDs only for encoder planning."""

    def shard(self, canonical_batch: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Preserve global labels, masks and positions for the HF forward."""
        if canonical_batch is None:
            return None
        if "_qwen_decoder_error" in canonical_batch:
            return dict(canonical_batch)
        try:
            batch = super().shard(canonical_batch)
        except ValueError as exc:
            if "vlm_global_input_ids" not in canonical_batch:
                raise
            return _rejected_batch(exc)
        if "vlm_global_input_ids" in batch:
            context = self.parallel_context
            if context.cp_world_size > 1:
                ids = batch["input_ids"]
                batch["input_ids"] = ids.chunk(context.cp_world_size, dim=1)[context.cp_rank].contiguous()
            else:
                batch.pop("vlm_global_input_ids")
        return batch


class Qwen4ExpParallelBatch(OmniParallelBatch):
    """Keep global positions and token IDs intact until the decoder slices its embeddings."""

    def __init__(self, **kwargs: Any) -> None:
        """Keep token fields and unshifted labels aligned on every CP rank."""
        super().__init__(**kwargs)
        self.cp_sharder = _DecoderSharder(self.parallel_context, token_fields=frozenset())

    # pylint: disable-next=arguments-differ
    def _normalize_source_batch(self, source_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Keep global image coordinates alongside the planner's CP-local IDs."""
        try:
            if "vlm_global_input_ids" in source_batch or "_qwen_decoder_error" in source_batch:
                raise ValueError("reserved Qwen4 encoder fields in source batch")
            batch = super()._normalize_source_batch(source_batch)
            if self.batch_transport is not None or self.runtime_input_adapter is not None:
                ids = batch["input_ids"]
                if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or not ids.shape[1]:
                    raise ValueError("input_ids must be a tensor with shape [batch, sequence] and nonempty sequence")
                batch["vlm_global_input_ids"] = ids
            return batch
        except (ValueError, TypeError, KeyError) as exc:
            if self.batch_transport is None:
                raise
            return _rejected_batch(exc)

    @staticmethod
    def _split_model_and_loss_inputs(batch: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restore the full sequence before HF computes MRoPE and PLE inputs."""
        model, targets = OmniParallelBatch._split_model_and_loss_inputs(batch)
        if "vlm_global_input_ids" in model:
            model["input_ids"] = model.pop("vlm_global_input_ids")
        return model, targets


class Qwen4ExpTextParallelBatch(TextParallelBatch):
    """Provide global text, positions and shifted targets for the decoder's internal CP split."""

    def __init__(self, **kwargs: Any) -> None:
        """Keep DP ownership and TP broadcast unchanged while deferring sequence partitioning."""
        super().__init__(**kwargs)
        self._target_sharder = self.cp_sharder
        self.parallel_context = replace(self.parallel_context, cp_rank=0, cp_world_size=1, cp_mesh=None)
        self.cp_sharder = CPBatchSharder(self.parallel_context)

    def _split_model_and_loss_inputs(
        self, parallel_batch: Mapping[str, Any], runtime_inputs: Mapping[str, Any] | None = None,
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """The head needs all targets, but Trainer must count each target on just one CP rank."""
        model, targets = super()._split_model_and_loss_inputs(parallel_batch, runtime_inputs)
        if "shift_labels" not in targets:
            raise ValueError("Qwen4 Exp offline training requires pre-shifted labels")
        local = self._target_sharder.shard({"input_ids": model["input_ids"], **targets})
        local.pop("input_ids")
        return model, local
