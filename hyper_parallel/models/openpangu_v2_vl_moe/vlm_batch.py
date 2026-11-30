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
"""Preserve global video placeholders until fusion, then shard decoder tokens."""

from collections.abc import Mapping
from typing import Any

import torch.nn.functional as F

from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.constants import OMNI_CP_TOKEN_FIELDS
from hyper_parallel.data.parallel import CPBatchSharder


class OpenPanguVLParallelBatch(OmniParallelBatch):
    """Retain global fusion IDs and padding while sharing Omni media and loss transport."""

    def __init__(self, *, mesh_context: Any, device: Any, **kwargs: Any) -> None:
        """Keep the global key mask alongside CP-local token and loss fields."""
        super().__init__(mesh_context=mesh_context, device=device, **kwargs)
        self.cp_sharder = CPBatchSharder(self.parallel_context,
                                        token_fields=(OMNI_CP_TOKEN_FIELDS - {"attention_mask"}) | {"shift_labels"})

    @staticmethod
    def _normalize_source_batch(source_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Save complete placeholder coordinates before the shared CP token slicing."""
        batch = OmniParallelBatch._normalize_source_batch(source_batch)  # pylint: disable=protected-access
        batch["global_input_ids"] = batch["input_ids"]
        batch["global_labels"] = batch["labels"]
        batch["shift_labels"] = F.pad(batch["labels"], (0, 1), value=-100)[..., 1:]
        if "attention_mask" in batch:
            batch["attention_mask"] = batch["attention_mask"].bool()
        return batch

    def _build_runtime_inputs(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Declare the decoder interval after global visual fusion and MTP preparation."""
        inputs = super()._build_runtime_inputs(batch)
        inputs.update(cp_rank=self.parallel_context.cp_rank, cp_size=self.parallel_context.cp_world_size)
        return inputs

    @staticmethod
    def _split_model_and_loss_inputs(batch: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Count the globally shifted targets owned by each CP rank, including its first token."""
        model, loss = OmniParallelBatch._split_model_and_loss_inputs(batch)  # pylint: disable=protected-access
        loss["shift_labels"] = batch["shift_labels"]
        loss["loss_mask"] = batch["shift_labels"].ne(-100)
        return model, loss
