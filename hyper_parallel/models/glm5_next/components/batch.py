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
"""GLM continuous text targets, aligned before CP partitions the sequence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from hyper_parallel.data.batching import TextParallelBatch
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel import CPBatchSharder


class Glm5NextBatch(TextParallelBatch):
    """Extend the standard indexed text pipeline with global next-token targets."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Keep target counts replicated while slicing all token-aligned fields."""
        super().__init__(*args, **kwargs)
        if self.parallel_context.tp_world_size != 1 or not self.labels_are_shifted:
            raise ValueError("GLM MTP requires TP=1 and pre-shifted indexed labels")
        fields = frozenset(("input_ids", "labels", "position_ids", "shift_labels", "loss_mask",
                            "token_valid_mask", "mtp_input_ids", "mtp_labels"))
        self.cp_sharder = CPBatchSharder(self.parallel_context, token_fields=fields)

    def _read_source_batch(self, data_iterator: Any) -> dict[str, torch.Tensor] | None:
        batch = super()._read_source_batch(data_iterator)
        if batch is None:
            return None
        targets = batch.get("shift_labels", batch["labels"])
        if "loss_mask" in batch:
            targets = targets.masked_fill(~batch["loss_mask"].bool(), IGNORE_INDEX)
        future = F.pad(targets[:, 1:], (0, 1), value=IGNORE_INDEX)
        counts = torch.stack((targets.ne(IGNORE_INDEX).sum(), future.ne(IGNORE_INDEX).sum()))
        return dict(batch, shift_labels=targets, mtp_input_ids=F.pad(batch["input_ids"][:, 1:], (0, 1)),
                    mtp_labels=future, mtp_counts=counts)

    def _build_runtime_inputs(self, parallel_batch: Mapping[str, Any]) -> dict[str, Any]:
        inputs = super()._build_runtime_inputs(parallel_batch)
        for name in ("mtp_input_ids", "mtp_labels", "mtp_counts"):
            inputs[name] = parallel_batch[name]
        return inputs
