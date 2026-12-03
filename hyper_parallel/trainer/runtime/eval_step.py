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
"""Adapt Trainer-owned data iteration to the standalone evaluation contract."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from hyper_parallel.evaluation.types import EvaluationBatch


class TrainerEvaluationData:
    """Expose prepared batches without leaking Trainer state to evaluation.

    Args:
        dataloader: Existing loader for the selected evaluation split.
        get_batch: Existing iterator-to-model/loss-inputs adapter.
        batch_sampler: Optional sampler owning the resume cursor and lane status.
    """

    def __init__(self, dataloader: Iterable, get_batch: Callable, batch_sampler: Any = None) -> None:
        """Bind data dependencies; model and evaluation execution live elsewhere."""
        if dataloader is None:
            raise ValueError("evaluation requires a DataLoader for the selected split")
        self.dataloader = dataloader
        self.get_batch = get_batch
        self.batch_sampler = batch_sampler

    def reset(self) -> None:
        """Rewind Trainer samplers and dynamic packing buffers for a fresh pass."""
        if self.batch_sampler is not None and hasattr(self.batch_sampler, "consumed_samples"):
            self.batch_sampler.consumed_samples = 0
        candidate_buffer = getattr(self.dataloader, "candidate_buffer", None)
        if candidate_buffer is not None:
            candidate_buffer.buffer.clear()
            candidate_buffer.buffer_output_indices.clear()
            candidate_buffer.buffer_token_count = 0

    def __iter__(self) -> Iterator[EvaluationBatch]:
        """Let get_batch own iteration while retaining packed-sample boundaries."""
        boundaries = None

        def batches() -> Iterator[Any]:
            """Capture metadata before get_batch transforms the raw input."""
            nonlocal boundaries
            for batch in self.dataloader:
                boundaries = batch.get("cu_seq_lens") if isinstance(batch, Mapping) else None
                yield batch

        iterator = iter(batches())
        while True:
            try:
                model_inputs, loss_inputs = self.get_batch(iterator)
            except StopIteration:
                return
            yield EvaluationBatch(
                model_inputs=model_inputs, loss_inputs=loss_inputs, sequence_boundaries=boundaries,
                has_samples=bool(getattr(self.batch_sampler, "has_samples", True)),
            )
