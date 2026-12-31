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
"""Plan one shared text batch before reading rank-local documents."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from hyper_parallel.data.distributed.cost_model import CausalAttentionCostModel, CostModel
from hyper_parallel.data.distributed.indexed_text import collate_indexed_text_sequences, pack_indexed_text_samples
from hyper_parallel.data.distributed.planner import DynamicPackingPlanner
from hyper_parallel.data.distributed.schema import DistributedPackingPlan, SampleKey, SampleMetadata


class GlobalTextBatchPlanner:
    """Schedule one global optimizer batch of independent, pre-shifted documents.

    All ranks use the same ordered indices, lengths and deterministic cost model.
    Only the assigned documents are read. One row per rank per round allows
    variable physical widths without extra rectangular batch padding.

    Args:
        data_parallel_size: Number of pure data-parallel ranks.
        seq_len: Maximum tokens per row.
        pad_to_length: Fill each row to capacity when true.
        cost_model: Optional per-document cost callable. Padding is charged only
            for fixed widths, using the callable's optional padding_cost method.
        min_balance_gain: Minimum relative gain over the capacity-feasible layout.
    """

    def __init__(self, *, data_parallel_size: int, seq_len: int, pad_to_length: bool = True,
                 cost_model: CostModel | None = None, min_balance_gain: float = 0.0) -> None:
        if not isinstance(pad_to_length, bool):
            raise ValueError("pad_to_length must be a bool")
        self._fixed = pad_to_length
        model = CausalAttentionCostModel() if cost_model is None else cost_model
        if not callable(model):
            raise ValueError("cost_model must be callable")
        # A variable-width row executes no appended tokens. Expose only document scoring.
        self._planner = DynamicPackingPlanner(
            data_parallel_size=data_parallel_size, local_batch_size=1, seq_len=seq_len,
            cost_model=model if pad_to_length else model.__call__, min_balance_gain=min_balance_gain,
        )

    def plan(self, indices: Sequence[int], lengths: Sequence[int], *, step: int) -> tuple[DistributedPackingPlan, ...]:
        """Build synchronized rounds, retaining every occurrence in the input batch.

        Args:
            indices: Ordered dataset indices, including any intentional repeats.
            lengths: Exact input token counts in occurrence order.
            step: First microbatch number.
        """
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if len(indices) != len(lengths) or not len(indices):
            raise ValueError("Provide one length per index in a nonempty global batch")
        samples = []
        rows = []
        remaining = []
        capacity = self._planner.seq_len
        for position, (index, length) in enumerate(zip(indices, lengths)):
            key = SampleKey(0, index, position)
            sample = SampleMetadata(pack_tokens=length, key=key)
            if length > capacity:
                raise ValueError(f"Document at position {position} exceeds seq_len={capacity}")
            samples.append(sample)
        # Stable descending first fit reduces fragmentation without changing membership.
        for sample in sorted(samples, key=lambda item: -item.pack_tokens):
            length = sample.pack_tokens
            slot = next((i for i, space in enumerate(remaining) if space >= length), len(rows))
            if slot == len(rows):
                rows.append([])
                remaining.append(capacity)
            rows[slot].append(sample.key)
            remaining[slot] -= length

        # Split existing rows only at document boundaries to fill the last DP round.
        missing = -len(rows) % self._planner.data_parallel_size
        if len(rows) + missing > len(samples):
            raise ValueError("Cannot fill the final DP round without empty ranks or splitting documents")
        for row in reversed(rows):
            while missing and len(row) > 1:
                rows.append([row.pop()])
                missing -= 1
            if not missing:
                break
        return self._planner.plan_window(samples, reference_bins=rows, step=step)

    def iter_rank_batches(
            self, dataset: Any, indices: Sequence[int], lengths: Sequence[int], *, rank: int,
            step: int = 0, pad_token_id: int = 0,
    ) -> Iterator[Mapping[str, Any]]:
        """Read and collate the final rows for one rank without a second packing decision.

        Args:
            dataset: Random-access records with only input_ids and shifted labels.
            indices: Shared global sample order.
            lengths: Exact input token counts in occurrence order.
            rank: Zero-based data-parallel rank.
            step: First microbatch number.
            pad_token_id: Input value for appended padding.
        """
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < self._planner.data_parallel_size:
            raise ValueError("rank must identify a data-parallel participant")
        plans = self.plan(indices, lengths, step=step)
        for plan in plans:
            row = plan.local_batches[rank][0]
            documents = []
            for key in row.sample_keys:
                sample = dataset[key.dataset_index]
                if not isinstance(sample, Mapping) or set(sample) != {"input_ids", "labels"}:
                    raise ValueError("Expected one document with only input_ids and labels")
                if len(sample["input_ids"]) != lengths[key.global_sample_position]:
                    raise ValueError(f"Stale length for dataset index {key.dataset_index}")
                documents.append(sample)
            width = plan.seq_len if self._fixed else row.pack_tokens
            packed = pack_indexed_text_samples(documents, width, pad_token_id=pad_token_id)
            yield collate_indexed_text_sequences([packed])
