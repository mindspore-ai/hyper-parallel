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
"""Unpacked batches for GDN P2P plus attention KV all-gather CP."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.get_batch import TextParallelBatch


class GDNCPDataCollator:
    """Right-pad independent conversations to whole GDN chunks on every CP rank.

    Independent conversations cannot be packed: attention masking alone does
    not reset the GDN recurrent state or its causal convolution history.
    Padding labels are ignored, and future padding cannot affect real tokens.
    """

    def __init__(self, mesh_context: Any | None = None, chunk_size: int = 64) -> None:
        """Configure global alignment from the CP degree and kernel chunk size."""
        cp_size = int(getattr(mesh_context, "cp_size", 1))
        tp_size = int(getattr(mesh_context, "tp_size", 1))
        if cp_size < 1 or chunk_size < 1:
            raise ValueError("cp_size and chunk_size must be positive")
        if tp_size != 1:
            raise NotImplementedError("The GDN P2P batch path currently requires tp_size=1")
        self.collator = TextPackingCollator(alignment_size=cp_size * chunk_size)

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Keep each conversation in its own batch row with ignored tail labels."""
        rows = []
        for sample in model_samples:
            input_ids = sample["input_ids"]
            if input_ids.ndim != 1 or input_ids.numel() == 0:
                raise ValueError("GDN P2P requires nonempty one-dimensional input_ids")
            if sample["labels"].shape != input_ids.shape:
                raise ValueError("GDN P2P requires aligned input_ids and pre-shifted labels")
            boundaries = sample.get("cu_seq_lens")
            if boundaries is None:
                boundaries = input_ids.new_tensor([0, input_ids.numel()], dtype=torch.int32)
            if boundaries.numel() != 2:
                raise ValueError("GDN P2P requires one conversation per batch row")
            rows.append({**sample, "cu_seq_lens": boundaries})

        batch = dict(self.collator(rows))
        batch_size, row_length = batch["input_ids"].shape
        # Each padded row is one causal stream. Its tail has no supervised tokens.
        batch["cu_seq_lens"] = batch["cu_seq_lens"].new_tensor(range(0, (batch_size + 1) * row_length, row_length))
        return batch


class GDNCPParallelBatch(TextParallelBatch):
    """Use contiguous token shards and delegate causal masking to the CP wrapper.

    This pairs with GDNCPDataCollator. A mask dictionary bypasses HF's
    local-length mask construction so CP attention can apply global causality.
    Each right-padded row has its own GDN state.
    """

    def _build_runtime_inputs(self, parallel_batch: Mapping[str, Any]) -> dict[str, Any]:
        """Reject packing and produce the two HF Qwen3.5 layer-mask entries."""
        if self.attention_runtime.mode != "dense" or not self.causal or self.sliding_window is not None:
            raise ValueError("GDN P2P batches require dense full causal attention without sliding_window")
        if self.parallel_context.tp_world_size != 1:
            raise NotImplementedError("GDN P2P batches currently require tp_size=1")
        if parallel_batch["cu_seq_lens"].numel() != parallel_batch["input_ids"].shape[0] + 1:
            raise ValueError("GDN P2P batches require one conversation per row; use GDNCPDataCollator")
        if parallel_batch["input_ids"].shape[1] % 64:
            raise ValueError("GDN Triton CP requires local sequence length divisible by 64")
        return {"attention_mask": {"full_attention": None, "linear_attention": None}}
