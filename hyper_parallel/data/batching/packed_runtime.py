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
"""Build compact sample metadata for linear and full attention."""

from collections.abc import Mapping
from typing import Any

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    resolve_packed_sequence,
)
from hyper_parallel.data.batching.runtime_input import (
    PackedAttentionRuntime,
    RuntimeInputAdapter,
    RuntimeInputContext,
)
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.batch_parallel import flatten_packed_batch

__all__ = ["PackedAttentionRuntime", "PackedLinearAttentionRuntime", "pack_documents"]


class PackedLinearAttentionRuntime(RuntimeInputAdapter):
    """Supply document boundaries for dense masks or compact CP attention.

    Position IDs, shifted labels and loss masks remain owned by TextParallelBatch.
    cu_seq_lens is the global leading-zero sample list emitted by the collator.
    """

    def __init__(self, *, dense_passthrough: bool = False) -> None:
        """Forward raw boundaries and optional token validity when a dense mask is supplied."""
        self.dense_passthrough = dense_passthrough

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the metadata shared by the model's linear and full attention."""
        fields = ("packed_sequence_info", "cu_seq_lens_q", "cu_seq_lens_k")
        return fields + ("cu_seq_lens", "token_valid_mask") if self.dense_passthrough else fields

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Snapshot global boundaries once, then reuse their immutable local plan."""
        if self.dense_passthrough and context.options.get("attention_mode") == "dense":
            # Full attention already has a 4D mask. Linear attention needs global
            # boundaries, and the optional router loss needs per-token validity.
            return {key: batch[key] for key in ("cu_seq_lens", "token_valid_mask") if batch.get(key) is not None}

        shape = context.local_input_shape
        if len(shape) != 2 or shape[0] != 1:
            raise ValueError("Packed linear attention requires flattened input_ids [1,T].")
        # input_ids retain the full CP interval on every TP rank. The common
        # SP boundary restores that same interval before attention consumes it.
        if batch.get("cu_seq_lens") is None:
            raise ValueError("Packed linear attention requires global cu_seq_lens.")
        info = resolve_packed_sequence(
            batch, shape[1], cp_rank=context.parallel_ranks.get("cp", 0), cp_size=context.parallel_sizes.get("cp", 1)
        )
        # Tuples avoid device-to-host conversion in downstream full-attention adapters.
        return {
            "packed_sequence_info": info,
            "cu_seq_lens_q": info.global_offsets,
            "cu_seq_lens_k": info.global_offsets,
        }


def pack_documents(batch: Mapping[str, Any], offsets: torch.Tensor, *, shifted: bool,
                   fields: frozenset[str] = frozenset()) -> dict[str, Any]:
    """Flatten once and prohibit next-token prediction across true document boundaries.

    Args:
        batch: Complete source rows before CP sharding.
        offsets: Global cumulative lengths including zero and every row end.
        shifted: Whether labels already predict the following token.
        fields: Additional aligned modality fields.
    """
    source = dict(batch, cu_seq_lens=offsets)
    source.pop("position_ids", None)
    packed = flatten_packed_batch(source, offsets, reset_position_ids=True, labels_are_shifted=shifted,
                                  token_fields=fields)
    labels = packed.get("shift_labels", packed["labels"]).clone()
    labels[:, offsets[1:].long() - 1] = IGNORE_INDEX
    if "loss_mask" in packed:
        labels.masked_fill_(~packed["loss_mask"].bool(), IGNORE_INDEX)
    packed.update(shift_labels=labels, loss_mask=labels.ne(IGNORE_INDEX))
    return packed
