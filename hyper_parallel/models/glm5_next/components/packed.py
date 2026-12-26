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
"""Document boundaries shared by GLM recurrent and sparse attention."""

from collections.abc import Mapping
from typing import Any

import torch

from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.batch_parallel import flatten_packed_batch


class Glm5NextPackedRuntime(RuntimeInputAdapter):
    """Opt into document isolation. GLM flattens before building its auxiliary targets."""

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Pass only aliases understood by both KDA and KPool."""
        return ("cu_seq_lens_q", "cu_seq_lens_k")

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> dict[str, Any]:
        """Keep global offsets on the host, including documents straddling a CP cut."""
        offsets = tuple(batch["cu_seq_lens"].tolist())
        rows, length = context.local_input_shape
        if rows != 1 or offsets[-1] != length * context.parallel_sizes["cp"]:
            raise ValueError("GLM TND expects one flattened stream covering all CP ranks")
        return {"cu_seq_lens_q": offsets, "cu_seq_lens_k": offsets}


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


def document_targets(batch: dict[str, Any]) -> dict[str, Any]:
    """Align both target shifts and compute per-document LM/MTP counts before sharding."""
    offsets = batch["cu_seq_lens"].long()
    ends = offsets[1:] - 1
    labels = batch["shift_labels"]
    future = labels.roll(-1, dims=1)
    next_ids = batch["input_ids"].roll(-1, dims=1)
    future[:, ends] = IGNORE_INDEX
    next_ids[:, ends] = 0
    valid = torch.cat((labels, future)).ne(IGNORE_INDEX)
    prefix = torch.nn.functional.pad(valid.long().cumsum(1), (1, 0))
    counts = prefix[:, offsets].diff(dim=1)
    return dict(batch, mtp_input_ids=next_ids, mtp_labels=future, mtp_counts=counts.sum(1),
                document_counts=counts)


def document_scales(offsets: tuple[int, ...], counts: torch.Tensor, rank: int, length: int,
                    pool_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Map document weights to local queries and complete blocks in their visible KV prefixes.

    Args:
        offsets: Global document boundaries including zero.
        counts: Global supervised token counts per document.
        rank: Chronological CP rank.
        length: Number of local queries.
        pool_size: Number of original keys per pooled key.
    """
    start = rank * length
    stop = start + length
    scale = counts.float() * offsets[-1] / counts.sum().clamp_min(1) / counts.new_tensor(offsets).diff()
    queries, blocks = [], []
    for i, (left, right) in enumerate(zip(offsets, offsets[1:])):
        end = min(right, stop)
        size = end - max(left, start)
        if size > 0:
            queries.append(scale[i].expand(size))
            blocks.append(scale[i].expand((end - left) // pool_size))
    return torch.cat(queries), torch.cat(blocks)
