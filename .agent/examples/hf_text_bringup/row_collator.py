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
"""Row-preserving collation for independent equal-length causal text samples."""
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any
import torch


def collate_rows(
    samples: Sequence[Mapping[str, Any]], *, micro_batch_size: int, sequence_length: int
) -> dict[str, torch.Tensor]:
    """Stack independent samples without introducing cross-sample attention.

    Args:
        samples: Complete independent rows for this microbatch."""
    batch = {key: torch.stack([sample[key] for sample in samples]) for key in ("input_ids", "labels")}
    if any(value.shape != (micro_batch_size, sequence_length) for value in batch.values()):
        raise ValueError("Expected a complete microbatch of independent fixed-length rows")
    batch["cu_seq_lens"] = torch.arange(micro_batch_size + 1, dtype=torch.int32) * sequence_length
    return batch


def build_row_collator(mesh_context: Any = None, *, micro_batch_size: int = 9, sequence_length: int = 4096) -> Any:
    """Return a collator with the recipe's fixed workload dimensions.

    Args:
        mesh_context: Optional mesh metadata; row collation does not repartition samples."""
    del mesh_context
    return partial(collate_rows, micro_batch_size=micro_batch_size, sequence_length=sequence_length)
