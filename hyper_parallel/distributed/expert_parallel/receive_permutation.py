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
"""Optional direct construction of large NPU receive permutations."""
from functools import lru_cache
import importlib
import importlib.util
from typing import Callable, Optional

import torch


# Smaller maps do not amortize the optional kernel's launch cost. This is a
# receive-size guard, independent of the expert-parallel rank numbering.
_MIN_DIRECT_ROWS = 8192


@lru_cache(maxsize=2)
def _get_direct_builder(*, pair: bool = False) -> Optional[Callable]:
    """Discover the optional Ascend backend without importing it on CPU paths."""
    try:
        if importlib.util.find_spec("triton.backends.ascend") is None:
            return None
        # Triton-Ascend is optional; importing HyperParallel must not require it.
        backend = importlib.import_module(
            "hyper_parallel.distributed.expert_parallel.receive_permutation_triton"
        )
    except ImportError:
        return None
    return backend.generate_receive_pair if pair else backend.generate_receive_indices


def try_generate_receive_pair(
    counts: torch.Tensor, total_received: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Build both maps for a known receive plan, or defer to the existing one-map path.

    Args:
        counts: Nonnegative slot lengths in [source rank, local expert] order.
        total_received: Exact number of received rows, from the exchanged splits.

    Returns:
        Forward and inverse indices, or None for the regular implementation.
    """
    # Segment offsets include the final masked tile. Preserve the int64 fallback for larger plans.
    if (counts.device.type != "npu" or counts.dtype not in (torch.int32, torch.int64)
            or counts.ndim != 2 or counts.numel() < 2 or total_received < _MIN_DIRECT_ROWS
            or total_received >= 2 ** 31 - 256):
        return None
    builder = _get_direct_builder(pair=True)
    return None if builder is None else builder(counts, total_received)


def try_generate_receive_indices(
    source_offsets: torch.Tensor,
    counts: torch.Tensor,
    total_received: Optional[int],
) -> Optional[torch.Tensor]:
    """Construct a receive permutation when the optional backend is applicable.

    Args:
        source_offsets: Contiguous integer source starts, in expert-major order.
        counts: Contiguous integer lengths for those same segments.
        total_received: Known receive-buffer row count, or None. The caller
            remains responsible for ensuring that this equals the count sum.

    Returns:
        Long permutation on the input device, or None to use the reference path.
        Missing optional dependencies fall back; kernel failures are surfaced.
    """
    if total_received is None or total_received < _MIN_DIRECT_ROWS or counts.device.type != "npu":
        return None
    if (counts.dtype not in (torch.int32, torch.int64)
            or source_offsets.dtype not in (torch.int32, torch.int64)
            or not counts.is_contiguous() or not source_offsets.is_contiguous()):
        return None
    builder = _get_direct_builder()
    if builder is None:
        return None
    return builder(source_offsets, counts, total_received)


def generate_permute_indices(
    tokens_per_expert_group: torch.Tensor,
    experts_per_rank: int,
    num_ranks: int,
    total_received: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate permutation indices for rank-major → expert-major reordering.

    After all-to-all, received tokens are laid out in rank-major order::

        [rank0·expert0 tokens | rank0·expert1 tokens | ... |
         rank1·expert0 tokens | rank1·expert1 tokens | ...]

    Expert computation requires expert-major order::

        [all tokens for local expert 0 | all tokens for local expert 1 | ...]

    Args:
        tokens_per_expert_group: 1-D integer tensor of shape
            ``[num_ranks * experts_per_rank]``.  Entry ``[r * E + e]`` is the
            number of tokens received from rank ``r`` for local expert ``e``.
        experts_per_rank: Number of experts owned by each rank.
        num_ranks: EP degree (total number of ranks in the EP group).
        total_received: Known receive-buffer length, avoiding a host count read.

    Returns:
        Tuple of:

        - ``permuted_indices``: 1-D long tensor of length
          ``total_received_tokens``.  ``permuted_indices[i]`` is the source
          position in the rank-major buffer for destination position ``i`` in
          the expert-major buffer.
        - ``num_tokens_per_expert``: 1-D integer tensor of length
          ``experts_per_rank`` with the token count per local expert.
    """
    counts = tokens_per_expert_group  # [num_ranks * experts_per_rank]

    # num_tokens_per_expert[e] = Σ_r counts[r * E + e]
    counts_2d = counts.view(num_ranks, experts_per_rank)  # [R, E]
    num_tokens_per_expert = counts_2d.sum(dim=0)          # [E]

    # Dispatch already knows the receive-buffer shape; standalone callers may
    # fall back to reading counts. Supplying output_size also avoids repeat's
    # internal count synchronization.
    total = int(num_tokens_per_expert.sum()) if total_received is None else total_received
    if total == 0:
        return counts.new_zeros(0, dtype=torch.long), num_tokens_per_expert

    # ---- Vectorized expert-major permutation, no host stalls -----------
    # Source offsets in the rank-major receive buffer for each (r, e) block.
    src_offsets_rm = counts.cumsum(0) - counts            # [R*E], starts of each block
    # Reorder src offsets to expert-major iteration order: block (e, r).
    src_offsets_em = (
        src_offsets_rm.view(num_ranks, experts_per_rank).T.contiguous().view(-1)
    )                                                     # [E*R]
    # Counts in expert-major iteration order.
    counts_em = counts_2d.T.contiguous().view(-1)         # [E*R]

    permuted_indices = try_generate_receive_indices(src_offsets_em, counts_em, total_received)
    if permuted_indices is not None:
        return permuted_indices, num_tokens_per_expert

    # A token's source index is its destination index plus the block offset.
    # Expand the offset once, instead of expanding source and destination starts.
    dst_block_starts = counts_em.cumsum(0) - counts_em
    offsets = (src_offsets_em - dst_block_starts).repeat_interleave(counts_em, output_size=total)
    permuted_indices = (torch.arange(total, device=counts.device) + offsets).long()
    return permuted_indices, num_tokens_per_expert


def invert_permutation(indices: torch.Tensor) -> torch.Tensor:
    """Invert a trusted bijection using one-dimensional integer metadata.

    Args:
        indices: Destination-to-source row indices, each source occurring once.
            This contract is provided by EP receive reordering, not top-k routing.

    Returns:
        Source-to-destination indices on the same device.
    """
    positions = torch.arange(indices.numel(), device=indices.device, dtype=indices.dtype)
    return torch.empty_like(indices).scatter_(0, indices, positions)
