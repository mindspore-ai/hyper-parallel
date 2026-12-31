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
"""Ownership and layout of per-rank affine maps and entry states."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist


class SummaryHeads:
    """Two inverse head redistributions, including empty owners when H < g.

    Every source keeps its own token interval. Only the owner of head h
    needs the ordered g maps for h. Results return to their source ranks.
    """

    def __init__(self, group: Any, width: int, index: int, heads: int) -> None:
        """Assign a contiguous interval of heads to this group member.

        Args:
            group: Process group of consecutive state ranks.
            width: Number of members in the group.
            index: Member index in chronological order.
            heads: Number of local value heads after TP and Ulysses.
        """
        self.group = group
        self.width = width
        self.start = index * heads // width
        self.count = (index + 1) * heads // width - self.start
        self.splits = None
        if heads % width:
            self.splits = [(i + 1) * heads // width - i * heads // width for i in range(width)]

    def distribute(self, packed: torch.Tensor) -> torch.Tensor:
        """Return [g,B,h,K,V+K] for a local [B,H,K,V+K] packet."""
        batch, _, key, cols = packed.shape
        if self.splits is None:
            src = packed.view(batch, self.width, self.count, key, cols).transpose(0, 1).contiguous()
            dst = torch.empty_like(src)
            dist.all_to_all_single(dst, src, group=self.group)
            return dst
        # Split in head units so every member uses the same counts for B>1.
        dst = packed.new_empty((self.width * self.count, batch, key, cols))
        dist.all_to_all_single(dst, packed.transpose(0, 1).contiguous(), group=self.group,
                               input_split_sizes=self.splits, output_split_sizes=[self.count] * self.width)
        return dst.view(self.width, self.count, batch, key, cols).transpose(1, 2).contiguous()

    def restore(self, entries: torch.Tensor) -> torch.Tensor:
        """Return [B,H,K,V]. Empty owners still receive their full local state."""
        _, batch, _, key, value = entries.shape
        if self.splits is None:
            dst = entries.new_empty(entries.shape)
            dist.all_to_all_single(dst, entries.contiguous(), group=self.group)
            return dst.transpose(0, 1).reshape(batch, self.width * self.count, key, value)
        src = entries.transpose(1, 2).reshape(self.width * self.count, batch, key, value).contiguous()
        dst = entries.new_empty((sum(self.splits), batch, key, value))
        dist.all_to_all_single(dst, src, group=self.group, input_split_sizes=[self.count] * self.width,
                               output_split_sizes=self.splits)
        return dst.transpose(0, 1).contiguous()


class GatheredSummaryHeads(SummaryHeads):
    """Replicate the group's maps before selecting the owned heads. Restore by target."""

    def distribute(self, packed: torch.Tensor) -> torch.Tensor:
        """Collect all maps and keep only the compact head shard for the outer scan."""
        gathered = packed.new_empty((self.width, *packed.shape))
        dist.all_gather_into_tensor(gathered, packed.unsqueeze(0).contiguous(), group=self.group)
        # A contiguous empty view can still keep the entire gather alive.
        return gathered.narrow(2, self.start, self.count).clone(memory_format=torch.contiguous_format)
