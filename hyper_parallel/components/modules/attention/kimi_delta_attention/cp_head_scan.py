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
"""Dense KDA state exchange, with one owner for each consecutive group of heads."""
import torch
import torch.distributed as dist


class HeadScan:
    """Redistribute native S/M or G/N, then return exclusive boundaries to sequence owners."""

    protocol = "head_scan"

    def __init__(self, group: dist.ProcessGroup, size: int) -> None:
        self.group, self.size = group, size
        self.tile = 32

    def _exchange(self, x: torch.Tensor) -> torch.Tensor:
        result = torch.empty_like(x)
        dist.all_to_all_single(result, x, group=self.group)
        return result

    def scan_heads(self, packed: torch.Tensor, forward: bool) -> torch.Tensor:
        """Native N is already oriented for backward. The two collectives reverse layouts."""
        # Keep the optional Triton dependency out of ordinary imports.
        from hyper_parallel.components.functional._triton.kimi_delta_attention.head_scan import scan

        batch, heads = packed.shape[:2]
        if heads % self.size or packed.dtype != torch.float32:
            raise ValueError("head_scan requires evenly divisible heads and FP32 maps")
        local = heads // self.size
        send = packed.view(batch, self.size, local, 128, 256).transpose(0, 1).contiguous()
        maps = self._exchange(send)
        boundaries = scan(maps, forward, self.tile)
        return self._exchange(boundaries).transpose(0, 1).reshape(batch, heads, 128, 128).contiguous()
