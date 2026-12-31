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
"""Check head-scan admission and the two layout transposes without NPU dependencies."""
from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest
import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_head_scan import HeadScan


def test_head_scan_options():
    """Invalid layouts must fail before any rank attempts the collective."""
    options = dict(hidden_size=32, context={"cp_size": 4}, state_cp_method="head_scan")
    with pytest.raises(ValueError, match="head_scan"):
        KimiDeltaAttention(**options, num_heads=8, state_backend="triton")
    with pytest.raises(ValueError, match="divisible"):
        KimiDeltaAttention(**options, num_heads=6, state_backend="ascendc")
    assert KimiDeltaAttention(**options, num_heads=8, state_backend="ascendc").state_cp_method == "head_scan"


@pytest.mark.parametrize("forward", [True, False])
def test_head_scan_layout(forward):
    """Mock only device kernels and transport. Preserve sample and source head order."""
    size, batch, heads = 3, 2, 6
    maps = torch.arange(size * batch * heads, dtype=torch.float32).view(size, batch, heads, 1, 1)
    maps = maps.expand(-1, -1, -1, 128, 256).contiguous()
    blocks = list(maps.chunk(size, dim=2))
    states = [block[..., :128].contiguous() for block in blocks]
    module = "hyper_parallel.components.functional._triton.kimi_delta_attention.head_scan"
    for rank in range(size):
        executor = HeadScan(None, size)
        def scan(x, direction, tile):
            assert direction == forward and tile == 32
            torch.testing.assert_close(x, blocks[rank])
            return states[rank]
        with patch.dict(sys.modules, {module: SimpleNamespace(scan=scan)}), patch.object(
            executor, "_exchange", side_effect=[blocks[rank], torch.stack([s[rank] for s in states])]
        ) as exchange:
            out = executor.scan_heads(maps[rank], forward)
            torch.testing.assert_close(exchange.call_args_list[0].args[0], torch.stack([b[rank] for b in blocks]))
            torch.testing.assert_close(exchange.call_args_list[1].args[0], states[rank])
            torch.testing.assert_close(out, maps[rank, ..., :128])
