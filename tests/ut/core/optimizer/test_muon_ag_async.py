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
"""Unit tests for the async fused all-gather used by MUON_AG_PIPELINE.

Covers degenerate/fallback behavior of
``fused_allgather_dtensor_params_async`` and handle idempotency
(single-process gloo).
"""

import os
import types

import pytest
import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.muon_shard import (
    fused_allgather_dtensor_params,
    fused_allgather_dtensor_params_async,
)


@pytest.fixture(scope="module")
def gloo_world():
    """Single-process gloo world for degenerate-path tests."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group("gloo", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


class TestAsyncFusedAllGather:
    def test_empty_input_returns_finished_handle(self):
        handle = fused_allgather_dtensor_params_async([], [], None)
        assert handle.wait() is not None
        # Idempotent: second wait returns the same cached result.
        assert handle.wait() is handle.wait()

    def test_world_size_one_matches_sync(self, gloo_world):
        tensors = [torch.randn(4, 4), torch.randn(2, 2)]
        layout_spec = types.SimpleNamespace(shard_axes=[(None, 0)])
        shard_pgs = [dist.group.WORLD]
        sync_res = fused_allgather_dtensor_params(tensors, shard_pgs, layout_spec)
        handle = fused_allgather_dtensor_params_async(tensors, shard_pgs, layout_spec)
        async_res = handle.wait()
        assert len(sync_res) == len(async_res)
        for s, a in zip(sync_res, async_res):
            assert torch.equal(s, a)
        assert handle.wait() is async_res
