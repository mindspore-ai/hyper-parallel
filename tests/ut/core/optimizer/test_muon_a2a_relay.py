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
"""Unit tests for the MUON_A2A merged all-to-all relay.

Covers the eligibility decision of ``Muon._check_a2a_eligible`` (single
process) and the numerical equivalence of ``Muon._sliced_alltoall_relay``
with the broadcast relay semantics (two gloo processes, run via torchrun).
"""

import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from hyper_parallel.core.optimizer.muon import Muon


def _make_muon(a2a_enabled=True):
    """Bare Muon instance with only the state the tested methods touch."""
    muon = Muon.__new__(Muon)
    muon._muon_a2a_enabled = a2a_enabled
    muon._param_shard_metadata = {}
    return muon


def _stage_meta(split_sizes, tensor_dim):
    stage = types.SimpleNamespace(split_sizes=list(split_sizes), tensor_dim=tensor_dim)
    return types.SimpleNamespace(stage_metas=[stage])


def _param(*shape):
    return nn.Parameter(torch.randn(*shape))


class TestCheckA2aEligible:
    def test_disabled_by_env(self):
        muon = _make_muon(a2a_enabled=False)
        p = _param(4, 6)
        muon._param_shard_metadata = {p: _stage_meta((2, 2), 0)}
        assert muon._check_a2a_eligible([p], (2, 1), 2) is None

    def test_single_dim_eligible(self):
        muon = _make_muon()
        p = _param(4, 6)
        muon._param_shard_metadata = {p: _stage_meta((2, 2), 0)}
        assert muon._check_a2a_eligible([p], (2, 1), 2) == 0

    def test_multi_dim_rejected(self):
        muon = _make_muon()
        p = _param(4, 6)
        muon._param_shard_metadata = {p: _stage_meta((2, 2), 0)}
        assert muon._check_a2a_eligible([p], (2, 2), 4) is None

    def test_missing_metadata_rejected(self):
        muon = _make_muon()
        p = _param(4, 6)
        assert muon._check_a2a_eligible([p], (2, 1), 2) is None

    def test_splits_length_mismatch_rejected(self):
        muon = _make_muon()
        p = _param(4, 6)
        muon._param_shard_metadata = {p: _stage_meta((2, 2, 2), 0)}
        assert muon._check_a2a_eligible([p], (2, 1), 2) is None

    def test_tensor_dim_out_of_range_rejected(self):
        muon = _make_muon()
        p = _param(4, 6)
        muon._param_shard_metadata = {p: _stage_meta((2, 2), 2)}
        assert muon._check_a2a_eligible([p], (2, 1), 2) is None

    def test_empty_params_rejected(self):
        muon = _make_muon()
        assert muon._check_a2a_eligible([], (2, 1), 2) is None


def _run_a2a_equivalence(rank, world_size):
    """Rank body of the two-process sliced-A2A equivalence check."""
    muon = _make_muon()
    dim_idx = 0
    rows_per_rank = 2
    cols = 6

    # Two params: p0 computed by coord (0,), p1 computed by coord (1,).
    p0, p1 = _param(world_size * rows_per_rank, cols), _param(world_size * rows_per_rank, cols)
    meta = _stage_meta((rows_per_rank,) * world_size, 0)
    muon._param_shard_metadata = {p0: meta, p1: meta}

    # This rank's computed updates: full-size tensors tagged by owner id.
    owners = [p0, p1]
    my_p = owners[rank]
    base = torch.arange(my_p.numel(), dtype=torch.float32).reshape(my_p.shape)
    my_updates = {my_p: base + (rank + 1) * 1000.0}

    coord_groups = {(0,): [p0], (1,): [p1]}
    shard_sizes = (world_size,)
    local_coords = (rank,)
    shard_pgs = (dist.group.WORLD,)

    shard_views = muon._sliced_alltoall_relay(
        owners, my_updates, coord_groups,
        shard_sizes, local_coords, shard_pgs, dim_idx, torch.device("cpu"),
    )
    assert shard_views is not None

    # Every rank must receive, for each param, the rows it owns from the
    # update computed by that param's owner — identical to what the
    # broadcast relay + chunk-by-layout would deliver. The exchange blobs
    # are bf16, so compare after the same bf16 rounding on the expected side.
    for owner_idx, p in enumerate(owners):
        expected = (torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape)
                    + (owner_idx + 1) * 1000.0)
        expected_slice = expected.narrow(0, rank * rows_per_rank, rows_per_rank)
        expected_slice = expected_slice.reshape(-1).to(torch.bfloat16)
        got = shard_views[p].reshape(-1)
        assert got.shape == expected_slice.shape
        assert torch.equal(got, expected_slice), (
            f"rank {rank} param {owner_idx}: relay result mismatch"
        )


def test_sliced_a2a_equivalence_two_ranks():
    """Two-process equivalence test; skipped unless run under torchrun with 2 procs."""
    rank = int(os.environ.get("RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "-1"))
    if world_size != 2:
        pytest.skip("requires: torchrun --nproc_per_node=2")
    dist.init_process_group("gloo")
    try:
        _run_a2a_equivalence(rank, world_size)
    finally:
        dist.destroy_process_group()
