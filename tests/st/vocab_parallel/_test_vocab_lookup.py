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
"""Check standalone vocabulary lookup without Engram or MoE modules."""

import os
from datetime import timedelta
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.distributed.vocab_parallel import VocabPartition, vocab_lookup


def _owner_reference(device, partition, requests):
    """Return local table, full table and this group's global input fixtures."""
    full = torch.tensor([[row, 10 + row] for row in range(8)], dtype=torch.float32, device=device)
    local = nn.Embedding(4, 2, device=device)
    start = partition.global_row_start
    with torch.no_grad():
        local.weight.copy_(full[start:start + 4])
    ids = tuple(torch.tensor(values, dtype=torch.int32, device=device) for values in requests)
    return local, full, ids


def _assert_lookup(device, partition) -> None:
    """Compare routed outputs and owner gradients against full-table indexing."""
    fixtures = (
        ([5, 1, 5], [0, 4]),
        ([[[6, 0], [1, 5]]], [[[5, 0]]]),
        ([1, 1], [0, 3]),
        ([], [0, 5, 2]),
        ([], []),
    )
    with patch("hyper_parallel.distributed.module_binding.EPContext", side_effect=AssertionError("Unexpected EP")):
        for requests in fixtures:
            local, full, ids = _owner_reference(device, partition, requests)
            lookup = Mock(side_effect=local)
            rank_ids = ids[partition.vp_rank]
            result = vocab_lookup(rank_ids, lookup, partition=partition)
            torch.testing.assert_close(result, full[rank_ids.long()])
            result.sum().backward()
            full_grad = torch.zeros_like(full)
            for peer_ids in ids:
                flat_ids = peer_ids.reshape(-1).long()
                full_grad.index_add_(0, flat_ids, torch.ones((flat_ids.numel(), 2), device=device))
            start = partition.global_row_start
            torch.testing.assert_close(local.weight.grad, full_grad[start:start + 4])
            lookup.assert_called_once()
        local, full, ids = _owner_reference(device, partition, ([1, 5, 5], [0, 4]))
        rank_ids = ids[partition.vp_rank]
        result = vocab_lookup(rank_ids, local, partition=partition, sorted_ids=True)
        torch.testing.assert_close(result, full[rank_ids.long()])


def _assert_aligned_errors(device, partition, invalid_rank: int) -> None:
    """Verify that a single invalid rank stops its entire validation scope."""
    for invalid in (-1, 7, 1.5):
        invalid_id = invalid if dist.get_rank() == invalid_rank else 1
        ids = torch.tensor([invalid_id], device=device)
        lookup = Mock(side_effect=AssertionError("Invalid requests reached the owner lookup"))
        error = TypeError if isinstance(invalid, float) else IndexError
        message = "int32 or int64" if isinstance(invalid, float) else "outside its logical table"
        with pytest.raises(error, match=message):
            vocab_lookup(ids, lookup, partition=partition)
        lookup.assert_not_called()


def _assert_wide_row_restoration(device, partition) -> None:
    """Check wide row permutations on Ascend against an independent full table."""
    rows, width = partition.rows_per_owner, 64
    generator = torch.Generator().manual_seed(71)
    full = torch.randn(2 * rows, width, generator=generator)
    local = nn.Embedding(rows, width, device=device)
    start = partition.global_row_start
    with torch.no_grad():
        local.weight.copy_(full[start:start + rows])
    generators = tuple(torch.Generator().manual_seed(17 + peer) for peer in range(2))
    for step in range(32):
        upper_row = 2 * rows if step % 2 == 0 else rows
        inputs = tuple(torch.randint(upper_row, (256,), generator=gen) for gen in generators)
        ids = inputs[partition.vp_rank]
        actual = vocab_lookup(ids.to(device), local, partition=partition)
        torch.testing.assert_close(actual.cpu(), full[ids], rtol=0, atol=0)
        upstream = torch.arange(1, ids.numel() + 1, dtype=actual.dtype).unsqueeze(-1).expand(-1, width)
        actual.backward(upstream.to(device).contiguous())
        expected_grad = torch.zeros_like(full)
        for peer_ids in inputs:
            expected_grad.index_add_(0, peer_ids, upstream)
        torch.testing.assert_close(local.weight.grad.cpu(), expected_grad[start:start + rows], rtol=0, atol=0)
        local.zero_grad(set_to_none=True)


def _stage_partition(device_type: str) -> VocabPartition:
    """Create two independent VP groups sharing the same validation stage."""
    mesh = MeshContext(dp_size=2, cp_size=2, dp_shard_size=4, vp_size=2, vdp_shard_size=2)
    mesh.build_meshs(device_type, 4)
    return VocabPartition.from_mesh(mesh, 7, 8)


def test_vocab_lookup_gloo() -> None:
    """Use a standalone group and check routing without a model or a stage mesh."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        group = dist.new_group([0, 1], timeout=timedelta(seconds=60))
        partition = VocabPartition(7, 8, 2, group.rank(), group)
        _assert_lookup("cpu", partition)
        _assert_aligned_errors("cpu", partition, invalid_rank=0)
    finally:
        dist.destroy_process_group()


def test_vocab_validation_gloo() -> None:
    """Align input failures across all stage ranks over Gloo."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    try:
        _assert_aligned_errors("cpu", _stage_partition("cpu"), invalid_rank=0)
    finally:
        dist.destroy_process_group()


def test_vocab_lookup_hccl() -> None:
    """Compare HCCL routing and gradients and align errors across VP groups."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device_index(local_rank)
    device = torch.device("npu", local_rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=60))
    try:
        partition = _stage_partition("npu")
        _assert_lookup(device, partition)
        _assert_aligned_errors(device, partition, invalid_rank=0)
        wide = VocabPartition.from_mesh(partition.mesh_context, 32768, 32768)
        _assert_wide_row_restoration(device, wide)
    finally:
        dist.destroy_process_group()


def test_vocab_mesh_orthogonality_hccl() -> None:
    """Verify group rank order and table intervals as VP and EP vary independently."""
    torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=60))
    try:
        rank = dist.get_rank()
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        expert_ranks = None
        for vp_size, ep_size, storage_size in ((2, 1, 2), (2, 4, 2), (1, 4, 2), (4, 4, 2), (1, 4, 1)):
            mesh = MeshContext(
                dp_size=2, cp_size=2, tp_size=2, dp_shard_size=4, vp_size=vp_size,
                ep_size=ep_size, vdp_shard_size=storage_size,
            )
            mesh.build_meshs("npu", 8)
            partition = VocabPartition.from_mesh(mesh, 31, 32)
            assert partition.global_row_start == (rank % vp_size) * (32 // vp_size)
            if vp_size > 1:
                first = rank - rank % vp_size
                assert dist.get_process_group_ranks(partition.vp_group) == list(range(first, first + vp_size))
                assert mesh.vfsdp_mesh.mesh.reshape(-1).tolist() == list(range(rank % vp_size, 8, vp_size))
            else:
                assert partition.vp_group is None
                assert mesh.vp_mesh is None
                assert mesh.vfsdp_mesh is None
                assert mesh.vdp_shard_size == mesh.vdp_replicate_size == 1
                with patch("hyper_parallel.distributed.vocab_parallel.routing.ragged_all_to_all") as exchange:
                    actual = vocab_lookup(
                        torch.tensor([2], device=device), lambda ids: ids.unsqueeze(-1), partition=partition,
                    )
                    torch.testing.assert_close(actual, torch.tensor([[2]], device=device))
                    exchange.assert_not_called()
            if ep_size == 4:
                ranks = dist.get_process_group_ranks(mesh.fsdp_moe_mesh["ep"].get_group())
                if expert_ranks is None:
                    expert_ranks = ranks
                assert ranks == expert_ranks
    finally:
        dist.destroy_process_group()
