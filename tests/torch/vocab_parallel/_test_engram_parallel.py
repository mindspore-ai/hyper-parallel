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
"""Distributed CPU precision worker for Engram VP lookup and CP hashing."""

from copy import deepcopy
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.modules.engram import Engram, EngramModule, NgramHashMapping
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import MeshContext


class _EngramSource(nn.Module):
    """Small source-layout fixture accepted by the Engram replacement."""

    def __init__(self) -> None:
        """Populate the fixture with a minimal Engram-compatible asset set."""
        super().__init__()
        assets = {
            "layer_ids": [1],
            "max_ngram_size": 3,
            "num_heads": 2,
            "head_dim": 2,
            "primes": [[[17, 19], [23, 29]]],
            "multipliers": [[101, 103, 107]],
            "token_map": list(range(64)),
            "pad_token_id": 0,
        }
        self.layer_id = 1
        self.hidden_size = 4
        self.hc_mult = 2
        self.eps = 1.0e-6
        self.clamp_value = 1.0e-6
        self.hash_mapping = NgramHashMapping(assets, self.layer_id)
        self.logical_num_embeddings = 88
        self.padded_num_embeddings = 96
        self.embed = nn.Embedding(self.padded_num_embeddings, 2)
        self.wkv = nn.Linear(8, 12, bias=False)
        self.q_weight = nn.Parameter(torch.ones(2, 4))
        self.k_weight = nn.Parameter(torch.ones(2, 4))

    def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor,
            segment_starts: Any = None,
    ) -> None:
        """The source forward is unused by this worker."""
        del hidden_states, input_ids, segment_starts
        raise RuntimeError("fixture forward is intentionally unavailable")


def _run_engram_vp_lookup_cp_hash_gloo(validate_mode):
    """Compare planned VP routing with a replicated embedding on four ranks."""
    dist.init_process_group("gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 4
        torch.manual_seed(17)
        reference = EngramModule(module=_EngramSource())
        mesh = MeshContext(cp_size=4, dp_shard_size=4, vp_size=2, vdp_shard_size=2)
        mesh.build_meshs("cpu", world_size)
        reference_weight = reference.embed.weight.detach()
        parallel = Engram(module=deepcopy(reference), context={"vp_size": 2, "cp_size": 4})
        plan = ShardingPlanner().plan(parallel, mesh.device_mesh, cp_size=4, vp_size=2)
        parallel, sources = apply_sharding_plan(parallel, plan, mesh, validate_mode=validate_mode)
        table = parallel.embed.weight
        if validate_mode:
            assert sources is None
            placements, source, local_weight = table.placements, table.device_mesh, table.to_local()
        else:
            placements, source = sources["embed.weight"]
            local_weight = table
        owner = mesh.vp_mesh.get_local_rank()
        rows_per_owner = parallel.padded_num_embeddings // mesh.vp_size
        rows = slice(owner * rows_per_owner, (owner + 1) * rows_per_owner)
        assert mesh.fsdp_moe_mesh is None
        assert tuple(source.mesh_dim_names) == ("vp",)
        assert tuple(source.rank_list) == (rank // 2 * 2, rank // 2 * 2 + 1)
        assert tuple(mesh.vfsdp_mesh.rank_list) == (owner, owner + 2)
        assert placements == (Shard(0),)
        torch.testing.assert_close(local_weight, reference_weight[rows])
        embedding_calls = []
        parallel.embed.register_forward_hook(
            lambda _module, _inputs, _output: embedding_calls.append(True)
        )

        global_ids = torch.arange(3, 19, dtype=torch.long).view(1, -1)
        local_ids = global_ids[:, rank * 4:(rank + 1) * 4].contiguous()
        torch.manual_seed(101 + rank)
        hidden = torch.randn(1, 4, 2, 4, requires_grad=True)
        hidden_reference = hidden.detach().clone().requires_grad_(True)

        output = parallel(hidden, local_ids)
        assert embedding_calls == [True]
        full_hashes = reference.hash_mapping(global_ids)
        local_hashes = full_hashes[:, rank * 4:(rank + 1) * 4]
        expected = reference._fuse(  # pylint: disable=protected-access
            hidden_reference,
            reference.embed(local_hashes),
        )
        torch.testing.assert_close(output, expected, rtol=1.0e-5, atol=1.0e-6)

        scale = float(rank + 1)
        (output * scale).sum().backward()
        (expected * scale).sum().backward()
        dist.all_reduce(reference.embed.weight.grad)
        local_grad = table.grad
        dist.all_reduce(local_grad, group=mesh.vfsdp_mesh.get_group())
        expected_table_grad = reference.embed.weight.grad[rows]
        torch.testing.assert_close(hidden.grad, hidden_reference.grad, rtol=1.0e-5, atol=1.0e-6)
        torch.testing.assert_close(
            local_grad,
            expected_table_grad,
            rtol=1.0e-5,
            atol=1.0e-6,
        )

        original_hash = parallel.hash_mapping.forward

        def hash_with_invalid_row(*args):
            """Inject a bad row on one rank to test stage-wide failure."""
            hashed = original_hash(*args)
            if rank == 0:
                hashed.fill_(parallel.logical_num_embeddings)
            return hashed

        with patch.object(parallel.hash_mapping, "forward", side_effect=hash_with_invalid_row):
            try:
                parallel(hidden, local_ids)
            except IndexError as error:
                assert "outside its logical table" in str(error)
            else:
                raise AssertionError("Every rank in the stage must reject the invalid hash row")
    finally:
        dist.destroy_process_group()


def test_engram_vp_lookup_cp_hash_gloo():
    """Check that production Engram uses the planned VP source and CP halo."""
    _run_engram_vp_lookup_cp_hash_gloo(validate_mode=False)


def test_engram_vp_validate_lookup_cp_hash_gloo():
    """Check that Validate retains the VP DTensor and computes local fusion."""
    _run_engram_vp_lookup_cp_hash_gloo(validate_mode=True)
