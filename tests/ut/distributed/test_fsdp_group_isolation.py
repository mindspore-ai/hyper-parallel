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
"""Unit tests for Trainer mesh construction."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.distributed import mesh as topology


class TestMeshContext(unittest.TestCase):
    """Verify process groups used by the Trainer topology."""

    def setUp(self) -> None:
        """Clear mesh and process-group caches around each test."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    def test_cp_and_fsdp_use_distinct_groups_for_the_same_ranks(self) -> None:
        """Feature: Isolate FSDP communication from CP.
        Description: Build dense and expert FSDP meshes that share rank members with CP.
        Expectation: Each FSDP domain has its own process group while TP groups are reused.
        """
        for tp_size, ep_size, edp_shard_size in ((1, 1, 1), (2, 2, 32)):
            with self.subTest(tp_size=tp_size, ep_size=ep_size):
                clear_device_mesh_cache()
                mesh = topology.MeshContext(
                    dp_size=2 // tp_size,
                    dp_replicate_size=2 // tp_size,
                    cp_size=32,
                    dp_shard_size=32,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    edp_shard_size=edp_shard_size,
                )
                with (
                    patch.object(topology.dist, "is_initialized", return_value=True),
                    patch.object(topology.dist, "get_rank", return_value=0),
                    patch.object(
                        topology.dist, "new_group", side_effect=lambda ranks, **_: SimpleNamespace(ranks=tuple(ranks)),
                    ),
                ):
                    mesh.build_meshs("cpu", world_size=64)
                    cp_group = mesh.cp_mesh.get_group()
                    fsdp_group = mesh.fsdp_non_moe_mesh["fsdp_shard"].get_group()
                    self.assertEqual(cp_group.ranks, tuple(range(0, 32 * tp_size, tp_size)))
                    self.assertEqual(cp_group.ranks, fsdp_group.ranks)
                    self.assertIsNot(cp_group, fsdp_group)
                    self.assertIs(fsdp_group, mesh.fsdp_non_moe_mesh.get_group("fsdp_shard"))

                    if ep_size > 1:
                        expert_group = mesh.fsdp_moe_mesh["edp_shard"].get_group()
                        self.assertEqual(cp_group.ranks, expert_group.ranks)
                        self.assertIsNot(cp_group, expert_group)
                        self.assertIsNot(fsdp_group, expert_group)
                        self.assertIs(mesh.device_mesh.get_group("tp"), mesh.fsdp_non_moe_mesh.get_group("tp"))

    def test_pp_stage_and_vocab_domains(self) -> None:
        """Keep stage-local CP, dense and vocabulary replica groups isolated on a later PP stage."""
        mesh = topology.MeshContext(pp_size=2, cp_size=2, tp_size=2, dp_shard_size=2, vp_size=2, vdp_shard_size=2)
        with (
            patch.object(topology.dist, "is_initialized", return_value=True),
            patch.object(topology.dist, "get_rank", return_value=4),
            patch.object(topology.dist, "new_group", side_effect=lambda ranks, **_: SimpleNamespace(ranks=tuple(ranks))),
        ):
            mesh.build_meshs("cpu", world_size=8)
            groups = [mesh.cp_mesh.get_group(), mesh.fsdp_non_moe_mesh.get_group("fsdp_shard"),
                      mesh.fsdp_vocab_mesh.get_group("vdp_shard")]
            self.assertEqual([group.ranks for group in groups], [(4, 6)] * 3)
            self.assertEqual(len(set(map(id, groups))), 3)

    def test_flattened_hsdp_mesh_keeps_its_group_separate_from_cp(self) -> None:
        """Feature: Preserve the HSDP communication domain.
        Description: Flatten the HSDP mesh and rebuild a layout using the resulting mesh.
        Expectation: The rebuilt layout retains the HSDP process group, separate from CP.
        """
        mesh = topology.MeshContext(cp_size=32, dp_shard_size=16, dp_replicate_size=2)
        with (
            patch.object(topology.dist, "is_initialized", return_value=True),
            patch.object(topology.dist, "get_rank", return_value=0),
            patch.object(
                topology.dist, "new_group", side_effect=lambda ranks, **_: SimpleNamespace(ranks=tuple(ranks)),
            ),
        ):
            mesh.build_meshs("cpu", world_size=32)
            cp_group = mesh.cp_mesh.get_group()
            replicate_mesh = mesh.fsdp_non_moe_mesh[("fsdp_replicate", "fsdp_shard")].flatten()
            layout = Layout.from_device_mesh(replicate_mesh)
            layout.update_mesh()

            replicate_group = layout.mesh.get_group()
            self.assertEqual(cp_group.ranks, replicate_group.ranks)
            self.assertIsNot(cp_group, replicate_group)
            self.assertIs(replicate_group, replicate_mesh.get_group())
