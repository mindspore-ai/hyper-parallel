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
"""Vocabulary topology tests independent of communication backends."""

import unittest
from unittest.mock import patch

from hyper_parallel.distributed.mesh import (
    LogicalDeviceMesh, MeshContext, ParallelTopologySpec, infer_minimum_world_size, resolve_parallel_layout,
)


class TestLayoutErrors(unittest.TestCase):
    """Check that the failed constraint includes the actual operands."""

    def test_invalid_layout_messages(self) -> None:
        """Exercise dense and expert factorizations before any group creation."""
        for degrees, expected in (
            ((3, 1, 1, 1, 1, 1), "world_size should be divisible by TP*CP*PP, but 8 % 3 (TP=3, CP=1, PP=1) != 0."),
            ((1, 2, 1, 1, 3, 1), "DP*CP size should be divisible by dp_shard_size, but 8 (DP=4, CP=2) % 3 != 0."),
            ((1, 1, 1, 3, 1, 1), "expert domain size should be divisible by ep_size, but 8 % 3 != 0."),
            ((1, 1, 1, 2, 1, 3), "expert data-parallel size should be divisible by edp_shard_size, "
                                 "but 4 (expert domain size=8, EP=2) % 3 != 0."),
        ):
            with self.subTest(degrees=degrees):
                spec = ParallelTopologySpec(*degrees, False, False)
                with self.assertRaises(ValueError) as error:
                    resolve_parallel_layout(spec, 8)
                self.assertEqual(str(error.exception), expected)


class TestVocabMesh(unittest.TestCase):
    """Verify VP and EP partition the stage independently."""

    def test_expert_and_vocab_axes_share_the_stage_independently(self):
        """Accept EP4 and VP6 together on 12 ranks per stage."""
        spec = ParallelTopologySpec(1, 1, 2, 4, 3, 1, False, False, vp_size=6, vdp_shard_size=2)
        self.assertEqual(infer_minimum_world_size(spec), 24)
        layout = resolve_parallel_layout(spec, 24)
        self.assertEqual(layout.vdp_size, 2)
        self.assertEqual(layout.vdp_replicate_size, 1)

        def fake_mesh(kwargs):
            """Build shapes without creating distributed process groups."""
            return LogicalDeviceMesh(kwargs["mesh_dim_names"], kwargs["mesh_shape"])

        with patch("hyper_parallel.distributed.mesh._init_topology_mesh", side_effect=fake_mesh):
            first = MeshContext.from_layout(layout)
            first.build_meshs("cpu", 24)
            second = MeshContext.from_layout(layout)
            second.ep_size = 1
            second.build_meshs("cpu", 24)

        self.assertEqual(first.vp_mesh.mesh_dim_names, ("vp",))
        self.assertEqual(first.vp_mesh.size(), 6)
        self.assertEqual(first.vfsdp_mesh.size(), 2)
        self.assertEqual(first.fsdp_vocab_mesh, second.fsdp_vocab_mesh)
        self.assertEqual(first.fsdp_moe_mesh["ep"].size(), 4)
        self.assertIsNone(second.fsdp_moe_mesh)

    def test_invalid_topology_is_rejected_before_group_creation(self):
        """Reject invalid degrees and invalid stage/storage factorizations."""
        for field, value in (("vp_size", 0), ("vp_size", 2.0), ("vdp_shard_size", True)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                ParallelTopologySpec(1, 1, 1, 1, 1, 1, False, False, **{field: value})
        for vocab_degree, shard_degree, expected in (
            (3, 1, r"stage size should be divisible by vp_size, but 8 .* % 3 != 0"),
            (4, 3, r"VDP size should be divisible by vdp_shard_size, but 2 .* % 3 != 0"),
        ):
            with (self.subTest(vp=vocab_degree, shard=shard_degree),
                  patch("hyper_parallel.distributed.mesh._init_topology_mesh") as create):
                mesh = MeshContext(dp_size=8, dp_shard_size=8, vp_size=vocab_degree, vdp_shard_size=shard_degree)
                with self.assertRaisesRegex(ValueError, expected):
                    mesh.build_meshs("cpu", 8)
                create.assert_not_called()

    def test_vp1_uses_dense_storage_with_inactive_vdp_degree(self) -> None:
        """An inactive VDP degree does not constrain planning or build a mesh."""
        spec = ParallelTopologySpec(1, 1, 1, 1, 2, 1, False, False, vdp_shard_size=5)
        self.assertEqual(infer_minimum_world_size(spec), 2)
        layout = resolve_parallel_layout(spec, 4)
        self.assertEqual((layout.vdp_size, layout.vdp_replicate_size), (1, 1))
        planned = MeshContext.from_layout(layout)
        direct = MeshContext(dp_size=4, dp_shard_size=2, dp_replicate_size=2, vdp_shard_size=5)

        def fake_mesh(kwargs):
            """Capture the logical mesh created by each runtime call."""
            return LogicalDeviceMesh(kwargs["mesh_dim_names"], kwargs["mesh_shape"])

        for mesh in (planned, direct):
            with self.subTest(mesh=mesh), patch(
                "hyper_parallel.distributed.mesh._init_topology_mesh", side_effect=fake_mesh,
            ):
                self.assertEqual(mesh.vocab_mesh_dimensions(), ((), ()))
                mesh.build_meshs("cpu", 4)
                self.assertIsNone(mesh.fsdp_vocab_mesh)
                self.assertIsNone(mesh.vp_mesh)
                self.assertIsNone(mesh.vfsdp_mesh)
                self.assertEqual((mesh.vdp_shard_size, mesh.vdp_replicate_size), (1, 1))
                self.assertEqual(mesh.fsdp_non_moe_mesh["fsdp_shard"].size(), 2)
