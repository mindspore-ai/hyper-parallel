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
"""Parallel topology tests independent of communication backends."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.distributed.mesh import (
    LogicalDeviceMesh, MeshContext, ParallelTopologySpec, infer_minimum_world_size, resolve_parallel_layout,
)


class TestSequenceParallel(unittest.TestCase):
    """Check the effective SP flag without changing the requested configuration."""

    def test_sequence_parallel_requires_tensor_parallelism(self) -> None:
        """Feature: Effective sequence parallelism in the parallel topology.
        Description: Vary the requested SP flag and TP degree with both CP and EP enabled.
        Expectation: Only TP1 with SP requested warns and disables SP, preserving the original config.
        """
        fsdp = SimpleNamespace(dp_shard_size=1, edp_shard_size=1)
        for tp, requested in ((1, True), (1, False), (8, True), (8, False)):
            with self.subTest(tp=tp, requested=requested):
                accelerator = SimpleNamespace(
                    tp_size=tp, cp_size=2, pp_size=1, ep_size=8, sequence_parallel=requested, loss_parallel=False,
                )
                config = SimpleNamespace(accelerator=accelerator, fsdp_config=fsdp)
                capture = self.assertLogs if tp == 1 and requested else self.assertNoLogs
                with capture("hyper_parallel.distributed.mesh", level="WARNING"):
                    spec = ParallelTopologySpec.from_config(config)
                self.assertEqual(spec.sequence_parallel, tp > 1 and requested)
                self.assertEqual(accelerator.sequence_parallel, requested)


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
        for vocab_degree, shard_degree in ((3, 1), (4, 3)):
            with (self.subTest(vp=vocab_degree, shard=shard_degree),
                  patch("hyper_parallel.distributed.mesh._init_topology_mesh") as create):
                mesh = MeshContext(dp_size=8, dp_shard_size=8, vp_size=vocab_degree, vdp_shard_size=shard_degree)
                with self.assertRaisesRegex(ValueError, r"vp_size=.*vdp_shard_size=.*N=8.*VDP=.*PP=1"):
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
