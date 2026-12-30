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
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.core.dtensor import _utils
from hyper_parallel.core.dtensor._collective_utils import mesh_broadcast, mesh_scatter, mesh_scatter_ragged
from hyper_parallel.core.dtensor._from_local_utils import run_from_local_checks
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.dtensor.tensor_redistribution import TensorRedistribution
from hyper_parallel.core.utils import communication
from hyper_parallel.distributed import mesh as topology


@contextmanager
def _mock_dist(rank: int = 0):
    """Simulate process group creation and expose the calls for identity checks."""
    with (
        patch.object(topology.dist, "is_initialized", return_value=True),
        patch.object(topology.dist, "get_rank", return_value=rank),
        patch.object(topology.dist, "new_group", side_effect=SimpleNamespace) as create,
    ):
        yield create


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
                with _mock_dist():
                    mesh.build_meshs("cpu", world_size=64)
                    cp_group = mesh.cp_mesh.get_group()
                    fsdp_group = mesh.fsdp_non_moe_mesh["fsdp_shard"].get_group()
                    self.assertEqual(cp_group.ranks, list(range(0, 32 * tp_size, tp_size)))
                    self.assertEqual(cp_group.ranks, fsdp_group.ranks)
                    self.assertIsNot(cp_group, fsdp_group)
                    self.assertIs(fsdp_group, mesh.fsdp_non_moe_mesh.get_group("fsdp_shard"))

                    if ep_size > 1:
                        expert_group = mesh.fsdp_moe_mesh["edp_shard"].get_group()
                        self.assertEqual(cp_group.ranks, expert_group.ranks)
                        self.assertIsNot(cp_group, expert_group)
                        self.assertIsNot(fsdp_group, expert_group)
                        self.assertIs(mesh.device_mesh.get_group("tp"), mesh.fsdp_non_moe_mesh.get_group("tp"))

    def test_group_cache_is_shared_across_entry_points(self) -> None:
        """Feature: Shared communication cache.
        Description: Look up the same ranks in different orders through both entry points.
        Expectation: Each domain creates one group and reuses it across both helpers.
        """
        with patch.object(topology.dist, "get_rank", return_value=0), patch.object(
            topology.dist, "new_group", side_effect=lambda **_: object(),
        ) as create:
            cp = communication.split_group(split_ranks=[[0, 1]])
            fsdp = _utils.split_group(split_ranks=[[1, 0]], group_desc="fsdp_shard")
            self.assertIsNot(cp, fsdp)
            self.assertIs(fsdp, communication.split_group(split_ranks=[[0, 1]], group_desc="fsdp_shard"))
            self.assertIs(cp, _utils.get_created_group([1, 0]))
            self.assertEqual(create.call_count, 2)

    def test_from_group_preserves_the_supplied_group_and_layout(self) -> None:
        """Feature: Isolated process group round trip.
        Description: Rebuild an FSDP mesh and its layout before and after creating the CP group.
        Expectation: Both creation orders preserve the exact FSDP and CP handles.
        """
        for isolated_first in (True, False):
            with (
                self.subTest(isolated_first=isolated_first),
                _mock_dist() as create,
                patch.object(topology.dist, "get_process_group_ranks", return_value=[0, 1]),
            ):
                clear_device_mesh_cache()
                if not isolated_first:
                    communication.split_group(split_ranks=[[0, 1]])
                fsdp = communication.split_group(split_ranks=[[0, 1]], group_desc="fsdp_shard")
                wrapped = DeviceMesh.from_group(fsdp, "cpu", mesh_dim_names=("fsdp_shard",))
                if isolated_first:
                    self.assertIsNone(communication.get_created_group([0, 1]))
                cp = communication.split_group(split_ranks=[[0, 1]])
                self.assertIs(wrapped.get_group(), fsdp)
                self.assertIs(communication.get_created_group([0, 1]), cp)
                self.assertIsNot(cp, fsdp)
                layout = Layout.from_device_mesh(wrapped)
                layout.update_mesh()
                self.assertIs(layout.mesh.get_group(), fsdp)
                self.assertEqual(create.call_count, 2)

    def test_from_group_list_preserves_each_axis_and_its_slices(self) -> None:
        """Feature: Process group lists.
        Description: Wrap a default axis and an isolated axis and slice them separately.
        Expectation: Each slice retains the supplied handle without replacing the CP group.
        """
        with (
            patch.object(topology.dist, "get_rank", return_value=0),
            patch.object(topology.dist, "new_group", side_effect=SimpleNamespace),
            patch.object(topology.dist, "get_process_group_ranks", side_effect=lambda pg: pg.ranks),
        ):
            dp = communication.split_group(split_ranks=[[0, 2]])
            cp = communication.split_group(split_ranks=[[0, 1]])
            fsdp = communication.split_group(split_ranks=[[0, 1]], group_desc="fsdp_shard")
            wrapped = DeviceMesh.from_group(
                [dp, fsdp], "cpu", mesh=[[0, 1], [2, 3]], mesh_dim_names=("dp", "fsdp_shard"),
            )
            self.assertIs(wrapped["dp"].get_group(), dp)
            self.assertIs(wrapped["fsdp_shard"].get_group(), fsdp)
            self.assertIs(communication.get_created_group([0, 1]), cp)

    def test_from_group_distinguishes_external_groups_with_identical_members(self) -> None:
        """Feature: External process groups.
        Description: Wrap three different handles with the same dimension name and rank list.
        Expectation: Mesh keys stay distinct and layout refresh preserves each explicit binding.
        """
        first, second, third = object(), object(), object()
        with patch.object(topology.dist, "get_process_group_ranks", return_value=[0, 1]):
            groups = (first, second, third)
            meshes = [DeviceMesh.from_group(pg, "cpu", mesh_dim_names=("dp",)) for pg in groups]
            self.assertEqual(len({mesh.to_hash() for mesh in meshes}), len(groups))
            for mesh, group in zip(meshes, groups):
                self.assertIs(mesh.get_group(), group)
            for mesh, group in zip(meshes[1:], groups[1:]):
                layout = Layout.from_device_mesh(mesh)
                layout.update_mesh()
                self.assertIs(layout.mesh.get_group(), group)
            self.assertIs(communication.get_created_group([0, 1]), first)

    def test_lazy_child_creates_all_sibling_groups_in_world_order(self) -> None:
        """Feature: Deferred group creation on a mesh slice.
        Description: Trigger the first broadcast on one child of a two-dimensional lazy mesh.
        Expectation: Every rank creates both sibling groups in the same order.
        """
        for rank in range(4):
            with (
                self.subTest(rank=rank),
                _mock_dist(rank=rank) as create,
                patch.object(topology.dist, "get_global_rank", side_effect=lambda pg, idx: pg.ranks[idx]),
                patch.object(topology.dist, "broadcast"),
            ):
                clear_device_mesh_cache()
                root = init_device_mesh(
                    "cpu", (2, 2), mesh_dim_names=("dp", "fsdp_shard"), init_backend=False,
                    group_aliases={"fsdp_shard": "fsdp.shard"},
                )
                child = root["fsdp_shard"]
                mesh_broadcast(torch.ones(1), child, 0)
                self.assertEqual([call.kwargs["ranks"] for call in create.call_args_list], [[0, 1], [2, 3]])
                self.assertEqual(child.get_group().group_desc, "fsdp.shard")
                self.assertIn(rank, child.get_group().ranks)

    def test_scatter_uses_lazy_shard_group(self) -> None:
        """Feature: Ragged and uniform scatter on a deferred FSDP group.
        Description: Scatter uneven then uniform chunks from group rank one on the second pair of ranks.
        Expectation: Both paths use the isolated group and map group ranks to global ranks two and three.
        """
        with (
            _mock_dist(rank=3),
            patch.object(topology.dist, "get_group_rank", side_effect=lambda pg, rank: pg.ranks.index(rank)),
            patch.object(topology.dist, "get_global_rank", side_effect=lambda pg, idx: pg.ranks[idx]),
            patch.object(topology.dist, "isend") as send,
            patch.object(topology.dist, "scatter") as scatter,
        ):
            cp = communication.split_group(split_ranks=[[2, 3]])
            mesh = init_device_mesh(
                "cpu", (2, 2), mesh_dim_names=("dp", "fsdp_shard"), init_backend=False,
                group_aliases={"fsdp_shard": "fsdp.shard"},
            )
            chunks = [torch.tensor([1]), torch.tensor([2, 3])]
            output = mesh_scatter_ragged(torch.empty_like(chunks[1]), chunks, mesh, 1, group_src=1)
            shard = mesh.get_group("fsdp_shard")
            self.assertIsNot(shard, cp)
            self.assertEqual(shard.group_desc, "fsdp.shard")
            torch.testing.assert_close(output, chunks[1])
            send.assert_called_once_with(chunks[0], dst=2, group=shard)
            send.return_value.wait.assert_called_once_with()

            uniform = [torch.zeros(2), torch.ones(2)]
            buffer = torch.empty_like(uniform[1])
            mesh_scatter(buffer, uniform, mesh, 1, group_src=1)
            scatter.assert_called_once_with(buffer, uniform, src=3, group=shard)

    def test_from_local_checks_use_flattened_alias_for_metadata(self) -> None:
        """Feature: Metadata checks on a two-dimensional lazy mesh.
        Description: Check a replicated tensor with a default group already covering the same four ranks.
        Expectation: Metadata uses the isolated flattened group while broadcasts use the two original axes.
        """
        with (
            _mock_dist(rank=3),
            patch.object(topology.dist, "get_global_rank", side_effect=lambda pg, idx: pg.ranks[idx]),
            patch.object(topology.dist, "all_gather_object") as gather,
            patch.object(topology.dist, "broadcast") as broadcast,
        ):
            cp = communication.split_group(split_ranks=[[0, 1, 2, 3]])
            mesh = init_device_mesh(
                "cpu", (2, 2), mesh_dim_names=("dp", "fsdp_shard"), init_backend=False,
                group_aliases={"fsdp_shard": "fsdp.shard"},
            )
            run_from_local_checks(torch.ones(2), mesh, [Replicate(), Replicate()])
            gather.assert_called_once()
            flat = gather.call_args.kwargs["group"]
            self.assertIs(flat, mesh.flatten().get_group())
            self.assertIsNot(flat, cp)
            self.assertEqual(flat.ranks, cp.ranks)
            self.assertEqual(len(gather.call_args.args[0]), 4)
            self.assertEqual([call.kwargs["src"] for call in broadcast.call_args_list], [1, 2])
            self.assertEqual([call.kwargs["group"] for call in broadcast.call_args_list],
                             [mesh.get_group("dp"), mesh.get_group("fsdp_shard")])

    def test_replicate_check_broadcasts_from_group_rank_zero(self) -> None:
        """Feature: Replicate validation in DTensor.from_local.
        Description: Check a replicated tensor on a group whose first global rank is two.
        Expectation: The integer mesh axis resolves to the group and broadcasts from rank two.
        """
        group = object()
        local = torch.ones(1)
        with (
            patch.object(topology.dist, "get_process_group_ranks", return_value=[2, 3]),
            patch.object(topology.dist, "get_global_rank", return_value=2) as resolve,
            patch.object(topology.dist, "all_gather_object"),
            patch.object(topology.dist, "broadcast") as broadcast,
        ):
            mesh = DeviceMesh.from_group(group, "cpu", mesh_dim_names=("fsdp_shard",))
            run_from_local_checks(local, mesh, [Replicate()])
            resolve.assert_called_once_with(group, 0)
            broadcast.assert_called_once_with(local, src=2, group=group)

    def test_pp_stage_and_vocab_domains(self) -> None:
        """Feature: Pipeline and vocabulary parallelism.
        Description: Construct CP, dense and vocabulary groups on the second pipeline stage.
        Expectation: The three groups have identical members but different identities.
        """
        mesh = topology.MeshContext(pp_size=2, cp_size=2, tp_size=2, dp_shard_size=2, vp_size=2, vdp_shard_size=2)
        with _mock_dist(rank=4):
            mesh.build_meshs("cpu", world_size=8)
            groups = [mesh.cp_mesh.get_group(), mesh.fsdp_non_moe_mesh.get_group("fsdp_shard"),
                      mesh.fsdp_vocab_mesh.get_group("vdp_shard")]
            self.assertEqual([group.ranks for group in groups], [[4, 6]] * 3)
            self.assertEqual(len(set(map(id, groups))), 3)

    def test_flattened_hsdp_mesh_keeps_its_group_separate_from_cp(self) -> None:
        """Feature: Preserve the HSDP communication domain.
        Description: Flatten the HSDP mesh and rebuild a layout using the resulting mesh.
        Expectation: The rebuilt layout retains the HSDP process group, separate from CP.
        """
        mesh = topology.MeshContext(cp_size=32, dp_shard_size=16, dp_replicate_size=2)
        with _mock_dist():
            mesh.build_meshs("cpu", world_size=32)
            cp_group = mesh.cp_mesh.get_group()
            replicate_mesh = mesh.fsdp_non_moe_mesh[("fsdp_replicate", "fsdp_shard")].flatten()
            layout = Layout.from_device_mesh(replicate_mesh)
            layout.update_mesh()

            replicate_group = layout.mesh.get_group()
            self.assertEqual(cp_group.ranks, replicate_group.ranks)
            self.assertIsNot(cp_group, replicate_group)
            self.assertIs(replicate_group, replicate_mesh.get_group())

    def test_cached_axis_lookup_sees_later_flatten(self) -> None:
        """Feature: Isolated redistribution on an HSDP mesh.
        Description: Resolve a shard twice, then register a two-axis view after a lookup miss.
        Expectation: Axis coordinates are cached and the combined plan uses the new isolated group.
        """
        with (
            _mock_dist(),
            patch.object(_utils, "differentiable_all_gather_concat") as gather,
        ):
            ctx = topology.MeshContext(cp_size=4, dp_shard_size=2, dp_replicate_size=2)
            ctx.build_meshs("cpu", world_size=4)
            mesh = ctx.fsdp_non_moe_mesh
            shard = mesh.get_group("fsdp_shard")
            with patch.object(mesh, "get_devices_for_axis", wraps=mesh.get_devices_for_axis) as peers:
                self.assertIs(mesh.bound_group_for_ranks([0, 1]), shard)
                peers.reset_mock()
                self.assertIs(mesh.bound_group_for_ranks([1, 0]), shard)
                peers.assert_not_called()
            self.assertIsNone(mesh.bound_group_for_ranks(range(4)))
            flat = mesh["fsdp_replicate", "fsdp_shard"].flatten()
            self.assertIsNot(flat.get_group(), ctx.cp_mesh.get_group())
            TensorRedistribution()._run_plan(torch.ones(1), [("all_concat", [0, 4, list(range(4))])], mesh)
            self.assertIs(gather.call_args.args[1], flat.get_group())
            self.assertIsNone(mesh["fsdp_shard"].bound_group_for_ranks(range(4)))

    def test_stage_aliases_only_fsdp_axes_without_mutating_input(self) -> None:
        """The axes that need isolation may include the last dimension."""
        options = {"mesh_dim_names": ("tp", "fsdp_shard"), "init_backend": False}
        with patch.object(topology, "_init_topology_mesh") as build:
            topology.MeshContext(cp_size=2)._stage_mesh(options, fsdp=True)
        self.assertNotIn("group_aliases", options)
        self.assertEqual(build.call_args.args[0]["group_aliases"], {"fsdp_shard": "fsdp.shard"})

    def test_group_alias_is_independent_of_axis_name(self) -> None:
        """Equal aliases reuse a group across names, different aliases split a single axis."""
        with _mock_dist() as create:
            aliases = {"dp": "dense"}
            dense = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), group_aliases=aliases)
            aliases["dp"] = "experts"
            expert = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), group_aliases=aliases)
            renamed = init_device_mesh("cpu", (2,), mesh_dim_names=("shard",), group_aliases={"shard": "dense"})
            default = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
            self.assertIs(dense.get_group(), renamed.get_group())
            self.assertIsNot(dense.get_group(), expert.get_group())
            self.assertIsNot(default.get_group(), dense.get_group())
            self.assertEqual(dense.get_group().group_desc, "dense")
            self.assertEqual(create.call_count, 3)
            layout = Layout.from_device_mesh(dense)
            layout.update_mesh()
            self.assertIs(layout.mesh.get_group(), dense.get_group())

    def test_concatenate_uninitialized_meshes(self) -> None:
        """Feature: Offline mesh concatenation.
        Description: Join two axes without a backend, then initialize their groups explicitly.
        Expectation: No lazy groups appear before initialization and both axes work afterwards.
        """
        with _mock_dist() as create:
            root = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp"), init_backend=False)
            joined = DeviceMesh.concatenate([root["dp"], root["cp"]])
            with self.assertRaisesRegex(RuntimeError, "process groups not initialized"):
                joined.get_group("dp")
            create.assert_not_called()
            joined._initialize_process_groups()
            self.assertIsNot(joined.get_group("dp"), joined.get_group("cp"))

    def test_redistribution_keeps_bound_group(self) -> None:
        """Feature: Preserve source group identity through cached redistribution plans.
        Description: Gather a sharded tensor twice on the same rank pair as CP.
        Expectation: Each gather uses the source domain and reconstructs the expected values.
        """
        with (
            _mock_dist(),
            patch.object(_utils, "differentiable_all_gather_concat") as gather,
        ):
            cp = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp")).get_group("cp")
            mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "fsdp_shard"),
                                    group_aliases={"fsdp_shard": "fsdp.shard"})
            fsdp = mesh.get_group("fsdp_shard")
            self.assertIsNot(cp, fsdp)
            dt = DTensor.from_local(torch.tensor([[1., 2.]]), mesh, [Replicate(), Shard(0)])
            gather.return_value = torch.tensor([[1., 2.], [3., 4.]])
            for _ in range(2):
                result = dt.redistribute(mesh, [Replicate(), Replicate()])
                self.assertIs(gather.call_args.args[1], fsdp)
                torch.testing.assert_close(result.to_local(), gather.return_value)
            self.assertEqual(gather.call_count, 2)
            for name, args in (("AllConcat", [0, 1, 0]), ("all_concat", [0, 2, [0, 1]])):
                TensorRedistribution()._run_plan(dt.to_local(), [(name, args)], mesh)
                self.assertIs(gather.call_args.args[1], fsdp)
            self.assertIsNone(mesh.bound_group_for_ranks([0, 1, 2, 3]))

    def test_concatenate_preserves_same_rank_binding(self) -> None:
        """Recover the root coordinates of a wrapped axis without taking its default group."""
        for rank in range(4):
            with (
                self.subTest(rank=rank),
                _mock_dist(rank=rank),
                patch.object(topology.dist, "get_process_group_ranks", side_effect=lambda pg: pg.ranks),
            ):
                clear_device_mesh_cache()
                root = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp_shard", "tp"))
                for alias in ("fsdp_shard", "dense"):
                    pg = communication.split_group(split_ranks=[[0, 2], [1, 3]], group_desc=alias)
                    wrapped = DeviceMesh.from_group(pg, "cpu", mesh_dim_names=("fsdp_shard",))
                    combined = DeviceMesh.concatenate([wrapped, root["tp"]])
                    self.assertIs(combined.get_group("fsdp_shard"), pg)
                    self.assertIs(combined["fsdp_shard"].get_group(), pg)
                    self.assertIsNot(root.get_group("fsdp_shard"), pg)
                    self.assertIs(combined.get_group("tp"), root.get_group("tp"))
                    layout = Layout.from_device_mesh(combined)
                    layout.update_mesh()
                    self.assertIs(layout.mesh.get_group("fsdp_shard"), pg)

    def test_group_aliases_survive_reshape(self) -> None:
        """Distinct aliases stay separate after splitting and flattening the same layout."""
        with _mock_dist():
            views = []
            for alias in ("dense", "expert"):
                mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("dp",), group_aliases={"dp": alias})
                views.append(mesh._unflatten("dp", (2, 2), ("replica", "shard")))
            self.assertIsNot(views[0].get_group("shard"), views[1].get_group("shard"))
            self.assertIsNot(views[0].flatten("all").get_group(), views[1].flatten("all").get_group())

    def test_invalid_group_aliases(self) -> None:
        """An unknown axis or empty alias must not silently reuse the default group."""
        for aliases in ({"wrong": "dense"}, {"dp": ""}, {"dp": " "}, {"dp": 3}):
            with self.subTest(aliases=aliases), self.assertRaises(ValueError):
                init_device_mesh("cpu", (2,), mesh_dim_names=("dp",), rank_list=(0, 1),
                                 init_backend=False, group_aliases=aliases)
