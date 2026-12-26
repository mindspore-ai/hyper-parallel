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
"""Unit coverage for vocabulary row partitions and single-owner lookup."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed import vocab_parallel
from hyper_parallel.distributed._builder.source_shard import build_source_shard_info
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import LogicalDeviceMesh, MeshContext
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.plan import ShardingPlan
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.vocab_parallel import VocabPartition, vocab_lookup
from hyper_parallel.trainer.config.resolver import resolve_config
from tests.common.engram_family import mock_vp_group


class TestVocabPartition(unittest.TestCase):
    """Validate the table geometry and the identity of borrowed groups."""

    def test_rejects_invalid_geometry(self) -> None:
        """Reject empty, undersized, nondivisible, and invalid-degree tables."""
        for logical, physical, size in ((0, 8, 2), (9, 8, 2), (7, 7, 2), (7, 8, 0), (7, 8, True)):
            with self.subTest(logical=logical, physical=physical, size=size):
                with self.assertRaisesRegex(ValueError, "VP|vp_size"):
                    VocabPartition(logical, physical, size)

    def test_validates_group_rank_and_mesh(self) -> None:
        """Bind the exact job group and check coordinates at construction time."""
        group = mock_vp_group(2, 1)
        mesh = SimpleNamespace(vp_size=2, vp_mesh=SimpleNamespace(get_local_rank=lambda: 1, get_group=lambda: group))
        partition = VocabPartition.from_mesh(mesh, 7, 8)
        self.assertIs(partition.vp_group, group)
        self.assertIs(partition.mesh_context, mesh)
        self.assertEqual((partition.global_row_start, partition.rows_per_owner), (4, 4))
        for vp_group, rank, message in (
            (None, 1, "explicit process group"),
            (group, 2, "outside vp_size"),
            (group, 0, "size or local rank"),
            (mock_vp_group(3, 1), 1, "size or local rank"),
            (mock_vp_group(2, 1), 1, "job's VP process group"),
        ):
            with self.subTest(rank=rank, message=message):
                with self.assertRaisesRegex(ValueError, message):
                    VocabPartition(7, 8, 2, rank, vp_group, mesh)

    def test_vp_package_dependencies(self) -> None:
        """Catch direct dependencies on experts, model adapters, and Engram."""
        for source in Path(vocab_parallel.__file__).parent.glob("*.py"):
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    imports = [node.module or ""]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for module in imports:
                    self.assertNotRegex(module, r"(^|\.)(expert_parallel|engram|models)(\.|$)", source.name)


class TestVocabLookup(unittest.TestCase):
    """Exercise validation and shape restoration without a process group."""

    def test_vp1_calls_owner_once_and_keeps_gradient(self) -> None:
        """Empty, scalar and shaped requests preserve shape and autograd."""
        partition = VocabPartition(7, 8)
        table = nn.Embedding(8, 2)
        lookup = Mock(side_effect=table)
        requests = (
            torch.tensor(6), torch.tensor([[[1, 5, 1]]], dtype=torch.int32), torch.empty(2, 0, dtype=torch.long),
        )
        for ids in requests:
            with self.subTest(shape=ids.shape), patch("torch.distributed.all_reduce") as reduce, patch(
                "hyper_parallel.distributed.vocab_parallel.routing.ragged_all_to_all",
            ) as exchange:
                result = vocab_lookup(ids, lookup, partition=partition)
                torch.testing.assert_close(result, table(ids.long()))
                result.sum().backward()
                self.assertEqual(lookup.call_count, 1)
                self.assertEqual(lookup.call_args.args[0].dtype, torch.int64)
                self.assertIsNotNone(table.weight.grad)
                reduce.assert_not_called()
                exchange.assert_not_called()
                lookup.reset_mock()
                table.zero_grad(set_to_none=True)

    def test_rejects_invalid_ids_before_lookup(self) -> None:
        """VP1 rejects padding rows, negative rows and unsupported dtypes."""
        partition = VocabPartition(7, 8)
        lookup = Mock()
        for ids, error, message in (
            (torch.tensor([7]), IndexError, "outside its logical table"),
            (torch.tensor([-1]), IndexError, "outside its logical table"),
            (torch.tensor([1.0]), TypeError, "int32 or int64"),
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(error, message):
                vocab_lookup(ids, lookup, partition=partition)
        lookup.assert_not_called()


class TestVocabLayoutRestrictions(unittest.TestCase):
    """Pin the layout checks that protect VP weights and the graph entry point."""

    def test_rejects_an_alias_between_vp_and_dense_weights(self) -> None:
        """Reject a cross-domain alias at the normal plan-application entry."""
        model = nn.Module()
        model.embed = nn.Embedding(8, 2)
        model.head = nn.Linear(2, 8, bias=False)
        model.head.weight = model.embed.weight
        weight = model.embed.weight
        mesh = MeshContext(
            device_mesh=LogicalDeviceMesh(("dp", "cp", "tp"), (2, 1, 1)),
            fsdp_vocab_mesh=LogicalDeviceMesh(("vp",), (2,)),
            vp_size=2,
        )
        plan = ShardingPlan(
            modules={"embed": ModuleShardingSpec(params={"weight": {"vp": Shard(0)}})},
            parallel_modules={"embed": ParallelModuleSpec(
                "test.rows", "mesh", {"forward": ("input",)}, options={"parameter_axes": {"weight": "vp"}},
                validate=Mock(),
            )},
            vp_size=2,
        )
        with self.assertRaisesRegex(ValueError, "aliases cannot span vocabulary"):
            apply_sharding_plan(model, plan, mesh)
        self.assertIs(model.embed.weight, weight)
        self.assertIs(model.head.weight, weight)
        plan.vp_size = 1
        plan.modules["embed"].params["weight"] = {}
        dense_mesh = LogicalDeviceMesh(("tp",), (1,))
        self.assertIs(build_source_shard_info(plan, dense_mesh)["embed.weight"][1], dense_mesh)

    def test_vp_layout_requires_a_matching_lookup_protocol(self) -> None:
        """The lookup declaration and VP row sharding must agree before mutation."""
        model = nn.Embedding(8, 2)
        weight = model.weight
        mesh = MeshContext(
            device_mesh=LogicalDeviceMesh(("dp", "cp", "tp"), (2, 1, 1)),
            fsdp_vocab_mesh=LogicalDeviceMesh(("vp",), (2,)),
            vp_size=2,
        )
        plan = ShardingPlan(modules={"": ModuleShardingSpec(params={"weight": {"vp": Shard(0)}})}, vp_size=2)
        with self.assertRaisesRegex(ValueError, "declared vocabulary parameter"):
            apply_sharding_plan(model, plan, mesh)
        plan.parallel_modules[""] = ParallelModuleSpec(
            "test.rows", "mesh", {"forward": ("input",)}, options={"parameter_axes": {"weight": "vp"}},
            validate=Mock(),
        )
        plan.modules[""].params["weight"] = {}
        with self.assertRaisesRegex(ValueError, r"requires VP Shard\(0\)"):
            apply_sharding_plan(model, plan, mesh)
        self.assertIs(model.weight, weight)

    def test_graph_mode_uses_effective_vp_degree(self) -> None:
        """Only an active VP degree blocks graph mode."""
        config = {
            "model": {"_target_": "torch.nn.Identity"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "compile": {"enabled": True, "use_joint_graph": True},
            "fsdp_config": {"vdp_shard_size": 2},
        }
        self.assertTrue(resolve_config(config).compile.selects_graph_compiler())
        with self.assertRaisesRegex(ValueError, "Graph compilation.*vp_size"):
            resolve_config({**config, "accelerator": {"vp_size": 2}})
