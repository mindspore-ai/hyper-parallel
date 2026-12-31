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
"""Storage-free logical FSDP inputs and local graph initialization."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
from torch import nn

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.graph_shard_init import (
    GraphInitShard, maybe_shard_meta_parameters, shard_initialization_context, shard_meta_parameters,
)
from hyper_parallel.compile.tracer.graph_tracer import trace_model_graph
from hyper_parallel.core.distributed_checkpoint.utils import create_chunk_list_for_tensor
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Shard, StridedShard
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback


class TestGraphShardInit(unittest.TestCase):
    """Validate shape, padding and fake logical metadata without device storage."""

    def test_pre_shard_initialization_filters_model_paths_and_topology(self) -> None:
        """Plan initialization only for managed sharded or replicated meshes."""
        model = nn.Linear(2, 2, device="meta")
        mesh = MeshContext(dp_shard_size=2)
        setup = DistributedSetup(mesh_context=mesh, strategy_config=FSDP2Config(dp_shard_size=2))
        build = {
            "mesh": mesh,
            "distributed_setup": setup,
            "source_layouts": None,
            "is_meta_device": True,
            "load_base_model": False,
            "validate_placement": False,
            "external": None,
        }
        no_grad_sync = FSDP2Config(dp_shard_size=2, requires_grad_sync=False)
        selective_replication = FSDP2Config(dp_shard_size=2, replicate_params=["weight"])
        cases = (
            {"is_meta_device": False},
            {"load_base_model": True},
            {"validate_placement": True},
            {"external": object()},
            {"mesh": None},
            {"distributed_setup": None},
            {"distributed_setup": DistributedSetup(strategy_config=selective_replication)},
            {"distributed_setup": DistributedSetup(strategy_config=FSDP2Config())},
        )
        with (
            patch("hyper_parallel.compile.graph_shard_init.FSDP2Manager") as manager,
            patch("hyper_parallel.compile.graph_shard_init.shard_meta_parameters") as shard,
        ):
            for overrides in cases:
                with self.subTest(overrides=overrides):
                    maybe_shard_meta_parameters(model, **(build | overrides))
                    manager.assert_not_called()
                    shard.assert_not_called()
            maybe_shard_meta_parameters(model, **build)
            manager.assert_called_once_with(setup.strategy_config, mesh)
            shard.assert_called_once_with(model, manager.return_value, None)

            manager.reset_mock()
            shard.reset_mock()
            delayed = DistributedSetup(mesh_context=mesh, strategy_config=no_grad_sync)
            maybe_shard_meta_parameters(model, **(build | {"distributed_setup": delayed}))
            manager.assert_called_once_with(no_grad_sync, mesh)
            shard.assert_called_once_with(model, manager.return_value, None)

            manager.reset_mock()
            shard.reset_mock()
            # A legacy replica schedule must also preserve its unsharded initialization.
            for context in (
                MeshContext(dp_size=4, dp_shard_size=2, dp_replicate_size=2),
                MeshContext(dp_size=2, dp_shard_size=2, tp_size=2, ep_size=2, edp_shard_size=1),
            ):
                fallback = DistributedSetup(mesh_context=context, strategy_config=no_grad_sync)
                maybe_shard_meta_parameters(model, **(build | {"mesh": context, "distributed_setup": fallback}))
                manager.assert_not_called()
                shard.assert_not_called()

            replica_mesh = MeshContext(cp_size=2, dp_replicate_size=2)
            replica_setup = DistributedSetup(mesh_context=replica_mesh, strategy_config=FSDP2Config())
            maybe_shard_meta_parameters(model, **(build | {"mesh": replica_mesh, "distributed_setup": replica_setup}))
            manager.assert_called_once_with(replica_setup.strategy_config, replica_mesh)
            shard.assert_called_once_with(model, manager.return_value, None)

    def test_mixed_degrees_initialize_replicas_without_tracing_them_as_shards(self) -> None:
        """Use eager initialization layouts for both replicated dense and sharded expert parameters."""
        model = nn.Module()
        model.dense = nn.Linear(4, 4, bias=False, device="meta")
        model.expert = nn.Linear(4, 6, bias=False, device="meta")
        manager = Mock()
        meshes = {}
        for parameter, degree in ((model.dense.weight, 1), (model.expert.weight, 2)):
            mesh = MagicMock(mesh_dim_names=("replicate", "shard"), ndim=2)
            mesh.size.return_value = degree
            mesh.get_local_rank.return_value = 0
            mesh["shard"].rank_list = tuple(range(degree))
            meshes[parameter] = mesh
        manager.parameter_mesh_bindings.return_value = meshes
        layouts = [SimpleNamespace(tensor_shape=shape) for shape in ((4, 4), (6, 4))]
        with patch("hyper_parallel.compile.graph_shard_init.HSDPMeshInfo"), \
             patch("hyper_parallel.compile.graph_shard_init._eager_init_layout", side_effect=layouts):
            shard_meta_parameters(model, manager, {})
        model.to_empty(device="cpu")
        model.alias = model.dense.weight
        dense = model.dense.weight
        with patch("hyper_parallel.compile.graph_shard_init.DTensor.from_local_with_layout",
                   side_effect=lambda local, _layout, *, shape: local) as wrap:
            with shard_initialization_context(model):
                self.assertIsNot(model.dense.weight, dense)
                self.assertIs(model.alias, model.dense.weight)
                nn.init.ones_(model.dense.weight)
        self.assertEqual([call.args[1] for call in wrap.call_args_list], layouts)
        self.assertIs(model.alias, dense)
        self.assertIs(model.dense.weight, dense)
        torch.testing.assert_close(dense, torch.ones(4, 4))
        self.assertEqual(model.expert.weight.shape, (3, 4))
        self.assertEqual(set(model._graph_init_shards), {"expert.weight"})

    def test_fully_sharded_embedding_init_keeps_the_logical_trace_shape(self) -> None:
        """Capture a padded full embedding but only initialize local rows."""
        model = nn.Embedding(11, 4, padding_idx=7, device="meta")
        mesh = MagicMock(mesh_dim_names=("dp_shard",), ndim=1)
        mesh["dp_shard"].rank_list = (0, 1)
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 1
        manager = Mock()
        manager.parameter_mesh_bindings.return_value = {model.weight: mesh}
        with patch("hyper_parallel.compile.graph_shard_init.FSDPMeshInfo"), \
             patch("hyper_parallel.compile.graph_shard_init._eager_init_layout") as layout:
            layout.return_value.tensor_shape = (11, 4)
            shard_meta_parameters(model, manager, {})
        self.assertEqual(model.weight.shape, (6, 4))
        model.to_empty(device="cpu")
        physical = model.weight
        with patch("hyper_parallel.compile.graph_shard_init.DTensor.from_local_with_layout",
                   side_effect=lambda local, _layout, *, shape: local) as wrap:
            with shard_initialization_context(model):
                self.assertEqual(model.weight.shape, (5, 4))
                self.assertEqual(model.padding_idx, 7)
                nn.init.ones_(model.weight)
        self.assertEqual(wrap.call_args.kwargs["shape"], (11, 4))
        self.assertIs(model.weight, physical)
        torch.testing.assert_close(model.weight[:-1], torch.ones(5, 4), atol=0, rtol=0)
        torch.testing.assert_close(model.weight[-1], torch.zeros(4), atol=0, rtol=0)
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                graph = trace_model_graph(model, lambda module, indices: module(indices).sum(),
                                          {"indices": torch.tensor([0, 7, 10])}, dynamic=dynamic)
                self.assertEqual(graph.param_shapes["weight"], (11, 4))
                self.assertEqual(graph.example_inputs[0].shape, (11, 4))
                self.assertEqual(model.weight.shape, (6, 4))

    def test_checkpoint_metadata_uses_combined_layout_for_padded_shards_and_aliases(self) -> None:
        """Save and restore describe each alias and AdamW moment at the valid global offset."""
        model = nn.Linear(2, 3, device="cpu")
        model.alias = model.weight
        mesh = init_device_mesh(
            "cpu", (2, 2), mesh_dim_names=("fsdp_shard", "tp"), rank_list=(0, 1, 2, 3), init_backend=False,
        )
        layout = Layout.from_device_mesh(mesh)
        layout.set_placements((StridedShard(0, split_factor=2, uneven_shard=True), Shard(0)))
        layout.placement_to_tensor_map(2)
        layout.set_tensor_meta((10, 2), (2, 1), model.weight.dtype)
        model._graph_init_shards = {"weight": GraphInitShard((5, 2), (2, 1), 2, 1, (0, 2), layout)}
        compiler = GraphCompiler(model, nn.Module.forward, device=torch.device("cpu"))
        # TorchNPU's foreach auto-selection can probe the NPU even for CPU parameters.
        adamw = torch.optim.AdamW(model.parameters(), foreach=False, fused=False)
        optimizer = ChainedOptimizer(model, {"adamw": adamw})
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = SimpleNamespace(model=model, graph_compiler=compiler, optimizer=optimizer)
        callback._restore_optimizer = True
        callback._is_peft = False

        with patch("hyper_parallel.compile.checkpoint_metadata.dist") as mocked_dist:
            mocked_dist.is_initialized.return_value = True
            mocked_dist.get_rank.return_value = 2
            payload, _ = callback._build_restore_skeleton("checkpoint")
            save_state = callback._optimizer_state_dict([optimizer])
        moments = payload["optimizer"]["state"]["weight"]
        saved_moments = save_state["state"]["weight"]
        tensors = [payload["model"][name] for name in ("weight", "alias")]
        tensors.extend(moments[key] for key in ("exp_avg", "exp_avg_sq"))
        tensors.extend(saved_moments[key] for key in ("exp_avg", "exp_avg_sq"))
        for value in tensors:
            self.assertEqual(value.chunk_info.global_shape, (10, 2))
            chunk, = create_chunk_list_for_tensor(value)
            self.assertEqual(chunk.offsets, (3, 0))
            self.assertEqual(chunk.sizes, (2, 2))
            self.assertEqual(tuple(value.shape), (3, 2))
        self.assertFalse(hasattr(moments["step"], "chunk_info"))
        self.assertFalse(hasattr(payload["model"]["bias"], "chunk_info"))

        manager = CheckpointManager(model, compiler)
        with patch("hyper_parallel.compile.checkpoint_metadata.dist.is_initialized", return_value=True), \
             patch("hyper_parallel.compile.checkpoint_metadata.dist.get_rank", return_value=2), \
             patch("hyper_parallel.models._transformers.checkpoint_loader.DTensor.from_local_with_layout") as wrap:
            wrap.return_value.full_tensor.return_value = torch.zeros(10, 2)
            exported = manager._gather_full_state_dict(keep_state_dict=True)
        self.assertEqual(wrap.call_count, 2)
        for call in wrap.call_args_list:
            self.assertEqual(tuple(call.args[0].shape), (2, 2))
            self.assertIs(call.args[1], layout)
            self.assertEqual(call.kwargs["shape"], (10, 2))
        self.assertEqual(tuple(exported["weight"].shape), (10, 2))
        self.assertEqual(tuple(model.weight.shape), (3, 2))
