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
"""Unit tests for graph-mode shard metadata in checkpoint payloads."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from torch import nn

from hyper_parallel.compile.checkpoint_metadata import annotate_optimizer_state_dict, prepare_graph_checkpoint_for_save
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.core.distributed_checkpoint.metadata import (
    CHUNK_INFO,
    ChunkInfo,
    ChunkStorageMetadata,
    FlatChunkInfo,
)
from hyper_parallel.core.distributed_checkpoint.standard_planner import StandardSavePlanner
from hyper_parallel.core.dtensor.placement_types import Shard, StridedShard
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback


class _StubCompiler:
    """Minimal compiled-compiler surface used by the callback."""

    is_compiled = True

    def __init__(self, layouts):
        self._layouts = layouts

    @property
    def parameter_layouts(self) -> dict:
        """Return the pre-built parameter layout mapping."""
        return self._layouts


def _chunk_info(global_shape):
    """Build a full-tensor chunk description for a replicated test parameter."""
    return ChunkInfo(
        chunk=ChunkStorageMetadata(
            offsets=(0,) * len(global_shape), sizes=global_shape
        ),
        global_shape=global_shape,
    )


class TestCheckpointGraphMetadata(unittest.TestCase):
    """The callback copies graph layouts onto the tensors DCP and HF read."""

    def _callback(self, model, layouts):
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = SimpleNamespace(
            model=model, graph_compiler=_StubCompiler(layouts)
        )
        callback._is_peft = False
        return callback

    def test_model_state_carries_layout_and_chunk_info(self) -> None:
        """Detached state_dict values keep the live parameter's shard metadata."""
        model = nn.Linear(4, 4)
        parameter = model.weight
        layout = SimpleNamespace(placements=())
        parameter._sharding_spec = layout
        parameter._layout = layout
        parameter._placements = ()
        setattr(parameter, CHUNK_INFO, _chunk_info((4, 4)))
        callback = self._callback(model, {parameter: layout})

        state_dict = callback._model_state_dict()

        value = state_dict["weight"]
        self.assertIsNot(value, parameter)
        self.assertIs(value._sharding_spec, layout)
        self.assertEqual(getattr(value, CHUNK_INFO).global_shape, (4, 4))

    def test_tied_alias_state_carries_layout_and_chunk_info(self) -> None:
        """A tied alias key shares its canonical parameter's shard metadata."""
        model = nn.Linear(4, 4)
        parameter = model.weight
        model.weight_alias = parameter
        layout = SimpleNamespace(placements=())
        parameter._sharding_spec = layout
        parameter._layout = layout
        parameter._placements = ()
        setattr(parameter, CHUNK_INFO, _chunk_info((4, 4)))
        callback = self._callback(model, {parameter: layout})

        state_dict = callback._model_state_dict()

        self.assertIs(state_dict["weight"]._sharding_spec, layout)
        alias = state_dict["weight_alias"]
        self.assertIs(alias._sharding_spec, layout)
        self.assertEqual(getattr(alias, CHUNK_INFO).global_shape, (4, 4))

    def test_padded_tied_shards_copy_only_on_cpu(self) -> None:
        """CPU aliases need separate storage while device shards can remain views."""
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                model = nn.Linear(3, 2, bias=False, device=device)
                model.weight_alias = model.weight
                layout = SimpleNamespace(placements=(Shard(0, uneven_shard=True),), tensor_shape=(5, 3))
                model.weight._sharding_spec = layout
                info = ChunkInfo(ChunkStorageMetadata(offsets=(4, 0), sizes=(1, 3)), (5, 3))
                setattr(model.weight, CHUNK_INFO, info)
                callback = self._callback(model, {model.weight: layout})

                saved = prepare_graph_checkpoint_for_save(callback._model_state_dict())

                weight, alias = saved["weight"], saved["weight_alias"]
                self.assertEqual(weight.shape, (1, 3))
                self.assertEqual(alias.shape, (1, 3))
                self.assertEqual(model.weight.shape, (2, 3))
                if device == "cpu":
                    self.assertNotEqual(weight.data_ptr(), alias.data_ptr())
                    torch.testing.assert_close(weight, model.weight[:1])
                    torch.testing.assert_close(alias, weight)
                else:
                    self.assertIs(weight.untyped_storage(), model.weight.untyped_storage())
                    self.assertIs(alias.untyped_storage(), model.weight.untyped_storage())

    def test_optimizer_state_carries_layout_and_chunk_info(self) -> None:
        """Dense momentum tensors are annotated before DCP builds its plan."""
        model = nn.Linear(4, 4)
        parameter = model.weight
        layout = SimpleNamespace(placements=())
        parameter._sharding_spec = layout
        parameter._layout = layout
        parameter._placements = ()
        setattr(parameter, CHUNK_INFO, _chunk_info((4, 4)))
        optimizer = ChainedOptimizer(model, {"adamw": AdamW([parameter], lr=1e-2)})
        parameter.grad = torch.randn(4, 4)
        optimizer.step()
        callback = self._callback(model, {parameter: layout})

        payload = optimizer.state_dict()
        annotate_optimizer_state_dict(callback.trainer, payload)

        momentum = payload["state"]["weight"]["exp_avg"]
        self.assertIs(momentum._sharding_spec, layout)
        self.assertEqual(getattr(momentum, CHUNK_INFO).global_shape, (4, 4))

    def test_replica_state_keeps_its_own_chunks_alongside_dense_state(self) -> None:
        """Matching local shapes must not cause graph annotation to overwrite the Flat projection."""
        model = nn.Linear(4, 3)
        layout = SimpleNamespace(placements=(Shard(0),))
        model.bias._sharding_spec = layout
        chunk = ChunkStorageMetadata((3,), (3,))
        setattr(model.bias, CHUNK_INFO, ChunkInfo(chunk, (6,)))
        callback = self._callback(model, {model.bias: layout})
        flat = torch.ones(3)
        projection = FlatChunkInfo((chunk,), (6,))
        setattr(flat, CHUNK_INFO, projection)
        dense = torch.zeros(3)
        payload = {
            "replica": {"_hp_replica_state": {"version": 1}, "state": {"bias": {"exp_avg": flat}}},
            "dense": {"state": {"bias": {"exp_avg": dense}}},
        }

        annotate_optimizer_state_dict(callback.trainer, payload)

        self.assertIs(getattr(flat, CHUNK_INFO), projection)
        self.assertFalse(hasattr(flat, "_sharding_spec"))
        self.assertIs(getattr(dense, CHUNK_INFO), getattr(model.bias, CHUNK_INFO))
        self.assertIs(dense._sharding_spec, layout)

    def test_flattened_optimizer_state_is_annotated(self) -> None:
        """Flattened ``state.<FQN>.<slot>`` keys resolve without a full scan."""
        model = nn.Linear(4, 4)
        parameter = model.weight
        layout = SimpleNamespace(placements=(), tensor_shape=(4, 4))
        parameter._sharding_spec = layout
        parameter._layout = layout
        parameter._placements = ()
        setattr(parameter, CHUNK_INFO, _chunk_info((4, 4)))
        callback = self._callback(model, {parameter: layout})
        payload = {
            "state.weight.exp_avg": torch.zeros(4, 4),
            "state.weight.exp_avg_sq": torch.zeros(4, 4),
            "state.weight.step": torch.tensor(0.0),
        }

        annotate_optimizer_state_dict(callback.trainer, payload)

        self.assertIs(payload["state.weight.exp_avg"]._sharding_spec, layout)
        self.assertIs(payload["state.weight.exp_avg_sq"]._sharding_spec, layout)
        self.assertFalse(hasattr(payload["state.weight.step"], "_sharding_spec"))

    def test_save_empty_graph_shard_keeps_live_and_restore_storage(self) -> None:
        """A fourth FSDP rank has one physical row and no valid rows for a length-three scale."""
        model = nn.Module()
        model.scale = nn.Parameter(torch.ones(1))
        layout = SimpleNamespace(placements=(Shard(0, uneven_shard=True),), tensor_shape=(3,))
        model.scale._sharding_spec = layout
        info = ChunkInfo(ChunkStorageMetadata(offsets=(3,), sizes=(0,)), (3,))
        setattr(model.scale, CHUNK_INFO, info)
        slots = {"state.scale.exp_avg": torch.ones(1), "state.scale.exp_avg_sq": torch.full((1,), 2.0)}
        trainer = SimpleNamespace(
            model=model,
            mesh=None,
            graph_compiler=_StubCompiler({model.scale: layout}),
            optimizer=SimpleNamespace(state_dict=lambda: slots),
            config=SimpleNamespace(checkpoint=CheckpointingConfig(save_train_state=False)),
        )
        with patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer") as build:
            callback = CheckpointerCallback(trainer)
            with patch("hyper_parallel.trainer.callbacks.checkpoint_callback.get_timers"):
                callback._save_checkpoint(SimpleNamespace(global_step=10, epoch=0))
            saved = build.return_value.save.call_args.args[1]

        planner = StandardSavePlanner()
        planner.configure_planner(saved, use_collectives=False)
        items = planner.build_local_plan().items
        self.assertEqual(len(items), 3)
        for item in items:
            self.assertEqual(item.tensor_data["chunk"], info.chunk)
            self.assertEqual(item.tensor_data["size"], (3,))
            self.assertEqual(planner.get_data(item).shape, (0,))
        self.assertEqual(callback._model_state_dict()["scale"].shape, (1,))
        self.assertEqual(model.scale.item(), 1.0)
        self.assertEqual(slots["state.scale.exp_avg"].item(), 1.0)
        self.assertEqual(slots["state.scale.exp_avg_sq"].item(), 2.0)

    def test_save_preserves_unrelated_shape_errors(self) -> None:
        """The planner still rejects unmarked padding and mismatches outside dim 0."""
        for uneven, sizes in ((False, (1, 3)), (True, (1, 2)), (True, (3, 3))):
            with self.subTest(uneven=uneven, sizes=sizes):
                value = torch.ones(2, 3)
                value._sharding_spec = SimpleNamespace(placements=(Shard(0, uneven_shard=uneven),))
                value.chunk_info = ChunkInfo(ChunkStorageMetadata(offsets=(0, 0), sizes=sizes), (8, 3))
                saved = prepare_graph_checkpoint_for_save({"weight": value})
                planner = StandardSavePlanner()
                planner.configure_planner(saved, use_collectives=False)
                with self.assertRaisesRegex(ValueError, "Local tensor shape differs from chunk"):
                    planner.build_local_plan()

    def test_fp32_master_weights_carry_global_chunk_metadata(self) -> None:
        """Feature: FP32 master weights retain graph checkpoint geometry.

        Description: Serialize nested FQN tensors for a nonzero shard with trailing padding.
        Expectation: DCP sees the global extent and valid rows, not a replicated local master.
        """
        model = nn.Linear(3, 2, bias=False).to(torch.bfloat16)
        parameter = model.weight
        layout = SimpleNamespace(placements=(StridedShard(0, 2),), tensor_shape=(16, 3))
        parameter._sharding_spec = layout
        chunk = ChunkInfo(ChunkStorageMetadata(offsets=(9, 0), sizes=(1, 3)), (10, 3), dim0_padding=(5, 8))
        setattr(parameter, CHUNK_INFO, chunk)
        main = nn.Parameter(torch.detach(parameter).float())
        payload = {"_mixed_precision_optimizer": {"fp32_from_fp16_params": {"weight": main}}}
        callback = self._callback(model, {parameter: layout})

        annotate_optimizer_state_dict(callback.trainer, payload)

        self.assertIs(getattr(main, CHUNK_INFO), chunk)
        self.assertIs(main._sharding_spec, layout)
        self.assertEqual(main.dtype, torch.float32)
        self.assertEqual(tuple(main.shape), (2, 3))

        saved = prepare_graph_checkpoint_for_save(payload)
        shard = saved["_mixed_precision_optimizer"]["fp32_from_fp16_params"]["weight"]
        self.assertIs(getattr(shard, CHUNK_INFO), chunk)
        torch.testing.assert_close(shard, main[:1])
        self.assertIs(payload["_mixed_precision_optimizer"]["fp32_from_fp16_params"]["weight"], main)
        self.assertEqual(main.shape, (2, 3))

    def test_strided_optimizer_state_is_rejected(self) -> None:
        """A strided param with dense state cannot be exported and raises."""
        model = nn.Linear(2, 2, bias=False)
        parameter = model.weight
        layout = SimpleNamespace(placements=(StridedShard(0, 2),), tensor_shape=(4, 2))
        callback = self._callback(model, {parameter: layout})
        payload = {"state.weight.exp_avg": torch.zeros(2, 2)}

        with self.assertRaisesRegex(RuntimeError, "no single rectangular chunk"):
            annotate_optimizer_state_dict(callback.trainer, payload)

    def test_unrelated_strided_param_does_not_block_optimizer_save(self) -> None:
        """A strided param without state must not abort saving other state."""
        model = nn.Linear(4, 4)
        weight, bias = model.weight, model.bias
        strided = SimpleNamespace(placements=(StridedShard(0, 2),), tensor_shape=(8, 4))
        replicated = SimpleNamespace(placements=(), tensor_shape=(4,))
        bias._sharding_spec = replicated
        bias._layout = replicated
        bias._placements = ()
        setattr(bias, CHUNK_INFO, _chunk_info((4,)))
        callback = self._callback(model, {weight: strided, bias: replicated})
        payload = {"state.bias.exp_avg": torch.zeros(4)}

        annotate_optimizer_state_dict(callback.trainer, payload)

        self.assertIs(payload["state.bias.exp_avg"]._sharding_spec, replicated)


class TestCheckpointManagerGraphExport(unittest.TestCase):
    """The manager attaches graph metadata before gathering weights."""

    def test_hybrid_export_removes_padding_inside_each_source_block(self) -> None:
        """Feature: Unpadded mixed-parallel HF export.

        Description: Gather two source blocks, each with internal FSDP padding.
        Expectation: Export contains only their logical rows in global order.
        """
        model = nn.Linear(3, 2, bias=False)
        model.weight._sharding_spec = SimpleNamespace(has_uneven_shard=False)
        model.weight.chunk_info = ChunkInfo(
            chunk=ChunkStorageMetadata(offsets=(0, 0), sizes=(2, 3)),
            global_shape=(10, 3), dim0_padding=(5, 8),
        )
        full = torch.arange(48).reshape(16, 3)
        gathered = SimpleNamespace(full_tensor=lambda: full)
        with patch(
            "hyper_parallel.models._transformers.checkpoint_loader.DTensor.from_local_with_layout",
            return_value=gathered,
        ):
            result = CheckpointManager(model)._gather_full_state_dict(keep_state_dict=True)
        self.assertTrue(torch.equal(result["weight"], torch.cat((full[:5], full[8:13]))))

    def test_compiled_compiler_attaches_before_gather(self) -> None:
        """A compiled compiler annotates live parameters for the gather."""
        model = nn.Linear(4, 4)
        calls = []

        class _Compiler:
            is_compiled = True

            def attach_shard_metadata(self) -> None:
                """Record that the manager asked for metadata."""
                calls.append(True)

        manager = CheckpointManager(model, _Compiler())
        manager._gather_full_state_dict(keep_state_dict=True)

        self.assertEqual(calls, [True])

    def test_uncompiled_compiler_attaches_source_metadata(self) -> None:
        """An uncompiled compiler still describes source-local TP/EP storage."""
        model = nn.Linear(4, 4)
        calls = []

        class _Compiler:
            is_compiled = False

            def attach_shard_metadata(self) -> None:
                """Record an unexpected final-layout request."""
                calls.append("final")

            def attach_source_shard_metadata(self) -> None:
                """Record that the manager asked for pre-compile metadata."""
                calls.append("source")

        manager = CheckpointManager(model, _Compiler())
        manager._gather_full_state_dict(keep_state_dict=True)

        self.assertEqual(calls, ["source"])


if __name__ == "__main__":
    unittest.main()
