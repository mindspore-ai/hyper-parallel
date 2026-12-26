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
"""Trainer YAML to source-ID-keyed FSDP precision policies, without distributed setup."""

import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.multiprocessing.reductions import StorageWeakRef

from hyper_parallel.components.optim.quantized_parameters import build_quantized_shard_placement
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.placement_types import RaggedShard, Replicate
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models._transformers.model_builder import _refresh_hsdp_precision_state
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.trainer.config.parser import parse_training_args


class TestQuantizedShardPlacement(unittest.TestCase):
    """Translate scale alignment without retaining floating parameter storage."""

    @staticmethod
    def _model(rows: int) -> nn.Module:
        """Declare a matrix recipe without invoking the NPU quantizer."""
        model = nn.Linear(128, rows)
        quantizer = MXFP8Quantizer()
        model.quantized_parameter_specs = lambda: (("weight", quantizer, "row"),)
        return model

    def test_aligned_partitions_and_default_parameters(self) -> None:
        """Keep scale tiles intact and leave ordinary parameters on the default path."""
        for rows, sizes in ((1600, (448, 448, 448, 256)), (640, (128, 128, 128, 128, 128, 0)),
                            (64, (64, 0, 0, 0))):
            with self.subTest(rows=rows):
                model = self._model(rows)
                placement_fn = build_quantized_shard_placement(model, len(sizes))
                placement = placement_fn(model.weight)
                self.assertEqual(placement, RaggedShard((rows, 128), len(sizes), block_size=64))
                self.assertEqual(tuple(placement.local_shape(rank)[0] for rank in range(len(sizes))), sizes)
                self.assertIsNone(placement_fn(model.bias))

    def test_matrix_alignment_is_checked_before_sharding(self) -> None:
        """Reject incomplete tiles only when FSDP splits the matrix axis."""
        model = self._model(1630)
        with self.assertRaisesRegex(ValueError, "1630 must be divisible by 64"):
            build_quantized_shard_placement(model, 4)
        self.assertIsNone(build_quantized_shard_placement(model, 1)(model.weight))
        model.weight = nn.Parameter(model.weight.new_empty(3, 96, 128))
        self.assertIsNone(build_quantized_shard_placement(model, 4)(model.weight))

    def test_callback_does_not_retain_full_weights(self) -> None:
        """Keep recompute metadata across replacement without retaining full weights."""
        for world_size in (1, 2):
            for recompute in (False, True, None):
                with self.subTest(world_size=world_size, recompute=recompute):
                    model = self._model(320)
                    if recompute is not None:
                        model.weight.fsdp_full_recompute = recompute
                    weight_ref = weakref.ref(model.weight)
                    placement_fn = build_quantized_shard_placement(model, world_size)
                    if world_size == 2:
                        self.assertEqual(placement_fn(model.weight).local_shape(1), (128, 128))
                    model.weight = nn.Parameter(torch.empty(128, 128))
                    build_quantized_shard_placement(model, world_size)
                    self.assertIs(model.__dict__["_quantized_recompute_flags"]["weight"], recompute)
                    gc.collect()
                    self.assertIsNone(weight_ref())


class _DecoderModel(nn.Module):
    """Two discoverable decoder units plus root-owned parameters."""

    def __init__(self) -> None:
        """Build units discoverable by the manager's transformer-block policy."""
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
        self.head = nn.Linear(4, 4)


class TestFSDPCustomPrecisionConfig(unittest.TestCase):
    """Test config validation and the actual nested wrapping path."""

    def setUp(self) -> None:
        """Isolate mesh metadata between tests."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)

    def test_explicit_units_preserve_order_and_leave_dense_parameters_with_root(self) -> None:
        """Use flat execution order for prefetch and keep nominated parameters out of child units."""
        model = _DecoderModel()
        config = FSDP2Config(
            wrapper_fqns=["layers.1", "layers.0", "head"],
            root_param_fqns=["layers.0.bias"],
            root_backward_prefetch_fqns=["head", "layers.0"],
        )
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp_shard",),
                                rank_list=(0, 1), init_backend=False)
        manager = FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh))
        for module in (model, *model.layers, model.head):
            module.set_modules_to_forward_prefetch = unittest.mock.Mock()
            module.set_modules_to_backward_prefetch = unittest.mock.Mock()

        with patch("hyper_parallel.distributed._builder.fsdp_adapter.fully_shard") as wrap:
            manager.parallelize(model)

        self.assertEqual([call.args[0] for call in wrap.call_args_list],
                         [model.layers[1], model.layers[0], model.head, model])
        for call in wrap.call_args_list[:-1]:
            self.assertEqual(call.kwargs["ignored_params"], {model.layers[0].bias})
        self.assertIsNone(wrap.call_args_list[-1].kwargs["ignored_params"])
        model.layers[1].set_modules_to_forward_prefetch.assert_called_once_with([model.layers[0]])
        model.head.set_modules_to_backward_prefetch.assert_called_once_with([model.layers[0]])
        model.set_modules_to_backward_prefetch.assert_called_once_with([model.head, model.layers[0]])

    def test_invalid_explicit_units_fail_before_mutating_model(self) -> None:
        """Reject nested, tied and missing units and invalid root prefetch targets."""
        model = _DecoderModel()
        model.head.register_parameter("shared", model.layers[0].weight)

        for config, reason in (
            (FSDP2Config(wrapper_fqns=["layers.1", "layers"]), "nested module"),
            (FSDP2Config(wrapper_fqns=["layers.0"]), "shares parameters"),
            (FSDP2Config(wrapper_fqns=["missing"]), "matched no child module"),
            (FSDP2Config(wrapper_fqns=["layers.1"], root_backward_prefetch_fqns=["head"]),
             "Unknown root backward prefetch"),
        ):
            with self.subTest(config=config):
                manager = FSDP2Manager(config, MeshContext())
                with (
                    patch("hyper_parallel.distributed._builder.fsdp_adapter.fully_shard") as wrap,
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    manager.parallelize(model)
                wrap.assert_not_called()

    def test_selective_fusion_preserves_units_and_resolves_zero_copy_per_unit(self):
        """Feature: Selective FSDP communication fusion.

        Description: Build an FSDP tree with global and selective fusion settings.
        Expectation: Each owner keeps its wrapping boundary and resolves its own zero-copy policy.
        """
        for global_fusion, zero_copy in ((False, None), (False, False), (False, True), (True, None)):
            with self.subTest(global_fusion=global_fusion, zero_copy=zero_copy):
                model = _DecoderModel()
                config = FSDP2Config(
                    comm_fusion=global_fusion, comm_fusion_modules=["root", "fqn:layers.0"],
                    comm_fusion_zero_copy=zero_copy, reduce_comm_interval=0,
                )
                with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                        patch.object(DeviceMesh, "get_group", return_value=None), \
                        patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh",
                              return_value=torch.device("cpu")):
                    mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
                    FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh)).parallelize(model)
                self.assertEqual(model.hsdp_scheduler.scheduler_ctx.reduce_interval, 0)
                units = (model, model.layers[0], model.layers[1])
                for unit, enabled in zip(units, (True, True, global_fusion)):
                    policy = unit.hsdp_scheduler.comm_fusion_policy
                    self.assertEqual(policy.enable_comm_fusion, enabled)
                    self.assertEqual(policy.comm_fusion_zero_copy, enabled if zero_copy is None else zero_copy)

    def test_vit_plan_fuses_only_vision_and_explicit_selections(self):
        """Feature: ViT communication fusion in multimodal FSDP plans.

        Description: Wrap a mixed vision, audio and text tree with global fusion disabled.
        Expectation: All ViT units fuse, and the recipe may add a text unit independently.
        """
        for selectors in ([], ["fqn:layers.0"]):
            with self.subTest(selectors=selectors):
                model = _DecoderModel()
                model.config = SimpleNamespace(model_type="qwen3_omni_moe")
                model.visual = nn.Module()
                model.visual.patch_embed = nn.Linear(4, 4)
                model.visual.blocks = nn.ModuleList([checkpoint_wrapper(nn.Linear(4, 4)), nn.Linear(4, 4)])
                model.visual.merger = nn.Linear(4, 4)
                model.audio_tower = nn.Module()
                model.audio_tower.layers = nn.ModuleList([nn.Linear(4, 4)])
                config = FSDP2Config(comm_fusion=False, comm_fusion_modules=selectors)
                with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                        patch.object(DeviceMesh, "get_group", return_value=None), \
                        patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh",
                              return_value=torch.device("cpu")):
                    mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
                    FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh)).parallelize(model)
                for unit in (model.visual.patch_embed, *model.visual.blocks, model.visual.merger):
                    self.assertTrue(unit.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
                for unit in (model, model.audio_tower.layers[0], model.layers[1]):
                    self.assertFalse(unit.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
                self.assertEqual(model.layers[0].hsdp_scheduler.comm_fusion_policy.enable_comm_fusion, bool(selectors))

    def test_class_selector_matches_checkpointed_inner_class(self):
        """Feature: Selective FSDP communication fusion.

        Description: Resolve an exact class selector against a checkpoint wrapper.
        Expectation: The selected wrapper uses the fusion policy of the matched inner class.
        """
        model = _DecoderModel()
        wrapper = checkpoint_wrapper(model.layers[0])
        model.layers[0] = wrapper
        config = FSDP2Config(comm_fusion_modules=["Linear"])
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh",
                      return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
            FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh)).parallelize(model)
        self.assertIs(model.layers[0], wrapper)
        self.assertTrue(wrapper.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertTrue(model.layers[1].hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)
        self.assertFalse(model.hsdp_scheduler.comm_fusion_policy.enable_comm_fusion)

    def test_unmatched_fusion_selector_fails_before_wrapping(self):
        """Feature: Selective FSDP communication fusion.

        Description: Build with a selector that matches none of the existing wrapping units.
        Expectation: The builder raises an error before applying any wrapper.
        """
        model = _DecoderModel()
        config = FSDP2Config(comm_fusion=True, comm_fusion_modules=["Attention"])
        with self.assertRaisesRegex(ValueError, "Attention.*fqn:layers.0"):
            FSDP2Manager(config, MeshContext()).parallelize(model)
        self.assertIs(type(model), _DecoderModel)
        self.assertIs(type(model.layers[0]), nn.Linear)
        self.assertFalse(any(getattr(param, "_hsdp_param_initialized", False) for param in model.parameters()))

    def test_graph_unit_bindings_follow_actual_inner_parameter_claims(self):
        """Dry unit binding excludes inner/ignored identities without installing hooks."""
        model = _DecoderModel()
        model.layers[0].experts = nn.Linear(4, 4, bias=False)
        model.head.register_parameter("shared", model.layers[0].experts.weight)
        dense = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp_shard", "tp"),
                                 rank_list=(0, 1, 2, 3), init_backend=False)
        expert = init_device_mesh("cpu", (2, 2), mesh_dim_names=("edp_shard", "ep"),
                                  rank_list=(0, 1, 2, 3), init_backend=False)
        context = MeshContext(fsdp_non_moe_mesh=dense, fsdp_moe_mesh=expert, tp_size=2)
        source = {"layers.0.experts.weight": ((Replicate(),), expert["ep"]),
                  "head.shared": ((Replicate(),), expert["ep"])}
        manager = FSDP2Manager(FSDP2Config(), context)
        ignored = {model.layers[1].bias}
        bindings = manager.parameter_mesh_bindings(model, source, ignored)
        self.assertEqual(bindings[model.layers[0].experts.weight].mesh_dim_names, ("edp_shard",))
        self.assertEqual(bindings[model.head.weight].mesh_dim_names, ("fsdp_shard",))
        self.assertNotIn(model.layers[1].bias, bindings)
        self.assertEqual(len(bindings), len(list(model.parameters())) - 1)
        self.assertTrue(all(not getattr(param, "_hsdp_param_initialized", False) for param in model.parameters()))

    def test_preinitialized_parameters_are_absent_from_graph_bindings(self):
        """An already managed nested parameter is not claimed a second time."""
        model = _DecoderModel()
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp_shard",),
                                rank_list=(0, 1), init_backend=False)
        model.layers[0].weight._hsdp_param_initialized = True
        manager = FSDP2Manager(FSDP2Config(), MeshContext(fsdp_non_moe_mesh=mesh))
        bindings = manager.parameter_mesh_bindings(model, None)
        self.assertNotIn(model.layers[0].weight, bindings)
        self.assertIn(model.layers[0].bias, bindings)

    def test_trainer_yaml_preserves_custom_params(self) -> None:
        """Feature: Trainer custom precision YAML.
        Description: Parse fsdp_config.mix_precision.custom_params and build the core policy.
        Expectation: Serialization preserves the subtree and names resolve to Parameter IDs and Torch dtypes.
        """
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "train.yaml"
            config_path.write_text(
                """model:
  _target_: torch.nn.Linear
  in_features: 4
  out_features: 4
optimizer:
  _target_: torch.optim.SGD
  lr: 0.01
fsdp_config:
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    custom_params:
      weight:
        param_dtype: float32
        reduce_dtype: null
      bias:
        reduce_dtype: float16
""",
                encoding="utf-8",
            )

            config = parse_training_args([str(config_path)])

        self.assertEqual(config.fsdp_config.mix_precision.custom_params, {
            "weight": {"param_dtype": "float32", "reduce_dtype": None},
            "bias": {"reduce_dtype": "float16"},
        })
        self.assertEqual(config.to_dict()["fsdp_config"]["mix_precision"]["custom_params"],
                         config.fsdp_config.mix_precision.custom_params)
        model = nn.Linear(4, 4)
        manager = FSDP2Manager(config.fsdp_config, MeshContext())
        custom_params = manager._resolve_custom_params(dict(model.named_parameters()))  # pylint: disable=protected-access
        policy = manager._build_mixed_precision_policy(custom_params)  # pylint: disable=protected-access
        self.assertEqual(policy.custom_params[id(model.weight)], {"param_dtype": torch.float32, "reduce_dtype": None})
        self.assertEqual(policy.custom_params[id(model.bias)], {"reduce_dtype": torch.float16})

    def test_global_policy_build_does_not_need_a_model(self) -> None:
        """Feature: Model-independent precision construction.
        Description: Build a configured global precision policy without supplying a model or parameter mapping.
        Expectation: All configured dtypes and casting flags are preserved.
        """
        manager = FSDP2Manager(FSDP2Config(mix_precision=FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16", reduce_dtype="float32", output_dtype="float16", cast_forward_inputs=False,
        )), MeshContext())

        policy = manager._build_mixed_precision_policy()  # pylint: disable=protected-access

        self.assertEqual(policy.param_dtype, torch.bfloat16)
        self.assertEqual(policy.reduce_dtype, torch.float32)
        self.assertEqual(policy.output_dtype, torch.float16)
        self.assertFalse(policy.cast_forward_inputs)
        self.assertIsNone(policy.custom_params)

    def test_nested_units_capture_overrides_before_parameter_replacement(self) -> None:
        """Feature: Nested FSDP precision policy.
        Description: Wrap two child units and the root, then refresh precision through the model builder.
        Expectation: Units share one policy, release originals, and retain overrides through dtype refresh.
        """
        model = _DecoderModel()
        parameter_refs = [weakref.ref(model.layers[0].weight), weakref.ref(model.head.weight)]
        storage_refs = [StorageWeakRef(parameter.untyped_storage())
                        for parameter in (model.layers[0].weight, model.head.weight)]
        config = FSDP2Config(mix_precision=FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16",
            reduce_dtype="bfloat16",
            custom_params={
                "layers.0.weight": {"param_dtype": "float32", "reduce_dtype": "float32"},
                "head.weight": {"param_dtype": "float32", "reduce_dtype": "float32"},
            },
        ))
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
            manager = FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh), fp32_main_params=True)

            manager.parallelize(model)

        _refresh_hsdp_precision_state(model)
        root_state = model.hsdp_scheduler.hsdp_state
        for module in (model.layers[0], model.layers[1], model):
            state = module.hsdp_scheduler.hsdp_state
            state._init_mp_dtypes()  # pylint: disable=protected-access
            self.assertIs(state.mp_policy, root_state.mp_policy)
            self.assertTrue(state.mp_policy.apply_grad_on_fp32_main_grad)
            for hsdp_param in state.hsdp_params:
                self.assertTrue(hsdp_param.apply_grad_on_fp32_main_grad)
                self.assertFalse(hasattr(hsdp_param, "mp_policy"))
            expected_dtype = torch.bfloat16 if module is model.layers[1] else torch.float32
            self.assertEqual(state.hsdp_params[0].all_gather_inputs[0].dtype, expected_dtype)
            self.assertEqual(state.hsdp_params[0].reduce_comm_dtype(torch.ones(4, dtype=expected_dtype)), expected_dtype)
        self.assertTrue(all(parameter_ref() is None for parameter_ref in parameter_refs))
        self.assertTrue(all(storage_ref.expired() for storage_ref in storage_refs))
        self.assertEqual(len(root_state.mp_policy.custom_params), 2)

    def test_quantized_partition_callback_reaches_child_and_root(self) -> None:
        """Use quantizer-selected lengths without retaining the original full parameters."""
        model = _DecoderModel()
        model.layers = nn.ModuleList([nn.Linear(128, 320)])
        model.head = nn.Linear(128, 320)
        quantizer = MXFP8Quantizer()
        for module in (model.layers[0], model.head):
            module.quantized_parameter_specs = lambda: (("weight", quantizer, "row"),)
        parameter_refs = [weakref.ref(model.layers[0].weight), weakref.ref(model.head.weight)]
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
            manager = FSDP2Manager(FSDP2Config(), MeshContext(fsdp_non_moe_mesh=mesh))
            manager.parallelize(model, placement_factory=build_quantized_shard_placement)
            ordinary = _DecoderModel()
            ordinary.quantized_parameter_specs = Mock(side_effect=AssertionError("No factory configured"))
            manager.parallelize(ordinary)
            ordinary.quantized_parameter_specs.assert_not_called()
            for module in (ordinary.layers[0], ordinary.layers[1], ordinary):
                state = module.hsdp_scheduler.hsdp_state
                self.assertTrue(all(not isinstance(param.hsdp_placement, RaggedShard) for param in state.hsdp_params))
        for module in (model.layers[0], model):
            state = module.hsdp_scheduler.hsdp_state
            weight = next(param for param in state.hsdp_params if param._orig_size == (320, 128))
            self.assertEqual(weight.hsdp_placement.local_shape(1), (128, 128))
            self.assertEqual(weight.sharded_size, (192, 128))
        self.assertTrue(all(reference() is None for reference in parameter_refs))

    def test_reusing_manager_rebuilds_policy_for_each_model(self) -> None:
        """Feature: Shared precision policy lifetime.
        Description: Wrap two models with one manager, changing global precision between builds.
        Expectation: Each model shares its own policy and resolves overrides using its own original parameters.
        """
        config = FSDP2Config(mix_precision=FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16", custom_params={"*.weight": {"param_dtype": "float32"}},
        ))
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("fsdp_shard",), _init_backend=False)
            manager = FSDP2Manager(config, MeshContext(fsdp_non_moe_mesh=mesh))
            models = [_DecoderModel(), _DecoderModel()]
            for model, dtype in zip(models, ("bfloat16", "float16")):
                config.mix_precision.param_dtype = dtype
                manager.parallelize(model)

        policies = [model.hsdp_scheduler.hsdp_state.mp_policy for model in models]
        self.assertIsNot(policies[0], policies[1])
        self.assertEqual([policy.param_dtype for policy in policies], [torch.bfloat16, torch.float16])
        for model, dtype in zip(models, (torch.bfloat16, torch.float16)):
            for module in (model.layers[0], model.layers[1], model):
                state = module.hsdp_scheduler.hsdp_state
                state._init_mp_dtypes()  # pylint: disable=protected-access
                self.assertIs(state.mp_policy, model.hsdp_scheduler.hsdp_state.mp_policy)
                weight, bias = state.hsdp_params
                self.assertEqual(weight.all_gather_inputs[0].dtype, torch.float32)
                self.assertEqual(bias.all_gather_inputs[0].dtype, dtype)

    def test_unknown_parameter_fails_before_wrapping(self) -> None:
        """Feature: Parameter name validation.
        Description: Configure an override for a nonexistent parameter name.
        Expectation: The manager raises ValueError before replacing any parameter.
        """
        model = _DecoderModel()
        weight = model.layers[0].weight
        config = FSDP2Config(mix_precision=FSDP2MixedPrecisionConfig(
            custom_params={"layers.9.weight": {"param_dtype": "float32"}},
        ))
        manager = FSDP2Manager(config, MeshContext())

        with self.assertRaisesRegex(ValueError, "matches no parameter: layers.9.weight"):
            manager.parallelize(model)

        self.assertIs(model.layers[0].weight, weight)

    def test_expert_units_share_the_resolved_precision_policy(self) -> None:
        """Feature: Expert FSDP precision overrides.
        Description: Wrap dense and expert units on their respective meshes with an expert override.
        Expectation: Expert units reuse the shared policy and retain the FP32 override.
        """
        model = _DecoderModel()
        model.layers[0].mlp = nn.Module()
        model.layers[0].mlp.experts = nn.ModuleList([nn.Linear(4, 4)])
        config = FSDP2Config(mix_precision=FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16",
            reduce_dtype="bfloat16",
            custom_params={
                "layers.0.mlp.experts.0.weight": {"param_dtype": "float32", "reduce_dtype": "float32"},
            },
        ))
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0), \
                patch.object(DeviceMesh, "get_group", return_value=None), \
                patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
            ranks = torch.arange(4).reshape(2, 2)
            dense_mesh = DeviceMesh("cpu", ranks, mesh_dim_names=("fsdp_shard", "tp"), _init_backend=False)
            expert_mesh = DeviceMesh("cpu", ranks, mesh_dim_names=("edp_shard", "ep"), _init_backend=False)
            source_info = {
                parameter_fqn: ((Replicate(),), expert_mesh["ep"] if ".experts." in parameter_fqn else dense_mesh["tp"])
                for parameter_fqn, _ in model.named_parameters()
            }
            manager = FSDP2Manager(config, MeshContext(
                fsdp_non_moe_mesh=dense_mesh,
                fsdp_moe_mesh=expert_mesh,
            ))

            manager.parallelize(model, source_info)

        expert_state = model.layers[0].mlp.experts.hsdp_scheduler.hsdp_state
        expert_state._init_mp_dtypes()  # pylint: disable=protected-access
        self.assertIs(expert_state.mp_policy, model.hsdp_scheduler.hsdp_state.mp_policy)
        self.assertEqual(expert_state.hsdp_params[0].all_gather_inputs[0].dtype, torch.float32)
        self.assertEqual(expert_state.hsdp_params[0].reduce_comm_dtype(torch.ones(4)), torch.float32)

    def test_tied_parameter_aliases_resolve_one_identity(self) -> None:
        """Feature: Shared parameter configuration.
        Description: Resolve equal and conflicting overrides under aliases of one Parameter.
        Expectation: Equal overrides coalesce; conflicts raise ValueError rather than depending on entry order.
        """
        model = nn.Linear(4, 4)
        model.register_parameter("tied_weight", model.weight)
        precision = FSDP2MixedPrecisionConfig(custom_params={
            "weight": {"param_dtype": "float32"},
            "tied_weight": {"param_dtype": "float32"},
        })
        manager = FSDP2Manager(FSDP2Config(mix_precision=precision), MeshContext())

        parameters_by_fqn = dict(model.named_parameters(remove_duplicate=False))
        custom_params = manager._resolve_custom_params(parameters_by_fqn)  # pylint: disable=protected-access
        policy = manager._build_mixed_precision_policy(custom_params)  # pylint: disable=protected-access

        self.assertEqual(len(policy.custom_params), 1)
        self.assertEqual(policy.custom_params[id(model.weight)], {"param_dtype": torch.float32})
        precision.custom_params["tied_weight"] = {"param_dtype": "float16"}
        with self.assertRaisesRegex(ValueError, "conflicting overrides for tied_weight"):
            manager._resolve_custom_params(parameters_by_fqn)  # pylint: disable=protected-access

    def test_patterns_select_parameters_by_name(self) -> None:
        """Feature: Pattern keys in custom precision overrides.
        Description: Resolve wildcard and exact names, equal and conflicting overlaps, and unmatched patterns.
        Expectation: Matching parameters receive overrides; conflicts and unmatched patterns raise ValueError.
        """
        model = _DecoderModel()
        precision = FSDP2MixedPrecisionConfig(custom_params={
            "layers.*.weight": {"param_dtype": "float32"},
            "layers.1.weight": {"param_dtype": "float32"},
            "head.bias": {"reduce_dtype": "float32"},
        })
        manager = FSDP2Manager(FSDP2Config(mix_precision=precision), MeshContext())

        parameters_by_fqn = dict(model.named_parameters(remove_duplicate=False))
        custom_params = manager._resolve_custom_params(parameters_by_fqn)  # pylint: disable=protected-access
        policy = manager._build_mixed_precision_policy(custom_params)  # pylint: disable=protected-access

        overridden = {name: policy.custom_params[id(parameter)] for name, parameter in model.named_parameters()
                      if id(parameter) in policy.custom_params}
        self.assertEqual(overridden, {
            "layers.0.weight": {"param_dtype": torch.float32},
            "layers.1.weight": {"param_dtype": torch.float32},
            "head.bias": {"reduce_dtype": torch.float32},
        })
        precision.custom_params["layers.1.weight"] = {"param_dtype": "float16"}
        with self.assertRaisesRegex(ValueError, "conflicting overrides for layers.1.weight"):
            manager._resolve_custom_params(parameters_by_fqn)  # pylint: disable=protected-access
        precision.custom_params = {"*.gate.weight": {"param_dtype": "float32"}}
        with self.assertRaisesRegex(ValueError, r"matches no parameter: \*\.gate\.weight"):
            manager._resolve_custom_params(parameters_by_fqn)  # pylint: disable=protected-access

    def test_invalid_yaml_overrides_are_rejected(self) -> None:
        """Feature: YAML precision validation.
        Description: Supply invalid parameter names, override shapes, fields, and dtype strings.
        Expectation: Configuration construction rejects malformed overrides before model wrapping.
        """
        for custom_params in (
            None,
            [],
            {1: {"param_dtype": "float32"}},
            {"": {"param_dtype": "float32"}},
            {"weight": ["float32", "float32"]},
            {"weight": {"output_dtype": "float32"}},
            {"weight": {"param_dtype": "float64"}},
        ):
            with self.subTest(custom_params=custom_params), self.assertRaisesRegex(ValueError, "custom_params"):
                FSDP2MixedPrecisionConfig(custom_params=custom_params)
