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
"""Tests for model initialization after meta-device materialization."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.optim.quantized_parameters import build_quantized_shard_placement
from hyper_parallel.core.activation_memory import CheckpointExcludeWrapper
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models._transformers import model_builder
from hyper_parallel.models.build_options import CompileConfig, FSDP2Config
from hyper_parallel.models.module_build import build_module_context


class _DeferredResetModule(nn.Module):
    """Module whose packed parameters are reset after materialization."""

    def __init__(self) -> None:
        super().__init__()
        self._hp_reset_after_materialization = True
        self.reset_count = 0

    def reset_parameters(self) -> None:
        """Count how many times the builder resets this module."""
        self.reset_count += 1


class _ModelWithNativeInitialization(nn.Module):
    """Model with a native init hook and a wrapped deferred-reset child."""

    def __init__(self, child: nn.Module) -> None:
        super().__init__()
        self.child = CheckpointExcludeWrapper(child, swap=True)

    def initialize_weights(self) -> None:
        """Stand in for the Transformers model-native initialization pass."""


class ModelBuilderInitializationTest(unittest.TestCase):
    """Materialization reset hooks should run on the real module once."""

    def test_partition_factory_follows_configuration_and_weight_owners(self) -> None:
        """Use aligned sharding for enabled policies or installed quantized weights."""
        for enabled, installed in ((False, False), (False, True), (True, False)):
            with self.subTest(enabled=enabled, installed=installed):
                model = nn.Linear(4, 4)
                if installed:
                    model.quantized_parameter_specs = lambda: (("weight", None, "row"),)
                setup = SimpleNamespace(
                    module_replacement_requests=(SimpleNamespace(kwargs={"weight_format": "mxfp8"}),),
                    module_replacements=(SimpleNamespace(static_arguments={"low_precision_dtype_scheme": "mx"}),),
                )
                model._hp_module_build_context = build_module_context(
                    setup, low_precision_config=SimpleNamespace(enabled=enabled),
                )
                with patch(
                    "hyper_parallel.models._transformers.model_builder._apply_fsdp2", return_value=model,
                ) as apply_fsdp:
                    model_builder._apply_fsdp2_with_external(model, object(), None, None)
                kwargs = apply_fsdp.call_args.kwargs
                if enabled or installed:
                    self.assertIs(kwargs["placement_factory"], build_quantized_shard_placement)
                else:
                    self.assertIsNone(kwargs["placement_factory"])

    def test_activation_wrapper_does_not_repeat_deferred_reset(self) -> None:
        """The deferred reset runs once even behind an activation wrapper."""
        child = _DeferredResetModule()
        model = _ModelWithNativeInitialization(child)

        with patch(
            "hyper_parallel.models._transformers.model_builder.get_model_external_state",
            return_value=None,
        ):
            model_builder._initialize_model_weights(model)

        self.assertEqual(child.reset_count, 1)

    def test_meta_shard_initialization_follows_graph_compiler_selection(self) -> None:
        """Only an eligible graph build plans FSDP shards before materialization."""
        cases = (
            (CompileConfig(), 2, False, False),
            (CompileConfig(enabled=True, use_joint_graph=False), 2, False, True),
            (CompileConfig(enabled=True, use_joint_graph=True), 1, False, False),
            (CompileConfig(enabled=True, use_joint_graph=True), 2, True, False),
        )
        for config, degree, should_shard, should_compile in cases:
            with self.subTest(config=config, degree=degree):
                model = nn.Linear(2, 2, device="meta")
                mesh = MeshContext(dp_shard_size=degree)
                setup = DistributedSetup(mesh_context=mesh, strategy_config=FSDP2Config(dp_shard_size=degree))

                def check_meta(module, _manager, _source_layouts):  # pylint: disable=invalid-name
                    self.assertTrue(module.weight.is_meta)

                with (
                    patch("hyper_parallel.compile.graph_shard_init.shard_meta_parameters",
                          side_effect=check_meta) as shard,
                    patch.object(model_builder, "apply_compile", return_value=model) as compile_layer,
                ):
                    result = model_builder.apply_model_infrastructure(
                        model, mesh=mesh, distributed_setup=setup, compile_config=config,
                        is_meta_device=True, device=torch.device("cpu"),
                    )

                self.assertIs(result, model)
                self.assertFalse(model.weight.is_meta)
                self.assertEqual(shard.call_count, int(should_shard))
                self.assertEqual(compile_layer.call_count, int(should_compile))


if __name__ == "__main__":
    unittest.main()
