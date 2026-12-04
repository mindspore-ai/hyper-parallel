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
"""CPU checks of explicit VeOmni construction bindings and prefetch."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.integration.veomni.adapter import (
    _ViTFusionPolicy,
    _build_construction_bindings,
    _build_forward_method_binding,
    _build_lora_state_binding,
    _build_parallelize_binding,
    _build_sharding_binding,
    _build_weight_export_binding,
    _configure_block_prefetch,
)


class TestConstructionBindings(unittest.TestCase):
    """Check copy-in-place restoration without importing optional VeOmni."""

    def setUp(self) -> None:
        """Provide the optional LoRA surface without importing VeOmni."""
        self.lora = SimpleNamespace(get_lora_state_dict=MagicMock())
        self.conversion = SimpleNamespace(export_weights=MagicMock())
        self.embedding = SimpleNamespace(register_fsdp_forward_method=MagicMock())

    def test_hyper_extra_forward_uses_scheduler_hooks(self) -> None:
        """Feature: Hyper tied embedding projection.

        Description: Invoke a registered extra forward with transformed arguments.
        Expectation: Scheduler pre/post hooks surround the original method.
        """
        for keep_output in (False, True):
            with self.subTest(keep_output=keep_output):
                model = MagicMock(spec=HSDPModule)
                value, output, transformed = object(), object(), object()
                method = MagicMock(return_value=output)
                model.project = method
                scheduler = SimpleNamespace(
                    _forward_pre_hook=MagicMock(return_value=((transformed,), {"flag": True})),
                    _forward_hook=MagicMock(return_value=None if keep_output else transformed),
                )
                model.hsdp_scheduler = scheduler
                with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.embedding):
                    _, register = _build_forward_method_binding()
                register(model, "project")
                self.assertIs(model.project(value), output if keep_output else transformed)
                scheduler._forward_pre_hook.assert_called_once_with(model, (value,), {})
                method.assert_called_once_with(transformed, flag=True)
                scheduler._forward_hook.assert_called_once_with(model, (transformed,), output)
                self.embedding.register_fsdp_forward_method.assert_not_called()

    def test_native_extra_forward_registration_is_unchanged(self) -> None:
        """Feature: Native forward registration isolation.

        Description: Register an entry on a plain module with Hyper bindings loaded.
        Expectation: Delegate unchanged to the native registration API.
        """
        model = torch.nn.Linear(2, 2)
        with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.embedding):
            _, register = _build_forward_method_binding()
        register(model, "forward")
        self.embedding.register_fsdp_forward_method.assert_called_once_with(model, "forward")

    def test_hyper_weight_export_keeps_native_gathering(self) -> None:
        """Feature: Hyper converter weight export.

        Description: Pass checkpoint views to the native export iterator.
        Expectation: The original helper sees checkpoint tensors, not live parameters.
        """
        model = torch.nn.Linear(2, 2)
        state = {"weight": torch.ones(2, 2)}
        self.conversion.export_weights.side_effect = lambda view: iter(view.state_dict().items())
        with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.conversion):
            _, export = _build_weight_export_binding()
        with (
            patch("hyper_parallel.integration.veomni.adapter.uses_hyper", return_value=True),
            patch("hyper_parallel.integration.veomni.adapter.get_model_state_dict", return_value=state) as convert,
        ):
            actual = dict(export(model))
        self.assertEqual(set(actual), {"weight"})
        self.assertIs(actual["weight"], state["weight"])
        convert.assert_called_once_with(model)

    def test_native_weight_export_is_unchanged(self) -> None:
        """Feature: Native converter isolation.

        Description: Export a native model with Hyper bindings installed.
        Expectation: Pass the original model and return its iterator unchanged.
        """
        model = torch.nn.Linear(2, 2)
        expected = iter(model.state_dict().items())
        self.conversion.export_weights.return_value = expected
        with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.conversion):
            _, export = _build_weight_export_binding()
        with patch("hyper_parallel.integration.veomni.adapter.get_model_state_dict") as convert:
            self.assertIs(export(model), expected)
        self.conversion.export_weights.assert_called_once_with(model)
        convert.assert_not_called()

    def test_lora_hyper_state_uses_checkpoint_views(self) -> None:
        """Feature: Hyper LoRA adapter export.

        Description: Extract a named adapter and selected bias through checkpoint views.
        Expectation: Keys follow native policy; values use checkpoint tensors only.
        """
        model = torch.nn.Linear(2, 2)
        config = object()
        key = "base_model.model.linear.lora_A.weight"
        bias = "base_model.model.linear.base_layer.bias"
        self.lora.get_lora_state_dict.return_value = {key: object(), bias: object()}
        self.lora.strip_adapter_name = lambda name, adapter: name.replace(f".{adapter}.", ".", 1)
        state = {
            "base_model.model.linear.lora_A.custom.weight": torch.ones(2, 2),
            bias: torch.ones(2),
            "base_model.model.linear.base_layer.weight": torch.zeros(2, 2),
        }
        with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.lora):
            _, extract = _build_lora_state_binding()
        with (
            patch("hyper_parallel.integration.veomni.adapter.uses_hyper", return_value=True),
            patch("hyper_parallel.integration.veomni.adapter.get_model_state_dict", return_value=state) as convert,
        ):
            actual = extract(model, adapter_name="custom", config=config)
        self.assertEqual(set(actual), {key, bias})
        self.assertIs(actual[key], state["base_model.model.linear.lora_A.custom.weight"])
        self.assertIs(actual[bias], state[bias])
        self.lora.get_lora_state_dict.assert_called_once_with(model, adapter_name="custom", config=config)
        convert.assert_called_once_with(model)

    def test_lora_native_state_is_unchanged(self) -> None:
        """Feature: Native LoRA isolation.

        Description: Extract a native adapter while Hyper bindings are installed.
        Expectation: Return the native state unchanged without Hyper conversion.
        """
        model = torch.nn.Linear(2, 2)
        selected = {"lora_A.weight": model.weight}
        self.lora.get_lora_state_dict.return_value = selected
        with patch("hyper_parallel.integration.veomni.adapter.import_module", return_value=self.lora):
            _, extract = _build_lora_state_binding()
        with patch("hyper_parallel.integration.veomni.adapter.get_model_state_dict") as convert:
            self.assertIs(extract(model), selected)
        convert.assert_not_called()

    def test_vit_fusion_override_preserves_language_and_root_settings(self):
        """Explicit visual overrides include patch/merger leftovers, not LLM weights."""
        for global_fusion in (False, True):
            for vit_fusion in (None, False, True):
                with self.subTest(global_fusion=global_fusion, vit_fusion=vit_fusion):
                    self._check_vit_fusion(global_fusion, vit_fusion)

    def _check_vit_fusion(self, global_fusion, vit_fusion):
        """Exercise both bindings in the same bottom-up order as VeOmni."""
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        visual = torch.nn.Module()
        visual.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        visual.patch_embed = torch.nn.Linear(2, 2)
        visual.merger = torch.nn.Linear(2, 2)
        model.model.visual = visual
        model.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        model.lm_head = torch.nn.Linear(2, 2)
        calls = []

        class ShardedModule:
            """Stand in for the native HSDP mixin without distributed setup."""

        def native_shard(module, **kwargs):
            calls.append((module, kwargs))
            module.__class__ = type("Sharded", (ShardedModule, module.__class__), {})
            module.set_reshard_after_backward = MagicMock()
            module.set_reduce_comm_interval = MagicMock()
            module.set_modules_to_forward_prefetch = MagicMock()
            module.set_modules_to_backward_prefetch = MagicMock()
            return module

        def native_build(model, **kwargs):
            del kwargs
            for block in (visual.blocks[0], model.model.layers[0]):
                parallel.fully_shard(block, reshard_after_forward=True)
                vars(block)["_fsdp_modules"] = [block]
            parallel.fully_shard(model)
            return model

        config = SimpleNamespace(
            forward_prefetch=False,
            reshard_after_forward=True,
            reshard_after_backward=True,
            hyper_parallel=SimpleNamespace(
                comm_fusion=global_fusion,
                comm_fusion_vit=vit_fusion,
                forward_prefetch_depth=2,
                backward_prefetch_depth=1,
                reduce_comm_interval=1,
            ),
        )
        policy = _ViTFusionPolicy(config) if vit_fusion is not None else None
        parallel = SimpleNamespace(
            fully_shard=MagicMock(),
            parallelize_model_fsdp2=native_build,
            sort_fqn_by_submodule_first=lambda names: names,
        )
        _, parallel.fully_shard = _build_sharding_binding(
            parallel, config.hyper_parallel, policy
        )
        _, build = _build_parallelize_binding(parallel, config, policy)
        resolver = MagicMock(return_value=visual)
        with (
            patch(
                "hyper_parallel.integration.veomni.adapter.HSDPModule", ShardedModule
            ),
            patch(
                "hyper_parallel.integration.veomni.adapter.fully_shard",
                side_effect=native_shard,
            ),
            patch(
                "hyper_parallel.integration.veomni.adapter.import_module",
                return_value=SimpleNamespace(_get_vlm_visual_module=resolver),
            ),
        ):
            self.assertIs(build(model), model)
        visual_units = {visual, visual.blocks[0]}
        for module, kwargs in calls:
            module.set_reduce_comm_interval.assert_called_once_with(1)
            expected = (
                vit_fusion
                if vit_fusion is not None and module in visual_units
                else global_fusion
            )
            self.assertEqual(kwargs["comm_fusion"], expected)
            self.assertNotIn("comm_fusion_zero_copy", kwargs)
        self.assertEqual(
            any(module is visual for module, _ in calls), vit_fusion is not None
        )
        self.assertEqual(calls[-1][1]["reshard_after_forward"], False)
        if policy is not None:
            resolver.assert_called_once_with(model)
            self.assertIsNone(policy.model)
            self.assertIsNone(policy.visual)
            self.assertFalse(policy.modules)
        else:
            resolver.assert_not_called()

    def test_vit_override_rejects_missing_visual_before_wrapping(self):
        """Do not silently ignore an explicit visual option on an unsupported model."""
        config = SimpleNamespace(
            reshard_after_forward=True,
            hyper_parallel=SimpleNamespace(comm_fusion_vit=True),
        )
        policy = _ViTFusionPolicy(config)
        with patch(
            "hyper_parallel.integration.veomni.adapter.import_module",
            return_value=SimpleNamespace(_get_vlm_visual_module=lambda model: None),
        ):
            with self.assertRaisesRegex(ValueError, "recognized visual tower"):
                policy.prepare(torch.nn.Linear(2, 2))

    def test_vit_policy_releases_model_after_native_build_failure(self):
        """A failed model load must not retain references in the installed adapter."""
        config = SimpleNamespace(
            reshard_after_forward=True,
            hyper_parallel=SimpleNamespace(comm_fusion_vit=True),
        )
        model = torch.nn.Sequential(torch.nn.Linear(2, 2))
        policy = _ViTFusionPolicy(config)

        def native_build(model, **kwargs):
            raise RuntimeError("native model load failed")

        parallel = SimpleNamespace(parallelize_model_fsdp2=native_build)
        _, build = _build_parallelize_binding(parallel, config, policy)
        with patch(
            "hyper_parallel.integration.veomni.adapter.import_module",
            return_value=SimpleNamespace(_get_vlm_visual_module=lambda model: model[0]),
        ):
            with self.assertRaisesRegex(RuntimeError, "native model load failed"):
                build(model)
        self.assertIsNone(policy.model)
        self.assertIsNone(policy.visual)
        self.assertFalse(policy.modules)

    def test_block_prefetch_depth_and_switch(self):
        """Depth counts native VeOmni blocks, not parameters or individual children."""
        blocks = [
            SimpleNamespace(
                set_modules_to_forward_prefetch=MagicMock(),
                set_modules_to_backward_prefetch=MagicMock(),
            )
            for _ in range(4)
        ]
        for block in blocks:
            block._fsdp_modules = [block]
        config = SimpleNamespace(
            forward_prefetch=True,
            hyper_parallel=SimpleNamespace(forward_prefetch_depth=2, backward_prefetch_depth=1),
        )
        _configure_block_prefetch(blocks, config)
        blocks[0].set_modules_to_forward_prefetch.assert_called_once_with(
            [blocks[1]._fsdp_modules[0], blocks[2]._fsdp_modules[0]]
        )
        blocks[2].set_modules_to_backward_prefetch.assert_called_once_with(
            [blocks[1]._fsdp_modules[0]]
        )
        config.forward_prefetch = False
        _configure_block_prefetch(blocks, config)
        blocks[0].set_modules_to_forward_prefetch.assert_called_with([])

    def test_backward_prefetch_depth_two_uses_nearest_block_first(self):
        """The inner FSDP module prefetches earlier blocks in nearest-first order."""
        blocks = [
            SimpleNamespace(
                set_modules_to_forward_prefetch=MagicMock(),
                set_modules_to_backward_prefetch=MagicMock(),
            )
            for _ in range(4)
        ]
        for block in blocks:
            expert = SimpleNamespace(set_modules_to_backward_prefetch=MagicMock())
            block._fsdp_modules = [expert, block]
        config = SimpleNamespace(
            forward_prefetch=False,
            hyper_parallel=SimpleNamespace(
                forward_prefetch_depth=1, backward_prefetch_depth=2
            ),
        )
        _configure_block_prefetch(blocks, config)
        for index, block in enumerate(blocks):
            expected = [
                module
                for target in range(index - 1, max(-1, index - 3), -1)
                for module in reversed(blocks[target]._fsdp_modules)
            ]
            block._fsdp_modules[0].set_modules_to_backward_prefetch.assert_called_once_with(expected)
            block.set_modules_to_backward_prefetch.assert_not_called()
            block.set_modules_to_forward_prefetch.assert_called_once_with([])

    def test_block_build_reuses_native_pipeline_and_backward_reshard(self):
        """Original discovery, initialization and loading execute once and own the model."""
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        model._no_split_modules = ["Linear"]
        events = []

        def native_build(model, basic_modules=None, **kwargs):
            events.append(kwargs)
            model.set_reshard_after_backward = MagicMock()
            for module in model:
                module._fsdp_modules = [module]
                module.set_modules_to_forward_prefetch = MagicMock()
                module.set_modules_to_backward_prefetch = MagicMock()
            return model

        parallel = SimpleNamespace(
            parallelize_model_fsdp2=native_build,
            sort_fqn_by_submodule_first=lambda names: names,
        )
        config = SimpleNamespace(
            forward_prefetch=True,
            reshard_after_backward=False,
            hyper_parallel=SimpleNamespace(
                forward_prefetch_depth=2, backward_prefetch_depth=1, reduce_comm_interval=1
            ),
        )
        _, wrapper = _build_parallelize_binding(parallel, config)
        self.assertIs(wrapper(model, enable_forward_prefetch=True), model)
        self.assertEqual(events, [{"enable_forward_prefetch": False}])
        model.set_reshard_after_backward.assert_called_once_with(False)
        model[0].set_modules_to_forward_prefetch.assert_called_once_with([model[1]])

    def test_fusion_configuration_reaches_native_hyper_builder(self):
        """Only Hyper-specific fusion values are added to the existing builder kwargs."""

        def build_optimizer(model, optimizer_type="adamw", param_groups=None):
            return model

        parallel = SimpleNamespace(
            fully_shard=MagicMock(), FSDPModule=type("FSDP", (), {})
        )
        checkpoint = SimpleNamespace(
            get_model_state_dict=MagicMock(),
            set_model_state_dict=MagicMock(),
            OptimizerState=type("OptimizerState", (), {}),
        )
        modules = {
            "veomni.distributed.torch_parallelize": parallel,
            "veomni.optim.optimizer": SimpleNamespace(build_optimizer=build_optimizer),
            "veomni.checkpoint.dcp_checkpointer": checkpoint,
            "veomni.lora.state_dict": self.lora,
            "veomni.models.checkpoint.convert": self.conversion,
            "veomni.distributed.emb_parallel.sharded_embedding": self.embedding,
        }
        config = SimpleNamespace(
            low_precision_reduce_scatter_comm=False,
            hyper_parallel=SimpleNamespace(
                comm_fusion=True,
                comm_fusion_vit=None,
                reduce_comm_interval=1,
            ),
        )
        with (
            patch(
                "hyper_parallel.integration.veomni.adapter.import_module",
                side_effect=modules.__getitem__,
            ),
            patch(
                "hyper_parallel.integration.veomni.adapter._build_parallelize_binding",
                return_value=(object(), object()),
            ),
        ):
            for interval in (1, 2):
                with self.subTest(reduce_comm_interval=interval):
                    config.hyper_parallel.reduce_comm_interval = interval
                    bindings = dict(_build_construction_bindings(fsdp_config=config))
        model = torch.nn.Linear(2, 2)
        with patch("hyper_parallel.integration.veomni.adapter.fully_shard") as builder:
            bindings[parallel.fully_shard](
                model, mesh="mesh", reshard_after_forward=True
            )
        builder.assert_called_once_with(
            model,
            mesh="mesh",
            reshard_after_forward=True,
            comm_fusion=True,
        )

    def test_fsdp_and_optimizer_selection_are_independent(self):
        """An optimizer-only activation must not replace sharding or model DCP."""
        for fsdp in (False, True):
            for muon in (False, True):
                for hyper_parameters in (False, True):
                    with self.subTest(
                        fsdp=fsdp, muon=muon, hyper_parameters=hyper_parameters
                    ):

                        def native_optimizer(
                            model,
                            optimizer_type="muon",
                            optimizer_config=None,
                            param_groups=None,
                        ):
                            return "native"

                        parallel = SimpleNamespace(
                            fully_shard=MagicMock(), FSDPModule=type("FSDP", (), {})
                        )
                        checkpoint = SimpleNamespace(
                            get_model_state_dict=MagicMock(),
                            set_model_state_dict=MagicMock(),
                            OptimizerState=type("OptimizerState", (), {}),
                        )
                        modules = {
                            "veomni.distributed.torch_parallelize": parallel,
                            "veomni.optim.optimizer": SimpleNamespace(
                                build_optimizer=native_optimizer
                            ),
                            "veomni.checkpoint.dcp_checkpointer": checkpoint,
                            "veomni.lora.state_dict": self.lora,
                            "veomni.models.checkpoint.convert": self.conversion,
                            "veomni.distributed.emb_parallel.sharded_embedding": self.embedding,
                        }
                        with patch(
                            "hyper_parallel.integration.veomni.adapter.import_module",
                            side_effect=modules.__getitem__,
                        ):
                            bindings = dict(
                                _build_construction_bindings(fsdp=fsdp, muon=muon)
                            )
                        self.assertEqual(parallel.fully_shard in bindings, fsdp)
                        self.assertEqual(
                            checkpoint.get_model_state_dict in bindings, fsdp
                        )
                        self.assertEqual(self.lora.get_lora_state_dict in bindings, fsdp)
                        self.assertEqual(self.conversion.export_weights in bindings, fsdp)
                        self.assertEqual(self.embedding.register_fsdp_forward_method in bindings, fsdp)
                        model = torch.nn.Linear(2, 2)
                        with (
                            patch(
                                "hyper_parallel.integration.veomni.optimizer.uses_hyper",
                                return_value=hyper_parameters,
                            ),
                            patch(
                                "hyper_parallel.integration.veomni.optimizer._build_hyper_muon_adapter",
                                return_value="hyper",
                            ) as hyper_factory,
                            patch(
                                "hyper_parallel.integration.veomni.optimizer._build_native_optimizer_adapter",
                                return_value="native-view",
                            ) as view_factory,
                        ):
                            actual = bindings[native_optimizer](model)
                        self.assertEqual(
                            actual,
                            "hyper"
                            if muon
                            else "native-view"
                            if hyper_parameters
                            else "native",
                        )
                        self.assertEqual(hyper_factory.call_count, int(muon))
                        self.assertEqual(
                            view_factory.call_count, int(not muon and hyper_parameters)
                        )

    def _setter(self):
        """Create the native factory and module aliases used by binding tests."""

        def build_optimizer(model, optimizer_type="adamw", param_groups=None):
            """Return the input model so factory binding remains observable."""
            return model

        parallel = SimpleNamespace(
            fully_shard=MagicMock(), FSDPModule=type("NativeFSDP", (), {})
        )
        checkpoint = SimpleNamespace(
            get_model_state_dict=MagicMock(),
            set_model_state_dict=MagicMock(),
            OptimizerState=type("OptimizerState", (), {}),
        )
        modules = {
            "veomni.distributed.torch_parallelize": parallel,
            "veomni.optim.optimizer": SimpleNamespace(build_optimizer=build_optimizer),
            "veomni.checkpoint.dcp_checkpointer": checkpoint,
            "veomni.lora.state_dict": self.lora,
            "veomni.models.checkpoint.convert": self.conversion,
            "veomni.distributed.emb_parallel.sharded_embedding": self.embedding,
        }
        with patch(
            "hyper_parallel.integration.veomni.adapter.import_module",
            side_effect=modules.__getitem__,
        ):
            bindings = _build_construction_bindings()
        return dict(bindings)[checkpoint.set_model_state_dict], checkpoint

    def test_restore_keeps_optimizer_parameter_identity(self):
        """Do not inherit Hyper core assign=True at the framework boundary."""
        setter, _ = self._setter()
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        parameter = model.weight
        restored = {
            name: torch.ones_like(value) for name, value in model.state_dict().items()
        }
        with patch(
            "hyper_parallel.integration.veomni.adapter.uses_hyper", return_value=True
        ):
            setter(model, restored)
        self.assertIs(model.weight, parameter)
        self.assertIs(optimizer.param_groups[0]["params"][0], parameter)
        torch.testing.assert_close(model.weight, torch.ones_like(model.weight))

    def test_plain_torch_restore_delegates_unchanged(self):
        """Actual tensor type, not adapter presence, selects the setter."""
        setter, checkpoint = self._setter()
        model = torch.nn.Linear(2, 2)
        state = model.state_dict()
        setter(model, state)
        checkpoint.set_model_state_dict.assert_called_once_with(
            model, model_state_dict=state
        )

    def test_unsupported_full_restore_fails_before_mutation(self):
        """Reject unsupported restore semantics rather than copying locally."""
        setter, _ = self._setter()
        model = torch.nn.Linear(2, 2)
        before = model.weight.detach().clone()
        with (
            patch(
                "hyper_parallel.integration.veomni.adapter.uses_hyper",
                return_value=True,
            ),
            self.assertRaisesRegex(NotImplementedError, "sharded DCP"),
        ):
            setter(model, {}, options=SimpleNamespace(full_state_dict=True))
        torch.testing.assert_close(model.weight, before)
