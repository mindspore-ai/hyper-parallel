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
"""Family configuration through the unchanged CPU module replacement engine."""

import copy
import unittest
from typing import Any, Callable, Mapping, Optional
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from torch import nn

from hyper_parallel.components.modules import family as registry
from hyper_parallel.auto_parallel._layer_census import replacement_specs
from hyper_parallel.components.modules.family import ModuleFamily, SelectorSpec, VariantRule, register_module_family
from hyper_parallel.components.modules.mhc.mhc_family import MHCPost, PipelinedMhc
from hyper_parallel.components.modules.mhc import MhcPostModule, PipelinedMhcModule
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.replacement import apply_module_replacements, compile_module_replacements, module_replacement
from hyper_parallel.trainer.config.parallelism import (
    ReplaceAction, entries_to_module_replacements, normalize_distributed_setup_overrides,
)
from hyper_parallel.trainer.config.resolver import (
    ConfigResolutionError,
    replace_override_path,
    resolve_component,
    resolve_config,
)
from hyper_parallel.trainer.config.target import Target


@module_replacement
class ReferenceLinear(nn.Module):
    """Test-only baseline retaining source parameters, state and call signature."""

    def __init__(
        self,
        *,
        module: nn.Linear,
        module_fqn: str = "",
        context: Optional[Mapping[str, Any]] = None,
        gain: float = 1.0,
    ) -> None:
        """Reuse loaded parameters and preserve the source training mode."""
        super().__init__()
        self.register_parameter("weight", module.weight)
        self.register_parameter("bias", module.bias)
        self.gain = gain
        self.module_fqn = module_fqn
        self.factory_context = context
        self.train(module.training)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute the same linear transform with the selected CPU implementation."""
        return nn.functional.linear(input, self.weight, self.bias) * self.gain  # pylint: disable=not-callable


@module_replacement
class MatmulLinear(ReferenceLinear):
    """Test implementation using ordinary CPU matrix multiplication."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute the same linear transform with the selected CPU implementation."""
        output = input @ self.weight.t()
        return (output if self.bias is None else output + self.bias) * self.gain


@module_replacement
class AddmmLinear(ReferenceLinear):
    """Test implementation using addmm with the same live parameters."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Compute the same linear transform with the selected CPU implementation."""
        output = input @ self.weight.t() if self.bias is None else torch.addmm(self.bias, input, self.weight.t())
        return output * self.gain


@module_replacement
def ordinary_factory(
    *,
    module: nn.Linear,
    module_fqn: str = "",
    context: Optional[Mapping[str, Any]] = None,
    algorithm: str = "ordinary",
    custom_option: int = 0,
    callback: Optional[Callable] = None,
) -> ReferenceLinear:
    """Existing non-Family factories retain their explicitly declared arguments."""
    result = ReferenceLinear(module=module, module_fqn=module_fqn, context=context)
    result.options = {"custom_option": custom_option, "callback": callback}
    result.algorithm = algorithm
    return result


def _raw_config(**selectors):
    return {
        "model": {"_target_": "torch.nn.Identity"},
        "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
        "plan_overrides": [
            {
                "match": "0",
                "replace": {"kind": "module", "source_type": "torch.nn.Linear",
                            "exact_type": True,
                            "implementation": {"_target_": f"{__name__}.ReferenceLinear", **selectors}},
            }
        ],
    }


def _install(model, config):
    rules = entries_to_module_replacements(config.plan_overrides)
    plan = compile_module_replacements(model, rules)
    return apply_module_replacements(model, plan, context={"test_context": 7})[0]


class TestDeferredFamilyReplacement(unittest.TestCase):
    """Deferred factories keep runtime resources outside serialized user requests."""

    def test_fused_mhc_megakernel_survives_yaml_roundtrip(self) -> None:
        """Feature: Deferred fused mHC configuration.
        Description: Resolve, serialize and install a megakernel request, then probe the removed selector.
        Expectation: Megakernel survives roundtrip and selects the native member; use_fused_ops is rejected.
        """
        raw = _raw_config()
        action = raw["plan_overrides"][0]["replace"]
        action.pop("source_type")
        action.pop("exact_type")
        target = "hyper_parallel.components.modules.PipelinedMhc"
        action["implementation"] = {"_target_": target, "shifted": True, "megakernel": True}
        resolved = resolve_config(raw)
        serialized = resolved.plan_overrides[0].replace.implementation.to_dict()
        expected = {"_target_": target, "shifted": True, "megakernel": True}
        self.assertEqual(serialized, expected,
                         f"Expected megakernel request {expected}, got {serialized}")
        action["implementation"] = serialized
        restored = resolve_config(yaml.safe_load(yaml.safe_dump(raw)))
        source = PipelinedMhcModule(config=SimpleNamespace(
            num_stream=4, hidden_size=16, sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6, use_gamma=False,
        ))
        member = _install(nn.Sequential(source), restored)[0]
        variant = get_family_build_info(member).resolved.variant
        self.assertEqual(variant, "shifted_npu", f"Expected native shifted member, got {variant}")
        action["implementation"] = {"_target_": target, "shifted": True, "use_fused_ops": True}
        with self.assertRaisesRegex(ConfigResolutionError, "use_fused_ops"):
            resolve_config(raw)

    def test_factory_yaml_roundtrip_and_install(self):
        """Resolve actual factories, preserve their requests, and install concrete members."""
        for factory in (MHCPost, PipelinedMhc):
            with self.subTest(factory=factory.__name__):
                raw = _raw_config()
                action = raw["plan_overrides"][0]["replace"]
                action.pop("source_type")
                action.pop("exact_type")
                action["implementation"] = {"_target_": f"{factory.__module__}.{factory.__name__}"}
                resolved = resolve_config(raw)
                serialized = resolved.plan_overrides[0].replace.implementation.to_dict()
                self.assertTrue({"module", "module_fqn", "context", "mesh"}.isdisjoint(serialized))
                action["implementation"] = serialized
                restored = resolve_config(yaml.safe_load(yaml.safe_dump(raw)))
                concrete = MhcPostModule if factory is MHCPost else PipelinedMhcModule
                source = concrete(config=SimpleNamespace(num_stream=4, hidden_size=16,
                                                         sinkhorn_iters=3, hc_eps=1e-6, norm_eps=1e-6))
                result = _install(nn.Sequential(source), restored)
                self.assertIs(type(result[0]), type(source))
                for name, parameter in source.named_parameters():
                    self.assertIs(result[0].get_parameter(name), parameter)
                action["implementation"]["context"] = {}
                with self.assertRaises(ConfigResolutionError):
                    resolve_config(raw)


class TestFamilyReplacement(unittest.TestCase):
    """Use real configuration, real replacement, and CPU autograd."""

    def setUp(self) -> None:
        """Register only test-owned variants and restore state after each case."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        registry_patch = patch.dict(registry._FAMILIES, clear=True)
        registry_patch.start()
        self.addCleanup(registry_patch.stop)
        register_module_family(
            ModuleFamily(
                "linear_test",
                ReferenceLinear,
                {"matmul": f"{__name__}.MatmulLinear", "addmm": f"{__name__}.AddmmLinear"},
                {"algorithm": SelectorSpec(str, "reference"), "fused": SelectorSpec(bool, False)},
                (
                    VariantRule({"algorithm": "matmul", "fused": False}, "matmul"),
                    VariantRule({"algorithm": "matmul", "fused": True}, "addmm"),
                ),
            )
        )

    def test_normalized_requests_reuse_existing_family_selector_resolution(self):
        """Trainer normalization must select legacy family members through the shared resolver."""
        for selectors, expected_type in (({}, ReferenceLinear), ({"algorithm": "matmul"}, MatmulLinear),
                                         ({"algorithm": "matmul", "fused": True}, AddmmLinear)):
            with self.subTest(selectors=selectors):
                config = resolve_config(_raw_config(**selectors))
                setup = DistributedSetup()
                normalize_distributed_setup_overrides(setup, config)
                source = nn.Linear(4, 3)
                inputs = torch.randn(2, 4)
                expected = source(inputs)
                model, _ = prepare_model_components(nn.Sequential(source), build_module_context(setup))
                self.assertIs(type(model[0]), expected_type)
                self.assertIs(model[0].weight, source.weight)
                torch.testing.assert_close(model(inputs), expected)

    def test_yaml_real_replacement_and_autograd(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: All allowed choices preserve Parameter identity, values, mode, output and gradients.
        Expectation: Selection preserves live parameters, frozen state, values, outputs and gradients.
        """
        for selectors, implementation in (
            ({}, ReferenceLinear),
            ({"algorithm": "matmul"}, MatmulLinear),
            ({"algorithm": "matmul", "fused": True}, AddmmLinear),
        ):
            for trainable in (False, True):
                with self.subTest(selectors=selectors, trainable=trainable):
                    config = resolve_config(yaml.safe_load(yaml.safe_dump(_raw_config(**selectors))))
                    source = nn.Linear(4, 3).double().eval()
                    source.requires_grad_(trainable)
                    reference = copy.deepcopy(source)
                    model = nn.Sequential(source)
                    weight, bias = source.weight, source.bias
                    model = _install(model, config)
                    self.assertIs(type(model[0]), implementation)
                    self.assertIs(model[0].weight, weight)
                    self.assertIs(model[0].bias, bias)
                    self.assertFalse(model[0].training)
                    self.assertEqual(model[0].weight.requires_grad, trainable)
                    self.assertEqual(model[0].factory_context["test_context"], 7)
                    inputs = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
                    reference_inputs = inputs.detach().clone().requires_grad_(True)
                    output, expected = model(inputs), reference(reference_inputs)
                    torch.testing.assert_close(output, expected, rtol=1e-12, atol=1e-12)
                    output.square().sum().backward()
                    expected.square().sum().backward()
                    torch.testing.assert_close(inputs.grad, reference_inputs.grad)
                    if trainable:
                        torch.testing.assert_close(weight.grad, reference.weight.grad)
                        torch.optim.SGD(model.parameters(), lr=0.01, foreach=False, fused=False).step()
                        torch.optim.SGD(reference.parameters(), lr=0.01, foreach=False, fused=False).step()
                        torch.testing.assert_close(weight, reference.weight)
                    else:
                        self.assertIsNone(weight.grad)

    def test_public_replace_action_preserves_family_selection(self) -> None:
        """
        Feature: Module Family selection through the public replacement action.
        Description: Resolve a variant through replace.implementation and retain its baseline on round trips.
        Expectation: The selected implementation replaces the source and explicit selectors survive serialization.
        """
        raw = _raw_config(algorithm="matmul", fused=True)
        config = resolve_config(raw)
        implementation = config.plan_overrides[0].replace.implementation
        self.assertIs(implementation.callable, AddmmLinear)
        serialized = implementation.to_dict()
        self.assertEqual(serialized["_target_"], f"{__name__}.ReferenceLinear")
        self.assertEqual(serialized["algorithm"], "matmul")
        self.assertTrue(serialized["fused"])

        raw["plan_overrides"] = [entry.to_dict() for entry in config.plan_overrides]
        roundtrip = resolve_config(yaml.safe_load(yaml.safe_dump(raw)))
        self.assertIs(roundtrip.plan_overrides[0].replace.implementation.callable, AddmmLinear)
        model = _install(nn.Sequential(nn.Linear(4, 3)), roundtrip)
        self.assertIsInstance(model[0], AddmmLinear)

    def test_census_uses_selected_family_variant(self) -> None:
        """The cost-model replacement uses the same family selector as training."""
        raw = _raw_config(algorithm="matmul")
        raw["plan_overrides"][0]["replace"].pop("source_type")
        raw["plan_overrides"][0]["replace"].pop("exact_type")
        model = nn.Sequential(nn.Linear(4, 3))
        rules = replacement_specs(raw["plan_overrides"])
        apply_module_replacements(model, compile_module_replacements(model, rules))
        self.assertIsInstance(model[0], MatmulLinear)

    def test_aliases_use_one_selected_instance(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Alias handling remains owned by the unchanged replacement engine.
        Expectation: Aliases point to one replacement with the original Parameter object.
        """
        raw = _raw_config(algorithm="matmul")
        raw["plan_overrides"][0]["match"] = "left"
        model = nn.Module()
        model.left = nn.Linear(4, 3)
        model.right = model.left
        weight = model.left.weight
        _install(model, resolve_config(raw))
        self.assertIs(model.left, model.right)
        self.assertIs(model.left.weight, weight)
        self.assertIsInstance(model.left, MatmulLinear)

    def test_roundtrip_and_copy_keep_explicit_selectors(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Selection changes copy configuration without mutating the original or changing its baseline path.
        Expectation: Copies reselect independently and YAML round trips retain explicit fields.
        """
        original = resolve_config(_raw_config()).plan_overrides[0].replace.implementation
        alternate = original.replace(algorithm="matmul")
        fused = alternate.replace(fused=True)
        restored = fused.replace(algorithm="reference", fused=False)
        self.assertIs(original.callable, ReferenceLinear)
        self.assertEqual(original.selectors, {})
        for target in (original, alternate, fused, restored):
            raw = _raw_config()
            raw["plan_overrides"][0]["replace"]["implementation"] = target.to_dict()
            roundtrip = resolve_config(yaml.safe_load(yaml.safe_dump(raw))).plan_overrides[0].replace.implementation
            self.assertEqual(roundtrip.to_dict(), target.to_dict())
            self.assertIs(roundtrip.callable, target.callable)
        self.assertEqual(restored.selectors, {"algorithm": "reference", "fused": False})

    def test_invalid_configuration_fails_before_model_construction(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Unknown combinations/types and ordinary constructor typos fail in configuration.
        Expectation: Malformed selectors and unknown kwargs fail before constructing a module.
        """
        for selectors in (
            {"fused": True},
            {"algorithm": "unknown"},
            {"fused": 1},
            {"algorithm": "matmul", "typo": True},
        ):
            with self.subTest(selectors=selectors), self.assertRaises(ConfigResolutionError):
                resolve_config(_raw_config(**selectors))

    def test_target_overrides_reject_extra_path_segments(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Scalar selectors are terminal path elements; suffixes are not silently discarded.
        Expectation: Overrides reselect correctly and reject child paths on scalar selectors.
        """
        original = resolve_config(_raw_config()).plan_overrides[0].replace.implementation
        alternate = replace_override_path(original, ["algorithm"], "matmul", path="replace.implementation")
        self.assertIs(alternate.callable, MatmulLinear)
        with self.assertRaises(ConfigResolutionError):
            replace_override_path(original, ["algorithm", "extra"], "matmul", path="replace.implementation")
        with self.assertRaises(ConfigResolutionError):
            replace_override_path(original, ["fused"], True, path="replace.implementation")

    def test_ordinary_replacements_keep_original_target_policy(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Unregistered factories remain ordinary Targets, including same-named parameters.
        Expectation: Non-Family factories retain the existing Target and factory behavior.
        """
        raw = _raw_config()
        raw["plan_overrides"][0]["replace"]["implementation"] = {
            "_target_": f"{__name__}.ordinary_factory",
            "algorithm": "not-a-selector",
            "custom_option": 42,
        }
        config = resolve_config(raw)
        self.assertIs(type(config.plan_overrides[0].replace.implementation), Target)
        model = _install(nn.Sequential(nn.Linear(4, 3)), config)
        self.assertEqual(model[0].algorithm, "not-a-selector")
        self.assertEqual(model[0].options, {"custom_option": 42, "callback": None})

    def test_programmatic_target_uses_same_family_selection(self) -> None:
        """
        Feature: Module Family construction-time selection.
        Description: Python Target callers receive the same selected implementation without serialization.
        Expectation: Python Targets select the same class while ordinary callbacks preserve identity.
        """
        config = resolve_config(_raw_config())
        config.plan_overrides[0].replace = ReplaceAction(
            kind="module", source_type="torch.nn.Linear", exact_type=True,
            implementation=Target(
                ReferenceLinear,
                target_path=f"{__name__}.ReferenceLinear",
                algorithm="matmul",
            ),
        )
        model = _install(nn.Sequential(nn.Linear(4, 3)), config)
        self.assertIsInstance(model[0], MatmulLinear)

        def callback(value: object) -> object:
            """Keep object identity through Python Target construction."""
            return value

        config.plan_overrides[0].replace = ReplaceAction(
            kind="module", source_type="torch.nn.Linear", exact_type=True,
            implementation=Target(
                ordinary_factory,
                target_path=f"{__name__}.ordinary_factory",
                callback=callback,
            ),
        )
        model = _install(nn.Sequential(nn.Linear(4, 3)), config)
        self.assertIs(model[0].options["callback"], callback)


class TestRetiredRecipeTargets(unittest.TestCase):
    """Validate production registrations outside test-only registry isolation."""


    def test_retired_qwen3_recipe_targets_resolve_to_public_families(self) -> None:
        """Feature: Preserve recipes when deleting retired adapter modules.
        Description: Resolve legacy YAML targets without importing the removed Python package.
        Expectation: Public family identity, fused norm policy and roundtrip arguments remain intact.
        """
        aliases: dict[str, tuple[str, dict[str, object]]] = {
            "rms_norm": ("rms_norm", {"use_fused_ops": True}),
            "flash_attention": ("grouped_query_attention", {}),
            "swiglu_mlp": ("swiglu_mlp", {}),
        }
        for suffix, (family_name, defaults) in aliases.items():
            with self.subTest(suffix=suffix):
                raw = _raw_config()
                target_path = (
                    "hyper_parallel.models.qwen3.adapter.conversion.module_replacement.replace_qwen3_" + suffix
                )
                raw["plan_overrides"][0]["replace"]["implementation"] = {"_target_": target_path}
                resolved = resolve_config(raw).plan_overrides[0].replace.implementation
                self.assertEqual(registry.get_module_family(resolved.requested_target).name, family_name)
                serialized = resolved.to_dict()
                self.assertEqual(serialized["_target_"], target_path)
                for key, value in dict(defaults).items():
                    self.assertEqual(serialized[key], value)
                raw["plan_overrides"][0]["replace"]["implementation"] = serialized
                restored = resolve_config(raw).plan_overrides[0].replace.implementation
                self.assertIs(restored.requested_target, resolved.requested_target)


    def test_retired_dataset_target_keeps_recipe_and_uses_owner_declaration(self) -> None:
        """A historical data target resolves through the model spec to the root dataset adapter."""
        path = "hyper_parallel.models.deepseek_v41.adapter.data.runtime.DeepseekV41Runtime"
        target = resolve_component(
            {"_target_": path, "include_position_ids": False},
            annotation=Target[Any], path="$.runtime_input_adapter",
        )
        adapter = target.build()
        self.assertEqual(type(adapter).__module__, "hyper_parallel.models.deepseek_v41.dataset_adapter")
        self.assertEqual(type(adapter).__name__, "DeepseekV41DatasetAdapter")
        self.assertFalse(adapter.include_position_ids)
        self.assertEqual(target.to_dict()["_target_"], path)
