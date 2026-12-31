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
"""Dense Family selection through configuration and the actual replacement engine."""

import copy
from itertools import product
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules.common.mtp import MTPLayer, MTPProjection, build_mtp
from hyper_parallel.components.modules.linear import (
    Linear,
    LowPrecisionLinear,
    replace_hif8_linear,
    replace_mxfp8_linear,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.quantization import LowPrecisionLinear as QuantizationLinear
from hyper_parallel.components.quantization.config import LowPrecisionConfig, LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.modules import LowPrecisionLinear as QuantizationModuleLinear
from hyper_parallel.components.quantization.modules.replacement import replace_linear
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.plan import ModuleShardingSpec
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.trainer.config.parallelism import entries_to_module_replacements
from hyper_parallel.trainer.config.resolver import replace_override_path, resolve_config
from tests.common.linear_family import linear_config
from tests.common.qat_family import install_family
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps, PreparedWeight


class TestLinearFamily(unittest.TestCase):
    """Only isolate the runtime probe; selection and parameter reuse remain real."""

    def test_baseline_preserves_computation_and_parameters(self) -> None:
        """
        Feature: Scheme-selected Module Family.
        Description: The unquantized family retains bias, mode, values and autograd behavior.
        Expectation: Selection, validation and parameter behavior match the stated contract.
        """
        source = nn.Linear(128, 256).eval()
        reference = copy.deepcopy(source)
        model = install_family(nn.Sequential(source), linear_config())
        self.assertIs(type(model[0]), Linear)
        self.assertIs(model[0].weight, source.weight)
        self.assertIs(model[0].bias, source.bias)
        self.assertFalse(model[0].training)
        inputs = torch.randn(4, 128)
        output = model(inputs)
        expected = reference(inputs)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(model[0].weight.grad, reference.weight.grad, rtol=0, atol=0)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_mxfp8_selected_without_global_enable_or_when(self, probe) -> None:
        """
        Feature: Scheme-selected Module Family.
        Description: An explicit scheme selects the existing Dense adapter with shared weights.
        Expectation: Selection, validation and parameter behavior match the stated contract.
        """
        source = nn.Linear(128, 256).eval()
        model = install_family(nn.Sequential(source), linear_config(quantized=True))
        self.assertIs(type(model[0]), LowPrecisionLinear)
        self.assertIs(type(model[0].strategy), MXFP8LinearStrategy)
        self.assertIs(model[0].weight, source.weight)
        self.assertIs(model[0].bias, source.bias)
        self.assertFalse(model[0].training)
        probe.assert_called_once()
        for base in (nn.Linear, Linear):
            subclass = type("SubLinear", (base,), {})
            arguments = {"in_features": 128, "out_features": 256} if base is nn.Linear else {
                "module": nn.Linear(128, 256),
            }
            source = subclass(**arguments)
            with self.subTest(base=base), self.assertRaisesRegex(TypeError, "must be exact nn.Linear"):
                replace_mxfp8_linear(module=source, module_fqn="0", context={})
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            replace_mxfp8_linear(module=nn.Linear(30, 64), module_fqn="0", context={})
        with self.assertRaisesRegex(NotImplementedError, "pipeline parallelism"):
            replace_mxfp8_linear(module=nn.Linear(128, 256), module_fqn="0", context={"pp": True})

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_hif8_selected_without_tile_alignment(self, probe) -> None:
        """
        Feature: Unified Linear Module Family.
        Description: An explicit hif8 scheme reuses the shared Dense strategy builder without MX block-32 alignment.
        Expectation: Selection, non-aligned shapes, and parameter retention match the stated contract.
        """
        raw = linear_config(quantized=True).to_dict()
        raw["training"]["low_precision"]["dtype_schemes"]["dense"] = {
            "weight_format": "hif8",
            "act_format": "hif8",
        }
        source = nn.Linear(17, 13).eval()
        model = install_family(nn.Sequential(source), resolve_config(raw))
        self.assertIs(type(model[0]), LowPrecisionLinear)
        self.assertIs(type(model[0].strategy), HiFloat8LinearStrategy)
        self.assertIs(model[0].weight, source.weight)
        self.assertIs(model[0].bias, source.bias)
        self.assertFalse(model[0].training)
        probe.assert_called_once()
        converted = replace_hif8_linear(module=nn.Linear(19, 11), module_fqn="0", context={})
        self.assertIsInstance(converted.strategy, HiFloat8LinearStrategy)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_policy_and_family_preserve_the_same_linear_contract(self, hif8_probe, mxfp8_probe) -> None:
        """
        Feature: Shared policy and Family Linear replacement.
        Description: Both entry points use one shell while preserving loaded parameters, mode and registration.
        Expectation: MXFP8 and non-aligned HiF8 retain the same state without initializing replacement parameters.
        """
        cases = (("mxfp8", 64, 32, MXFP8LinearStrategy), ("hif8", 17, 13, HiFloat8LinearStrategy))
        for format_name, in_features, out_features, strategy_type in cases:
            for bias, use_public in product((False, True), repeat=2):
                for training in (False, True):
                    with self.subTest(format_name=format_name, bias=bias, training=training, public=use_public):
                        source = nn.Linear(in_features, out_features, bias=bias).train(training)
                        if use_public:
                            source = Linear(module=source)
                        source.weight.requires_grad_(False)
                        scheme = LowPrecisionDtypeScheme(weight_format=format_name, act_format=format_name)
                        raw = linear_config(quantized=True).to_dict()
                        raw["training"]["low_precision"]["dtype_schemes"]["dense"] = {
                            "weight_format": format_name, "act_format": format_name,
                        }
                        if use_public:
                            raw["plan_overrides"][0]["replace"]["source_type"] = (
                                "hyper_parallel.components.modules.linear.Linear"
                            )
                        rng_state = torch.random.get_rng_state()
                        family = install_family(nn.Sequential(source), resolve_config(raw))[0]
                        policy = replace_linear(module=source, module_fqn="0", context={"low_precision": scheme})

                        for converted in (family, policy):
                            self.assertIs(type(converted), LowPrecisionLinear)
                            self.assertIs(type(converted.strategy), strategy_type)
                            self.assertIs(converted.weight, source.weight)
                            self.assertIs(converted.bias, source.bias)
                            self.assertEqual(converted.training, training)
                            self.assertEqual(converted.in_features, in_features)
                            self.assertEqual(converted.out_features, out_features)
                            self.assertEqual(tuple(converted.state_dict()), tuple(source.state_dict()))
                            self.assertFalse(converted.weight.requires_grad)
                        torch.testing.assert_close(torch.random.get_rng_state(), rng_state, rtol=0, atol=0)
        self.assertEqual(mxfp8_probe.call_count, 16)
        self.assertEqual(hif8_probe.call_count, 16)

    def test_mtp_direct_projection_gradients(self) -> None:
        """
        Feature: Direct low-precision fusion inside an MTP layer.
        Description: Compare the MXFP8 strategy using CPU identity operations with the floating path.
        Expectation: Strict checkpoint loading, output, both input gradients and weight gradients agree.
        """
        policy = LowPrecisionConfig(enabled=True, linear=[{"match": "eh_proj"}])
        strategy = MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps()))
        with patch("hyper_parallel.components.modules.linear.linear_family.build_linear_strategy",
                   return_value=strategy):
            layer = MTPLayer(32, nn.Identity(), context={"low_precision": policy})
        reference = MTPLayer(32, nn.Identity())
        reference.load_state_dict(layer.state_dict(), strict=True)
        inputs = tuple(torch.randn(2, 4, 32, requires_grad=True) for _ in range(2))
        weight = PreparedWeight.apply(layer.eh_proj.weight, strategy.quantizer)
        actual = torch.func.functional_call(layer, {"eh_proj.weight": weight}, inputs)
        expected = reference(*inputs)
        torch.testing.assert_close(actual, expected)
        gradient = torch.randn_like(expected)
        result = torch.autograd.grad(actual, (*inputs, layer.eh_proj.weight), gradient)
        baseline = torch.autograd.grad(expected, (*inputs, reference.eh_proj.weight), gradient)
        torch.testing.assert_close(result, baseline)

    def test_direct_projection_rejects_explicit_replacement(self) -> None:
        """
        Feature: Direct family replacement conflict.
        Description: Request a second implementation for a direct Linear or MTP fusion projection.
        Expectation: Both boundaries reject explicit replacement before any weights are changed.
        """
        for layer in (Linear.from_shape(32, 32), MTPLayer(32, nn.Identity()).eh_proj):
            model = nn.Sequential(layer)
            context = {"module_replacement_requests": (ModuleReplacementRequest(("0",), Linear),)}
            with self.assertRaisesRegex(ValueError, "directly constructed family"):
                prepare_model_components(model, context)
            self.assertIs(model[0], layer)

    def test_mtp_source_and_direct_contracts(self) -> None:
        """
        Feature: MTP fusion projection construction.
        Description: Compare direct initialization with the previous Linear source path.
        Expectation: Allocation preserves the RNG sequence and source adoption retains its parameter.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            source = nn.Linear(64, 32, bias=False).eval()
            state = torch.get_rng_state()
            adopted = MTPProjection(module=source)
            self.assertIs(adopted.weight, source.weight)
            self.assertFalse(adopted.training)
            self.assertEqual(get_family_build_info(adopted).origin, "replacement")
            torch.manual_seed(123)
            direct = MTPProjection(hidden_size=32)
            self.assertEqual(get_family_build_info(direct).origin, "direct")
            torch.testing.assert_close(direct.weight, source.weight, rtol=0, atol=0)
            torch.testing.assert_close(torch.get_rng_state(), state)
        for kwargs in ({}, {"module": source, "hidden_size": 32}, {"hidden_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MTPProjection(**kwargs)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_mtp_direct_precision_layout(self, hif8_probe, mxfp8_probe) -> None:
        """
        Feature: Per-depth MTP precision selection.
        Description: Build three prediction layers on meta and select two different formats by full path.
        Expectation: The projection remains an MTP boundary with replicated weights and sharded tokens.
        """
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        policy = LowPrecisionConfig(enabled=True, linear=[
            {"match": "mtp.layers.0.eh_proj", "weight_format": "mxfp8", "act_format": "mxfp8"},
            {"match": "mtp.layers.2.eh_proj", "weight_format": "hif8", "act_format": "hif8"},
        ])
        context = {"low_precision": policy}
        with torch.device("meta"):
            model = nn.Module()
            model.mtp = build_mtp(3, layer_factory=lambda depth: MTPLayer(
                32, nn.Identity(), module_fqn=f"mtp.layers.{depth}", context=context,
            ))
        prepared, _ = prepare_model_components(model, context)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("cp", "tp"),
                                rank_list=(0, 1, 2, 3), init_backend=False)
        plan = ShardingPlanner(derive=False).plan(prepared, mesh, tp_size=2, cp_size=2, sequence_parallel=True)
        for depth, expected in enumerate((MXFP8LinearStrategy, None, HiFloat8LinearStrategy)):
            path = f"mtp.layers.{depth}.eh_proj"
            projection = prepared.get_submodule(path)
            if expected is None:
                self.assertIs(type(projection), nn.Linear)
            else:
                self.assertIsInstance(projection.strategy, expected)
            self.assertEqual(get_family_build_info(projection).origin, "direct")
            self.assertTrue(projection.weight.is_meta)
            self.assertIsNone(projection.bias)
            self.assertEqual(projection.weight.shape, (32, 64))
            self.assertEqual(get_family_build_info(projection).resolved.family.name, "mtp_projection")
            self.assertIn(path, plan.parallel_modules)
            self.assertEqual(plan.modules[path].params, {"weight": {"cp": Replicate(), "tp": Replicate()}})
            self.assertEqual(plan.modules[path].in_dst["input"], {"cp": Shard(1), "tp": Shard(1)})
        hif8_probe.assert_called_once()
        mxfp8_probe.assert_called_once()

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_mtp_direct_retains_layout_ownership(self, hif8_probe, mxfp8_probe) -> None:
        """Prepare quantized MTP projections without losing parameters or CP/SP layout validation."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("cp", "tp"),
                                rank_list=(0, 1, 2, 3), init_backend=False)
        for format_name, strategy_type in (("mxfp8", MXFP8LinearStrategy), ("hif8", HiFloat8LinearStrategy)):
            with self.subTest(format_name=format_name):
                policy = LowPrecisionConfig(enabled=True, linear=[
                    {"match": "eh_proj", "weight_format": format_name, "act_format": format_name},
                ])
                context = {"low_precision": policy}
                model = MTPLayer(32, nn.Identity(), context=context).eval()
                source, weight = model.eh_proj, model.eh_proj.weight
                checkpoint = copy.deepcopy(model.state_dict())
                prepared, _ = prepare_model_components(model, context)
                converted = prepared.eh_proj
                self.assertIs(type(converted), LowPrecisionLinear)
                self.assertIs(type(converted.strategy), strategy_type)
                self.assertIs(converted.weight, weight)
                self.assertIsNone(converted.bias)
                self.assertFalse(converted.training)
                self.assertIs(get_family_build_info(converted), get_family_build_info(source))
                self.assertEqual(get_family_build_info(converted).resolved.family.name, "mtp_projection")
                self.assertEqual(tuple(prepared.state_dict()), tuple(checkpoint))
                prepared.load_state_dict(checkpoint, strict=True)
                again, _ = prepare_model_components(prepared, context)
                self.assertIs(again.eh_proj, converted)
                for sp in (False, True):
                    plan = ShardingPlanner(derive=False).plan(prepared, mesh, tp_size=2, cp_size=2,
                                                            sequence_parallel=sp)
                    spec = plan.modules["eh_proj"]
                    self.assertEqual(spec.params, {"weight": {"cp": Replicate(), "tp": Replicate()}})
                    self.assertEqual(spec.in_dst["input"], {"cp": Shard(1),
                                                          "tp": Shard(1) if sp else Replicate()})
                    self.assertEqual(spec.in_src, spec.in_dst)
                    self.assertEqual(spec.out_src, spec.out_dst)
                    self.assertIn("eh_proj", plan.parallel_modules)
                override = ModuleShardingSpec(params={"weight": {"cp": Replicate(), "tp": Shard(0)}})
                with self.assertRaises(ValueError):
                    ShardingPlanner({"eh_proj": override}, derive=False).plan(prepared, mesh, tp_size=2, cp_size=2)
        hif8_probe.assert_called_once()
        mxfp8_probe.assert_called_once()

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_replacement_rejects_a_distributed_family(self, probe) -> None:
        """Reject replacement before discarding an applied layout or bound communication state."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("tp",), rank_list=(0,), init_backend=False)
        model = MTPLayer(32, nn.Identity())
        plan = ShardingPlanner(derive=False).plan(model, mesh)
        apply_sharding_plan(model, plan, mesh, validate_mode=True)
        self.assertTrue(get_family_build_info(model.eh_proj).layout.applied)
        bound = Linear(module=nn.Linear(64, 32))
        bound._hp_parallel_binding = object()
        sharded = Linear(module=nn.Linear(64, 32))
        sharded.hsdp_scheduler = object()
        for source in (model.eh_proj, bound, sharded):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "before sharding"):
                replace_mxfp8_linear(module=source, module_fqn="eh_proj", context={})
        probe.assert_not_called()

    def test_quantization_exports_use_the_canonical_linear(self) -> None:
        """
        Feature: Linear compatibility exports.
        Description: Quantization package imports resolve to the moved module implementation.
        Expectation: Existing imports and the Family return the same LowPrecisionLinear class.
        """
        self.assertIs(QuantizationLinear, LowPrecisionLinear)
        self.assertIs(QuantizationModuleLinear, LowPrecisionLinear)

    def test_dense_w4a8_is_not_silently_treated_as_grouped(self) -> None:
        """
        Feature: Scheme-selected Module Family.
        Description: Grouped-only strategies cannot be selected for an ordinary Dense module.
        Expectation: Selection, validation and parameter behavior match the stated contract.
        """
        raw = linear_config(quantized=True).to_dict()
        raw["training"]["low_precision"]["dtype_schemes"]["dense"]["weight_format"] = "mxfp4"
        config = resolve_config(raw)
        with self.assertRaisesRegex(ValueError, "unsupported"):
            entries_to_module_replacements(config.plan_overrides,
                                           low_precision_config=config.training.low_precision)

    def test_dense_fusion_requires_a_registered_implementation(self) -> None:
        """
        Feature: Format-independent fusion selector.
        Description: Dense MXFP8 has no fused variant registered.
        Expectation: The unsupported request fails during planning without device operations.
        """
        config = linear_config(quantized=True)
        config.plan_overrides[0] = replace_override_path(
            config.plan_overrides[0], ["replace", "implementation", "fused"], True, path="plan_overrides[0]")
        with self.assertRaisesRegex(ValueError, "unsupported selector combination"):
            entries_to_module_replacements(config.plan_overrides,
                                           low_precision_config=config.training.low_precision)
