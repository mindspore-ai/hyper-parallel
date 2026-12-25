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

from hyper_parallel.components.modules.common.mtp import MTPLayer
from hyper_parallel.components.modules.linear import (
    Linear,
    LowPrecisionLinear,
    replace_hif8_linear,
    replace_mxfp8_linear,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.quantization import LowPrecisionLinear as QuantizationLinear
from hyper_parallel.components.quantization.config import LowPrecisionDtypeScheme
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.modules import LowPrecisionLinear as QuantizationModuleLinear
from hyper_parallel.components.quantization.modules.replacement import replace_linear
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.fully_shard.extension import PaddedGradient
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.plan import ModuleShardingSpec
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.trainer.config.parallelism import entries_to_module_replacements
from hyper_parallel.trainer.config.resolver import replace_override_path, resolve_config
from tests.common.linear_family import linear_config
from tests.common.qat_family import install_family


class TestLinearFamily(unittest.TestCase):
    """Only isolate the runtime probe; selection and parameter reuse remain real."""

    def test_direct_weight_gradient_survives_autograd(self) -> None:
        """An ordinary dense backward can hand its output storage directly to reduction."""
        for shape in ((4,), (2, 3, 4), (2, 0, 4)):
            with self.subTest(shape=shape):
                reference = nn.Linear(4, 5)
                model = Linear(module=copy.deepcopy(reference))
                buffer = PaddedGradient(model.weight.shape, 24)
                model.weight._hp_gradient_buffer = buffer
                inputs = torch.randn(shape, requires_grad=True)
                expected_inputs = inputs.detach().clone().requires_grad_()
                model(inputs).sum().backward()
                reference(expected_inputs).sum().backward()
                torch.testing.assert_close(inputs.grad, expected_inputs.grad)
                torch.testing.assert_close(model.bias.grad, reference.bias.grad)
                grad = model.weight.grad
                torch.testing.assert_close(grad, reference.weight.grad)
                wire = buffer.reduce_input(grad, grad.dtype, None)
                if inputs.numel():
                    self.assertEqual(wire.data_ptr(), grad.data_ptr())
                torch.testing.assert_close(wire[20:], torch.zeros(4))

    def test_direct_weight_gradient_preserves_higher_order_derivatives(self) -> None:
        """Differentiable backward must bypass out= and retain input dependencies."""
        model = Linear(module=nn.Linear(4, 5, bias=False))
        model.weight._hp_gradient_buffer = PaddedGradient(model.weight.shape, 24)
        inputs = torch.randn(3, 4, requires_grad=True)
        grad, = torch.autograd.grad(model(inputs).sum(), model.weight, create_graph=True)
        second, = torch.autograd.grad(grad.sum(), inputs)
        torch.testing.assert_close(second, torch.full_like(inputs, 5))

    @staticmethod
    def _padded_linear() -> Linear:
        model = Linear(module=nn.Linear(4, 5))
        model.weight._hp_gradient_buffer = PaddedGradient(model.weight.shape, 24)
        return model

    def test_script_plain_linear(self) -> None:
        """Scripting ordinary Linear must not inspect Python gradient buffers."""
        model = Linear(module=nn.Linear(4, 5))
        inputs = torch.randn(3, 4)
        torch.testing.assert_close(torch.jit.script(model)(inputs), model(inputs))

    def test_padded_linear_function_transforms(self) -> None:
        """Use native derivatives for functional transforms and forward duals."""
        model = self._padded_linear()
        inputs = torch.randn(3, 4)
        grad = torch.func.grad(lambda x: model(x).sum())(inputs)
        torch.testing.assert_close(grad, model.weight.sum(0).expand_as(inputs))
        jacobian = torch.func.jacrev(model)(inputs[0])
        torch.testing.assert_close(jacobian, model.weight)
        tangent = torch.randn_like(inputs)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(inputs, tangent)
            actual = torch.autograd.forward_ad.unpack_dual(model(dual)).tangent
        torch.testing.assert_close(actual, tangent @ model.weight.t())

    def test_padded_linear_batched_vjp(self) -> None:
        """Batched VJPs have no single destination for the weight gradient."""
        model = self._padded_linear()
        inputs = torch.randn(3, 4, requires_grad=True)
        vectors = torch.randn(2, 3, 5)
        dx, dw = torch.autograd.grad(model(inputs), (inputs, model.weight), vectors, is_grads_batched=True)
        torch.testing.assert_close(dx, vectors @ model.weight)
        expected = vectors.transpose(1, 2) @ inputs
        torch.testing.assert_close(dw, expected)
        output = model(inputs)
        mapped = torch.vmap(lambda v: torch.autograd.grad(output, model.weight, v)[0])(vectors)
        torch.testing.assert_close(mapped, expected)

    def test_padded_linear_saved_tensors_without_input_gradient(self) -> None:
        """Updating a weight unused by backward must not invalidate the graph."""
        model = self._padded_linear()
        inputs = torch.randn(3, 4)
        saved = []

        def pack(tensor):
            saved.append(tensor.shape)
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            model(inputs)
        self.assertEqual(saved, [inputs.shape])
        loss = model(inputs).sum()
        with torch.no_grad():
            model.weight.add_(1)
        loss.backward()
        torch.testing.assert_close(model.weight.grad, inputs.sum(0).expand_as(model.weight))

    def test_padded_linear_late_hook_preserves_unscaled_gradient(self) -> None:
        """Hooks registered after forward can retain a detached gradient across reduction."""
        model = self._padded_linear()
        inputs = torch.randn(3, 4, requires_grad=True)
        loss = model(inputs).sum()
        seen = []
        model.weight.register_hook(lambda grad: seen.append(grad.detach()))
        loss.backward()
        grad = model.weight.grad
        wire = model.weight._hp_gradient_buffer.reduce_input(grad, grad.dtype, 0.25)
        expected = inputs.sum(0).expand_as(model.weight)
        torch.testing.assert_close(seen[0], expected)
        torch.testing.assert_close(wire[:20].view_as(grad), expected * 0.25)
        torch.testing.assert_close(wire[20:], torch.zeros(4))

    def test_padded_linear_strided_input_uses_native_backward(self) -> None:
        """Avoid flattening non-contiguous activations into a different GEMM layout."""
        model = self._padded_linear()
        inputs = torch.randn(2, 3, 4, requires_grad=True).transpose(0, 1)
        buffer = model.weight._hp_gradient_buffer
        with patch.object(buffer, "request_output", wraps=buffer.request_output) as request:
            model(inputs).sum().backward()
        request.assert_not_called()
        torch.testing.assert_close(model.weight.grad, inputs.sum((0, 1)).expand_as(model.weight))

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

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_mtp_replacement_retains_layout_ownership(self, hif8_probe, mxfp8_probe) -> None:
        """Prepare quantized MTP projections without losing parameters or CP/SP layout validation."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("cp", "tp"),
                                rank_list=(0, 1, 2, 3), init_backend=False)
        for format_name, strategy_type in (("mxfp8", MXFP8LinearStrategy), ("hif8", HiFloat8LinearStrategy)):
            with self.subTest(format_name=format_name):
                model = MTPLayer(32, nn.Identity()).eval()
                source, weight = model.eh_proj, model.eh_proj.weight
                checkpoint = copy.deepcopy(model.state_dict())
                context = {"module_replacement_requests": (ModuleReplacementRequest(
                    ("eh_proj",), Linear,
                    kwargs={"weight_format": format_name, "act_format": format_name},
                ),)}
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
