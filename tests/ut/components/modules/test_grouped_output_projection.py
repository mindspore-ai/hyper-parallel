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
"""CSA2 grouped output precision selection and flat-weight autograd contracts."""

from contextlib import ExitStack
from typing import Any
import unittest
from unittest.mock import patch
import weakref

import torch
from torch import nn

from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.linear import Linear, LowPrecisionLinear
from hyper_parallel.components.quantization.functional.base_gmm_func import _GroupedLinearFunction
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.tensor import MXFP8Tensor
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41DSpark
from hyper_parallel.models.module_build import prepare_model_components
from tests.ut.auto_models.models.deepseek_v41.test_dspark import _small_config
from tests.ut.components.modules.test_linear_construction import _csa_config
from tests.ut.components.quantization.test_memory_contracts import IdentityOps
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps, PreparedWeight


class _PackedMXOps(IdentityMXOps):
    """Keep floating data while producing the production paired-scale geometry."""

    @staticmethod
    def dynamic_mx_quant_dual_axis(tensor: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Produce real weight scale shapes with unrounded computation payloads."""
        del kwargs
        shapes = MXFP8Tensor.physical_shapes(tensor.shape)
        return (tensor.detach().clone(), torch.ones(shapes[1], dtype=torch.uint8),
                tensor.detach().clone(), torch.ones(shapes[3], dtype=torch.uint8))


class _HiF8Ops(IdentityOps):
    """Exercise the actual HiF8 quantizer using identity CPU arithmetic."""

    quant_dtype = torch.float32

    @staticmethod
    def dynamic_quant(tensor: torch.Tensor, *, quant_mode: str, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """Return floating payloads with tensorwise or groupwise unit scales."""
        del kwargs
        size = tensor.shape[0] if quant_mode == "pertoken" else 1
        return tensor.detach().clone(), torch.ones(size, dtype=torch.float32)


def _policy(fmt: str) -> LowPrecisionConfig:
    return LowPrecisionConfig(enabled=True, linear=[{
        "match": "attn.o_a_proj", "weight_format": fmt, "act_format": fmt,
    }])


def _projection(fmt: str, rank: int = 32, groups: int = 3) -> LowPrecisionLinear:
    """Keep real strategy selection and inject only native device operations."""
    with patch("hyper_parallel.components.quantization.functional.strategy_factory.validate_npu_gmm_runtime"), \
            patch("hyper_parallel.components.quantization.functional.strategy_factory.validate_hifloat8_gmm_runtime"):
        module = Linear.from_shape(32, groups * rank, bias=False, num_groups=groups, dtype=torch.bfloat16,
                                   module_fqn="attn.o_a_proj", context={"low_precision": _policy(fmt)})
    _inject_cpu_ops(module, fmt)
    return module


def _inject_cpu_ops(module, fmt):
    if fmt == "mxfp8":
        module.quantized_parameter_specs()[0][1]._npu_ops = _PackedMXOps()  # pylint: disable=protected-access
    else:
        for quantizer in (module.strategy.input_quantizer, module.quantized_parameter_specs()[0][1],
                          module.strategy.grad_output_quantizer):
            quantizer._npu_ops = _HiF8Ops()  # pylint: disable=protected-access


class TestGroupedLinearConstruction(unittest.TestCase):
    """Validate precision dispatch, grouping, gradients and stable parameter sources."""

    def setUp(self) -> None:
        """Keep random fixtures deterministic without changing caller RNG state."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(43)

    def test_context_rule_reaches_csa_and_model_validation(self) -> None:
        """
        Feature: Native CSA precision rules.
        Description: Build both formats through the enclosing family context.
        Expectation: The grouped projection records its rule and passes model validation.
        """
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt), ExitStack() as stack:
                for probe in ("validate_npu_gmm_runtime", "validate_hifloat8_gmm_runtime"):
                    stack.enter_context(patch(
                        "hyper_parallel.components.quantization.functional.strategy_factory." + probe))
                config = _csa_config()
                config.o_lora_rank = 32
                policy = _policy(fmt)
                model = nn.Module()
                model.attn = CompressedSparseAttention2(
                    config=config, module_fqn="attn", context={"low_precision": policy})
                projection = model.attn.o_a_proj
                self.assertIsInstance(projection, LowPrecisionLinear)
                self.assertEqual(projection._hp_linear_rule, policy.linear[0])  # pylint: disable=protected-access
                self.assertEqual(projection.weight.shape, (64, 32))
                self.assertEqual(projection.quantized_parameter_specs()[0][2], "row")
                prepare_model_components(model, {"low_precision": policy})
                self.assertIs(type(model.attn.o_b_proj), nn.Linear)

    def test_plain_forward_gradients_and_source_adoption(self) -> None:
        """
        Feature: Grouped source adoption.
        Description: Compare BMM outputs and gradients with independent grouped products.
        Expectation: Weights, modes, checkpoint keys and derivatives are preserved.
        """
        source = nn.Linear(5, 21, bias=False, dtype=torch.float64).eval()
        module = Linear.from_linear(source, num_groups=3)
        self.assertIs(module.weight, source.weight)
        self.assertFalse(module.training)
        self.assertIs(type(module), Linear)
        self.assertEqual(list(module.state_dict()), ["weight"])
        inputs = torch.randn(2, 4, 3, 5, dtype=torch.float64, requires_grad=True)
        actual = module(inputs)
        expected = torch.einsum("bsgk,grk->bsgr", inputs, source.weight.reshape(3, 7, 5))
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual.square().sum(), (inputs, source.weight), retain_graph=True)
        expected_grads = torch.autograd.grad(expected.square().sum(), (inputs, source.weight))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)
        self.assertIs(Linear.from_linear(module, num_groups=3), module)

    def test_adopt_grouped_precision(self) -> None:
        """
        Feature: Grouped Linear conversion.
        Description: Resolve a precision policy for an existing ordinary or grouped Linear.
        Expectation: Conversion preserves source parameters and training mode without reinitialization.
        """
        source = nn.Linear(32, 96, bias=False).eval()
        grouped = Linear.from_linear(source, num_groups=3)
        context = {"low_precision": _policy("mxfp8")}
        with patch("hyper_parallel.components.quantization.functional.strategy_factory.validate_npu_gmm_runtime"):
            for original in (source, grouped):
                converted = Linear.from_linear(original, num_groups=3, module_fqn="attn.o_a_proj", context=context)
                self.assertIsInstance(converted, LowPrecisionLinear)
                self.assertIs(converted.weight, source.weight)
                self.assertEqual(converted.num_groups, 3)
                self.assertFalse(converted.training)
                self.assertIs(Linear.from_linear(converted, num_groups=3), converted)
        with self.assertRaisesRegex(ValueError, "group count"):
            Linear.from_linear(grouped, num_groups=2)

    def test_group_contract(self) -> None:
        """
        Feature: Grouped Linear construction.
        Description: Check invalid group counts, bias and mixed input/weight dtypes.
        Expectation: Groups are explicit, bias-free and projected in activation dtype.
        """
        for count in (0, -1, 3, True, 2.0):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_groups"):
                Linear.from_shape(4, 8, bias=False, num_groups=count)
        with self.assertRaisesRegex(ValueError, "bias"):
            Linear.from_shape(4, 8, num_groups=2)
        module = Linear.from_shape(4, 8, bias=False, num_groups=2)
        x = torch.randn(1, 2, 3, 2, 4, dtype=torch.bfloat16)
        expected = torch.einsum("bsjgd,grd->bsjgr", x, module.weight.view(2, 4, 4).to(x.dtype))
        torch.testing.assert_close(module(x), expected)

    def test_low_precision_forward_backward_and_empty_inputs(self) -> None:
        """
        Feature: Grouped low-precision autograd.
        Description: Run both format strategies with empty inputs and frozen operands.
        Expectation: Outputs and flat parameter gradients agree with CPU reference products.
        """
        for fmt in ("mxfp8", "hif8"):
            for needs in ((True, True), (True, False), (False, True)):
                for tokens in (0, 4):
                    with self.subTest(fmt=fmt, needs=needs, tokens=tokens):
                        module = _projection(fmt)
                        module.weight.requires_grad_(needs[1])
                        inputs = torch.randn(2, tokens, 3, 32, dtype=torch.bfloat16, requires_grad=needs[0])
                        prepared = PreparedWeight.apply(module.weight, module.quantized_parameter_specs()[0][1])
                        actual = torch.func.functional_call(module, {"weight": prepared}, (inputs,))
                        expected = torch.stack([
                            inputs[..., group, :] @ module.weight.reshape(3, 32, 32)[group].T
                            for group in range(3)], dim=-2)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        parameters = tuple(value for value in (inputs, module.weight) if value.requires_grad)
                        gradient = torch.randn_like(actual)
                        actual_grads = torch.autograd.grad(actual, parameters, gradient)
                        expected_grads = torch.autograd.grad(expected, parameters, gradient)
                        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
                            torch.testing.assert_close(actual_grad, expected_grad, rtol=0.02, atol=0.02)

    def test_flat_grouped_linear_offsets(self) -> None:
        """
        Feature: Flat weights on the shared GroupedLinear entry.
        Description: Use unequal token counts, cumulative offsets and a malformed group count.
        Expectation: The gradient is flat and incomplete groups fail before the kernel runs.
        """
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt):
                module = _projection(fmt)
                weight = PreparedWeight.apply(module.weight, module.quantized_parameter_specs()[0][1])
                x = torch.randn(6, 32, dtype=torch.bfloat16, requires_grad=True)
                result = _GroupedLinearFunction.apply(x, weight, torch.tensor([1, 3, 6]), module.strategy, 0)
                reference = torch.cat([tokens @ matrix.T for tokens, matrix in zip(
                    x.split((1, 2, 3)), module.weight.view(3, 32, 32),
                )])
                torch.testing.assert_close(result, reference)
                gradient = torch.randn_like(result)
                params = (x, module.weight)
                for actual, expected in zip(torch.autograd.grad(result, params, gradient),
                                            torch.autograd.grad(reference, params, gradient)):
                    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
                with self.assertRaisesRegex(ValueError, "divisible"):
                    _GroupedLinearFunction.apply(x, weight, torch.arange(5), module.strategy, 0)

    def test_grouped_view_preserves_source(self) -> None:
        """
        Feature: Directional views of flat weights.
        Description: Select both directions independently from each supported format.
        Expectation: Only requested buffers are exposed and HiF8 shares the original scale across groups.
        """
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt):
                module = _projection(fmt)
                source = module.quantized_parameter_specs()[0][1].quantize_parameter(module.weight)
                buffers = (source.row_data, source.row_scale, source.col_data, source.col_scale)
                if fmt == "hif8":
                    source.row_scale.fill_(3)
                    source.col_scale.fill_(3)
                row = source.grouped_view(3, rowwise=True)
                col = source.grouped_view(3, rowwise=False)
                self.assertIsNone(row.col_data)
                self.assertIsNone(col.row_data)
                torch.testing.assert_close(row.row_data, source.row_data.view(3, 32, 32))
                torch.testing.assert_close(col.col_data, source.col_data.view(3, 32, 32))
                after = (source.row_data, source.row_scale, source.col_data, source.col_scale)
                for original, current in zip(buffers, after):
                    self.assertIs(original, current)
                if fmt == "hif8":
                    torch.testing.assert_close(row.row_scale, torch.full((3,), 3.0))
                    torch.testing.assert_close(col.col_scale, torch.full((3,), 3.0))
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    source.grouped_view(0, rowwise=True)

    def test_mx_scale_groups_and_live_weight_recovery(self) -> None:
        """
        Feature: Grouped weight payload lifecycle.
        Description: Inspect odd and even scale groups and simulate FSDP buffer replacement.
        Expectation: Scales remain independent and backward uses current gathered buffers.
        """
        for rank in (32, 64, 96):
            with self.subTest(rank=rank):
                module = _projection("mxfp8", rank=rank)
                quantizer = module.quantized_parameter_specs()[0][1]
                source = quantizer.quantize_parameter(module.weight)
                blocks = torch.arange((3 * rank + 63) // 64 * 2).reshape(-1, 2)
                source.col_scale.copy_(blocks[:, None, :].expand_as(source.col_scale))
                grouped = source.grouped_view(3, rowwise=False)
                for group in range(3):
                    slots = grouped.col_scale[group, :, 0, :].reshape(-1)[:rank // 32]
                    expected = torch.arange(group * rank // 32, (group + 1) * rank // 32, dtype=slots.dtype)
                    torch.testing.assert_close(slots, expected)
                self.assertEqual(grouped.shape, (3, rank, 32))
                if rank % 64:
                    padding = grouped.col_scale[:, -1, :, 1]
                    torch.testing.assert_close(padding, torch.zeros_like(padding))

        module = _projection("mxfp8")
        inputs = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
        prepared = PreparedWeight.apply(module.weight, module.quantized_parameter_specs()[0][1])
        output = torch.func.functional_call(module, {"weight": prepared}, (inputs,))
        payload_ref = weakref.ref(prepared.row_data)
        # Simulate forward reshard followed by backward all-gather into new buffers.
        payloads = {name: getattr(prepared, name).clone() for name in prepared.fsdp_payload_names}
        for name in prepared.fsdp_payload_names:
            setattr(prepared, name, None)
        self.assertIsNone(payload_ref())
        for name, payload in payloads.items():
            setattr(prepared, name, payload)
        # A different column payload catches accidental reuse of the forward data.
        prepared.col_data.fill_(1)
        output.sum().backward()
        expected = torch.full_like(inputs, 32)
        torch.testing.assert_close(inputs.grad, expected, rtol=0.02, atol=0.02)
        self.assertEqual(module.weight.grad.shape, module.weight.shape)

    def test_attention_calls_grouped_projection_forward(self) -> None:
        """
        Feature: CSA2 output projection integration.
        Description: Exercise the attention output stage with a selected low-precision child.
        Expectation: The child's forward receives grouped activations and gradients reach its weight.
        """
        config = _csa_config()
        config.o_lora_rank = 32
        attention = CompressedSparseAttention2(config=config).to(dtype=torch.bfloat16)
        attention.o_a_proj = _projection("mxfp8", groups=2)
        inputs = torch.randn(2, 4, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        prepared = PreparedWeight.apply(attention.o_a_proj.weight, attention.o_a_proj.quantized_parameter_specs()[0][1])
        class OutputStage(nn.Module):
            """Expose the output stage to functional parameter substitution."""

            def __init__(self) -> None:
                super().__init__()
                self.attention = attention

            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                """Run only the attention output stage for the supplied activations."""
                rope = hidden.new_empty((*hidden.shape[:2], 0))
                return self.attention._project_output(hidden, rope, rope, *hidden.shape[:2])

        with patch.object(attention.o_a_proj, "forward", wraps=attention.o_a_proj.forward) as forward:
            actual = torch.func.functional_call(OutputStage(), {"attention.o_a_proj.weight": prepared}, (inputs,))
            forward.assert_called_once()
        expected_grouped = torch.stack([
            inputs[..., group, :] @ attention.o_a_proj.weight.reshape(2, 32, 32)[group].T
            for group in range(2)], dim=-2)
        expected = attention.o_b_proj(expected_grouped.reshape(2, 4, 64))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gradient = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, (inputs, attention.o_a_proj.weight), gradient)
        expected_grads = torch.autograd.grad(expected, (inputs, attention.o_a_proj.weight), gradient)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0.02, atol=0.02)

    def test_local_tp_groups_and_unprepared_weight_error(self) -> None:
        """
        Feature: Grouped shape and preparation contracts.
        Description: Simulate a local TP group shard and exercise invalid inputs.
        Expectation: Local shapes work and invalid or unprepared weights fail clearly.
        """
        module = Linear.from_shape(5, 42, bias=False, num_groups=6)
        local_weight = module.weight[:21].detach().clone()
        inputs = torch.randn(2, 3, 5)
        actual = torch.func.functional_call(module, {"weight": local_weight}, (inputs,))
        expected = torch.stack([inputs[:, group] @ local_weight.reshape(3, 7, 5)[group].T
                                for group in range(3)], dim=1)
        torch.testing.assert_close(actual, expected)
        low = _projection("hif8")
        with self.assertRaisesRegex(TypeError, "prepare_quantized_parameters"):
            low(torch.randn(2, 3, 32, dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError, "local_groups"):
            module(torch.randn(2, 4, 5))
        with patch("hyper_parallel.components.quantization.functional.strategy_factory.validate_npu_gmm_runtime"):
            with self.assertRaisesRegex(ValueError, "aligned"):
                Linear.from_shape(32, 48, bias=False, num_groups=3, module_fqn="attn.o_a_proj",
                                  context={"low_precision": _policy("mxfp8")})

    def test_dspark_stage_policy_and_block_gradients(self) -> None:
        """
        Feature: DSpark stage-specific precision.
        Description: Select only the second stage and compare grouped GMM to the original draft einsum.
        Expectation: Draft block order, flat weight gradients and checkpoint names are preserved.
        """
        config = _small_config()
        config.v41_dspark_depth = 2
        config.o_lora_rank = 32
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt), ExitStack() as stack:
                for probe in ("validate_npu_gmm_runtime", "validate_hifloat8_gmm_runtime"):
                    stack.enter_context(patch(
                        "hyper_parallel.components.quantization.functional.strategy_factory." + probe))
                policy = LowPrecisionConfig(enabled=True, linear=[{
                    "match": "dspark.stages.1.self_attn.wo_a", "weight_format": fmt, "act_format": fmt,
                }])
                model = nn.Module()
                model.dspark = DeepseekV41DSpark(
                    config, nn.Identity, nn.Identity(), context={"low_precision": policy}, module_fqn="dspark",
                )
                prepare_model_components(model, {"low_precision": policy})
                first, second = model.dspark.stages
                self.assertIs(type(first.self_attn.wo_a), Linear)
                module = second.self_attn.wo_a
                self.assertIsInstance(module, LowPrecisionLinear)
                self.assertIn("dspark.stages.1.self_attn.wo_a.weight", model.state_dict())
                module.bfloat16()
                _inject_cpu_ops(module, fmt)
                inputs = torch.randn(2, 4, 3, 2, 32, dtype=torch.bfloat16, requires_grad=True)
                prepared = PreparedWeight.apply(module.weight, module.quantized_parameter_specs()[0][1])
                actual = torch.func.functional_call(module, {"weight": prepared}, (inputs,))
                expected = torch.einsum("bsjgd,grd->bsjgr", inputs, module.weight.view(2, 32, 32))
                torch.testing.assert_close(actual, expected)
                grad = torch.randn_like(actual)
                grads = torch.autograd.grad(actual, (inputs, module.weight), grad)
                reference = torch.autograd.grad(expected, (inputs, module.weight), grad)
                for value, target in zip(grads, reference):
                    torch.testing.assert_close(value, target, rtol=0.02, atol=0.02)
