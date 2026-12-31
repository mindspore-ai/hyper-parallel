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
"""CPU arithmetic checks for independently scheduled attention projections."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from torch.nn import functional as F

from hyper_parallel.components.modules import GatedMultiLatentAttention, KPoolSparseAttention, MultiLatentAttention
from hyper_parallel.components.modules.attention.gated_multi_latent_attention import (
    cp_gated_mla_backward_overlap as gated,
)
from hyper_parallel.components.modules.attention.multi_latent_attention import cp_mla_backward_overlap as mla
from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.models.deepseek_v41.components import vision_attention as vision
from hyper_parallel.models.module_build import prepare_model_components
from tests.ut.components.modules.test_deepseek_sparse_attention import _config
from tests.ut.components.modules.test_grouped_output_projection import _HiF8Ops, _PackedMXOps
from tests.ut.components.quantization.test_mxfp8_memory import PreparedWeight


def _context(path, fmt):
    return {"low_precision": LowPrecisionConfig(enabled=True, linear=[{
        "match": path, "weight_format": fmt, "act_format": fmt,
    }])}


def _prepared(module, fmt):
    name, quantizer, direction = module.quantized_parameter_specs()[0]
    assert direction == "row"
    strategy = module.strategy if name == "weight" else module.gate_projection.strategy
    if fmt == "mxfp8":
        quantizer._npu_ops = _PackedMXOps()
    else:
        for item in (strategy.input_quantizer, quantizer, strategy.grad_output_quantizer):
            item._npu_ops = _HiF8Ops()
    return {name: PreparedWeight.apply(getattr(module, name), quantizer)}


def _source(fmt):
    return Linear.from_shape(32, 96, bias=True, module_fqn="proj", context=_context("proj", fmt)).bfloat16()


def _input(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)


def _compare(actual, reference, *params):
    torch.testing.assert_close(actual, reference)
    grad = torch.randn_like(actual)
    expected = torch.autograd.grad(reference, params, grad)
    result = torch.autograd.grad(actual, params, grad)
    for left, right in zip(result, expected):
        torch.testing.assert_close(left, right, atol=0.125, rtol=0.02)


class TestAttentionProjection(unittest.TestCase):
    """Use identity quantization and single-rank communication doubles."""

    def setUp(self) -> None:
        """Keep the real native strategies while running their matrix products on CPU."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(147)
        for probe in ("validate_npu_runtime", "validate_hifloat8_runtime"):
            mock = patch("hyper_parallel.components.quantization.functional.linear_strategy_factory." + probe)
            mock.start()
            self.addCleanup(mock.stop)

    def test_family(self) -> None:
        """
        Feature: CP family selection.
        Description: Build each overlap member with a policy matching two managed projections.
        Expectation: Each wrapper keeps its precision rule, parameter names and preparation specs.
        """
        config = _config()
        config.hidden_size = config.kv_lora_rank = config.q_lora_rank = 64
        config.qk_nope_head_dim = config.qk_rope_head_dim = config.v_head_dim = 32
        config.rms_norm_eps = 1e-6
        for factory in (MultiLatentAttention, GatedMultiLatentAttention):
            with self.subTest(factory=factory):
                context = _context("attn.*_proj", "mxfp8")
                context["cp_size"] = 2
                layer = factory(config=config, module_fqn="attn", context=context, overlap=True)
                for name in ("kv_b_proj", "o_proj"):
                    module = getattr(layer, name)
                    self.assertEqual(module.quantized_parameter_specs()[0][0], "weight")
                    self.assertIn(name + ".weight", layer.state_dict())
                    self.assertEqual(module._hp_linear_rule, context["low_precision"].linear[0])
                    info = get_family_build_info(module)
                    self.assertIs(info.request.member_cls, type(module))
                    self.assertEqual(info.resolved.variant, "mxfp8")
                    self.assertIsNone(info.resolved.family.sharding)

    def test_cp_promotion_keeps_projection_schedule(self) -> None:
        """Feature: Nested Linear families during CP promotion.
        Description: Prepare a local attention with a two-rank CP context.
        Expectation: Scheduled projections reuse the original weights and precision selection.
        """
        config = _config()
        config.hidden_size = config.kv_lora_rank = config.q_lora_rank = 64
        config.qk_nope_head_dim = config.qk_rope_head_dim = config.v_head_dim = 32
        config.rms_norm_eps = 1e-6
        context = _context("attn.*_proj", "mxfp8")
        model = torch.nn.Module()
        model.attn = MultiLatentAttention(config=config, module_fqn="attn", context=context, overlap=True)
        source = model.attn
        model, _ = prepare_model_components(model, {**context, "cp_size": 2})
        for name, wrapper in (("kv_b_proj", mla.CPMLAKVLinear), ("o_proj", mla.CPMLAOutputLinear)):
            projection = getattr(model.attn, name)
            self.assertIsInstance(projection, wrapper)
            self.assertIs(projection.weight, getattr(source, name).weight)
            self.assertIs(get_family_build_info(projection).request.member_cls, wrapper)
            self.assertEqual(get_family_build_info(projection).resolved.variant, "mxfp8")

    def test_output(self) -> None:
        """
        Feature: CP output scheduling.
        Description: Exercise both gated and ordinary A2A projections.
        Expectation: Input, weight, bias and gate gradients match dense autograd.
        """
        for fmt in ("mxfp8", "hif8"):
            for impl in (mla, gated):
                with self.subTest(fmt=fmt, impl=impl.__name__), patch.object(
                    impl, "async_ulysses_seq_to_head_launch", lambda x, *_: SimpleNamespace(wait=lambda: x)
                ):
                    source = _source(fmt)
                    x = _input(2, 4, 2, 16)
                    inputs = x.flatten(2)
                    args = [x, source.weight, source.bias]
                    if impl is mla:
                        module = mla.CPMLAOutputLinear(source)
                        kwargs = {"mla_output_state": mla.MLAOutputProjectionState(None, 16)}
                    else:
                        module = gated.CPGatedMLAOutputLinear(source)
                        gate = _input(2, 4, 32)
                        inputs = inputs * gate
                        args.append(gate)
                        kwargs = {"mla_output_state": gated.GatedMLAOutputProjectionState(None, 16),
                                  "mla_output_gate": gate}
                    actual = torch.func.functional_call(module, _prepared(module, fmt), (x,), kwargs)
                    _compare(actual, F.linear(inputs, source.weight) + source.bias, *args)

    def test_gate_gradient_without_attention_gradient(self) -> None:
        """
        Feature: Train the gate when the attention output is detached.
        Description: Exercise direct and deferred gradient delivery with a pre-launched output exchange.
        Expectation: The gate receives its derivative once and no inverse attention exchange is launched.
        """
        for fmt in ("mxfp8", "hif8"):
            for deferred in (False, True):
                with self.subTest(fmt=fmt, deferred=deferred), patch.object(
                    gated, "async_ulysses_seq_to_head_launch",
                ) as launch:
                    module = gated.CPGatedMLAOutputLinear(_source(fmt))
                    module.weight.requires_grad_(False)
                    x = _input(2, 4, 2, 16).detach()
                    gate = _input(2, 4, 32)
                    handoff = gated.GatedMLAInputState(None, None, True) if deferred else None
                    state = gated.GatedMLAOutputProjectionState(None, 16, handoff, SimpleNamespace(wait=lambda: x))
                    result = torch.func.functional_call(module, _prepared(module, fmt), (x,), {
                        "mla_output_state": state, "mla_output_gate": gate.detach() if deferred else gate,
                    })
                    gradient = torch.randn_like(result)
                    result.backward(gradient)
                    expected = gradient.matmul(module.weight) * x.flatten(2)
                    if deferred:
                        self.assertIsNone(gate.grad)
                        torch.testing.assert_close(handoff.take_gradient(), expected)
                        self.assertIsNone(handoff.gradient)
                    else:
                        torch.testing.assert_close(gate.grad, expected)
                    launch.assert_not_called()

    def test_output_strategy_order(self) -> None:
        """
        Feature: CP MLA output projection with and without communication overlap.
        Description: Record strategy products and collective boundaries on both paths.
        Expectation: Only the scheduled path overlaps the inverse A2A with wgrad.
        """
        events = []

        def launch(tensor, *_):
            events.append("launch")

            def wait():
                events.append("wait")
                return tensor.detach()

            return SimpleNamespace(wait=wait)

        for overlap in (False, True):
            with self.subTest(overlap=overlap):
                events.clear()
                module = mla.CPMLAOutputLinear(_source("mxfp8"))
                strategy = module.strategy
                matmul = strategy.matmul

                def record(*args, **kwargs):
                    events.append(kwargs["layout"])
                    return matmul(*args, **kwargs)

                x = _input(2, 4, 2, 16)
                inputs = x if overlap else x.flatten(2)
                state = mla.MLAOutputProjectionState(None, 16) if overlap else None
                with patch.object(mla, "async_ulysses_seq_to_head_launch", launch), patch.object(
                    strategy, "matmul", record
                ), patch.object(strategy, "quantize_grad_output", wraps=strategy.quantize_grad_output) as quantize:
                    actual = torch.func.functional_call(
                        module, _prepared(module, "mxfp8"), (inputs,), {"mla_output_state": state},
                    )
                    expected = F.linear(x.flatten(2), module.weight) + module.bias
                    _compare(actual, expected, x, module.weight, module.bias)
                    quantize.assert_called_once()
                if overlap:
                    self.assertEqual(events, ["launch", "wait", "NT", "NN", "launch", "TN", "wait"])
                else:
                    self.assertEqual(events, ["NT", "NN", "TN"])

    def test_latent(self) -> None:
        """
        Feature: Selected KV heads.
        Description: Schedule a latent reduction or directly project the middle head.
        Expectation: The shared gradient is preserved and only the selected rows receive gradients.
        """
        events = []

        def reduce(receive, send, **kwargs):
            self.assertTrue(kwargs["async_op"])
            events.append("launch")

            def wait():
                events.append("wait")
                receive.copy_(send)

            return SimpleNamespace(wait=wait)

        for fmt in ("mxfp8", "hif8"):
            for scheduled in (False, True):
                with self.subTest(fmt=fmt, scheduled=scheduled), patch.object(
                    mla.dist, "reduce_scatter_tensor", reduce,
                ):
                    events.clear()
                    module = mla.CPMLAKVLinear(_source(fmt), 32)
                    payload = _input(2, 4, 40)
                    kwargs = {"mla_head_range": (1, 2)}
                    x = payload[..., :32]
                    if scheduled:
                        kwargs.update(mla_gathered=payload.detach(),
                                      mla_cp_mesh=SimpleNamespace(size=lambda: 1, get_group=lambda: None))
                    result = torch.func.functional_call(module, _prepared(module, fmt),
                                                        (payload if scheduled else x,), kwargs)
                    ref = F.linear(x, module.weight[32:64]) + module.bias[32:64]
                    if scheduled:
                        result = torch.cat(result, -1)
                        ref = torch.cat((ref, payload[..., 32:]), -1)
                    matmul = module.strategy.matmul

                    def record(*args, **kwargs):
                        events.append(kwargs["layout"])
                        return matmul(*args, **kwargs)

                    with patch.object(module.strategy, "matmul", record):
                        _compare(result, ref, payload, module.weight, module.bias)
                    expected = ["NN", "launch", "TN", "wait"] if scheduled else ["NN", "TN"]
                    self.assertEqual(events, expected)

    def test_kv_full_projection(self) -> None:
        """
        Feature: Expanded KV projection without head selection.
        Description: Run both precision strategies with the full managed parameter.
        Expectation: All heads and gradients match a dense projection without communication.
        """
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt):
                module = mla.CPMLAKVLinear(_source(fmt), 32)
                latent = _input(2, 4, 32)
                result = torch.func.functional_call(module, _prepared(module, fmt), (latent,))
                reference = F.linear(latent, module.weight) + module.bias
                _compare(result, reference, latent, module.weight, module.bias)

    def test_refreshed_slice(self) -> None:
        """
        Feature: Selected head weight lifetime.
        Description: Release forward buffers and install a different column payload before backward.
        Expectation: The forward rows are freed and dgrad reads the newly gathered middle head.
        """
        module = mla.CPMLAKVLinear(_source("mxfp8"), 32)
        prepared = _prepared(module, "mxfp8")
        weight = prepared["weight"]
        x = _input(2, 4, 32)
        output = torch.func.functional_call(module, prepared, (x,), {"mla_head_range": (1, 2)})
        row = weakref.ref(weight.row_data)
        weight.row_data = weight.row_scale = None
        self.assertIsNone(row())
        weight.col_data = torch.zeros_like(weight.col_data)
        weight.col_data[32:64].fill_(1)
        weight.col_scale = weight.col_scale.clone()
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 32))
        self.assertEqual(module.weight.grad.shape, module.weight.shape)

    def test_encoder(self) -> None:
        """
        Feature: Vision attention split QKV.
        Description: Run V, K and Q in transfer order with identity rotary and transfers.
        Expectation: The original fused parameter receives the three gradients in checkpoint order.
        """
        def launch(value, tensor, state, **kwargs):
            state.sent = value
            return tensor

        def finish(query, state, **kwargs):
            return query, state.key.sent, state.value.sent

        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt), patch.object(vision, "launch_input_a2a", launch), patch.object(
                vision, "finish_qkv_inputs", finish
            ), patch.object(vision, "_apply_vision_rotary", lambda tensor, *_: tensor):
                module = vision.deepseek_v41_vision_attention(
                    hidden_size=32, num_attention_heads=2, module_fqn="attn", context=_context("attn.wqkv", fmt),
                ).wqkv.bfloat16()
                x = _input(8, 32)
                result = torch.func.functional_call(module, _prepared(module, fmt), (x,), {
                    "context": SimpleNamespace(cp_mesh=None), "heads": 2,
                })
                output = torch.cat([part.flatten(1) for part in result], -1)
                _compare(output, F.linear(x, module.weight) + module.bias, x, module.weight, module.bias)

    def test_encoder_refreshed_weight(self) -> None:
        """
        Feature: Encoder QKV weight lifetime.
        Description: Drop forward buffers and replace each column block with a distinct value.
        Expectation: Each block computes its input gradient from the new fused weight.
        """
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt):
                module = vision._EncoderQKVLinear(_source(fmt))
                weight = _prepared(module, fmt)["weight"]
                inputs = [_input(8, 32) for _ in range(3)]
                outputs = [
                    vision._EncoderQKVProjection.apply(x, weight, module.strategy, index)
                    for index, x in enumerate(inputs)
                ]
                weight.row_data = weight.row_scale = None
                weight.col_data = torch.empty_like(weight.col_data)
                for index, block in enumerate(weight.col_data.chunk(3)):
                    block.fill_(index + 1)
                sum(output.sum() for output in outputs).backward()
                for index, x in enumerate(inputs):
                    torch.testing.assert_close(x.grad, torch.full_like(x, 32 * (index + 1)))

    def test_raw_gate(self) -> None:
        """
        Feature: KPool raw parameter policy.
        Description: Prepare a gate selected by its parameter path.
        Expectation: Its checkpoint key stays flat and the backbone stays detached.
        """
        config = _config()
        config.index_head_dim = config.hidden_size = 32
        config.qk_rope_head_dim = 0
        config.index_kpool = 4
        config.index_kpool_always_select_tail = True
        config.rms_norm_eps = 1e-6
        name = "index_kpool_compress_gate"
        for fmt in ("mxfp8", "hif8"):
            with self.subTest(fmt=fmt):
                indexer = KPoolSparseAttention(config=config, layer_idx=0, module_fqn="attn",
                                               context=_context("attn.indexer." + name, fmt)).indexer.bfloat16()
                self.assertIn(name, indexer.state_dict())
                hidden = _input(2, 4, 32)
                weight = getattr(indexer, name)
                with patch.object(indexer, "forward", indexer.project_key, create=True):
                    _, output = torch.func.functional_call(indexer, _prepared(indexer, fmt), (hidden,))
                self.assertIsNone(torch.autograd.grad(output.sum(), hidden, allow_unused=True, retain_graph=True)[0])
                _compare(output, F.linear(hidden.detach(), weight), weight)
