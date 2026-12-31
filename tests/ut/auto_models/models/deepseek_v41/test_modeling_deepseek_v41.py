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
# =====================================================================
"""CPU tests for DeepSeek-V4.1 model-owned shared-expert semantics."""
# pylint: disable=wrong-import-position

import copy
import json
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import torch
import yaml

from torch.nn import functional

try:
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4MLP
except ImportError as exc:
    raise unittest.SkipTest(f"DeepSeek-V4 Transformers dependency unavailable: {exc}") from exc

from hyper_parallel.components.modules import CompressedSparseAttention2
from hyper_parallel.components.modules.attention.compressed_sparse_attention2 import (
    compressed_sparse_attention2_family as csa2_family,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import deepseek_v41_ep_compute_fn
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41Model,
    DeepseekV41MoE,
)
from tests.common.engram_family import small_config
from tests.common.rms_norm_reference import rms_norm_reference


def _config(*, swiglu_limit: float = 1.5) -> DeepseekV4Config:
    """Build a tiny real backbone without Engram assets or compressed attention."""
    config = DeepseekV4Config(  # pylint: disable=unexpected-keyword-arg
        vocab_size=32, hidden_size=16, moe_intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=1, head_dim=8, q_lora_rank=8,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        layer_types=["sliding_attention"], mlp_layer_types=["moe"],
        swiglu_limit=swiglu_limit, sliding_window=4, o_groups=2, o_lora_rank=4,
        index_n_heads=2, index_head_dim=4, index_topk=2, partial_rotary_factor=0.5,
    )
    config.v41_compress_ratios = [0]
    config.v41_kv_source_layer_ids = []
    config.v41_index_source_layer_ids = []
    config.v41_engram_assets_path = "unused-engram-assets.json"
    config.v41_vision_hidden_size = 16
    config.v41_vision_intermediate_size = 24
    config.v41_vision_patch_size = 2
    config.v41_vision_num_attention_heads = 2
    config.v41_vision_rope_theta = 10000.0
    config.v41_vision_num_hidden_layers = 1
    config.v41_vision_downsample_ratio = 1
    return config


def _shared_expert(config: DeepseekV4Config) -> torch.nn.Module:
    """Construct shared projections with the same family options as the decoder."""
    return DeepseekV41MoE(config, context=None).shared_experts


def _native_shared_oracle(module: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Express released Expert.forward independently of the shared expert."""
    gate = functional.linear(  # pylint: disable=not-callable
        states, module.gate_proj.weight, module.gate_proj.bias,
    ).float()
    up = functional.linear(  # pylint: disable=not-callable
        states, module.up_proj.weight, module.up_proj.bias,
    ).float()
    # Match the packed projection strides for bitwise CPU gradient comparisons.
    gate, up = torch.cat((gate, up), dim=-1).chunk(2, dim=-1)
    if module.limit > 0:
        up = torch.clamp(up, min=-module.limit, max=module.limit)
        gate = torch.clamp(gate, max=module.limit)
    intermediate = (functional.silu(gate) * up).to(states.dtype)
    return functional.linear(  # pylint: disable=not-callable
        intermediate, module.down_proj.weight, module.down_proj.bias,
    )


class TestV41SharedExpert(unittest.TestCase):
    """Check activation precision, autograd, state compatibility, and entry points."""

    def setUp(self) -> None:
        """Exercise model orchestration on CPU with a differentiable norm kernel stand-in."""
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)

    def test_natural_document_compressor_matches_separate_documents(self) -> None:
        """Preserve pooling and RoPE across odd document boundaries.

        Feature: Natural-document compression with the current V4.1 RoPE entry.
        Description: Compare a packed compressor against independent document calls.
        Expectation: Both compressed banks and input/parameter gradients agree.
        """
        torch.manual_seed(1250)
        config = _config()
        config.v41_compress_ratios = [2]
        config.v41_kv_source_layer_ids = [0]
        module = CompressedSparseAttention2(config=config, layer_idx=0).compressor
        reference = copy.deepcopy(module)
        hidden = torch.randn(1, 8, 16, requires_grad=True)
        separate_hidden = hidden.detach().clone().requires_grad_()
        angles = torch.randn(1, 8, 2)
        embeddings = (angles.cos(), angles.sin())
        packed = SharedCompressedPackedSequence(torch.tensor([0, 3, 8]), 0, 8, 8)
        plan = packed.block_plan(2)
        actual = module(hidden, packed.compressed_positions(plan, embeddings), block_plan=plan)
        documents = [reference(separate_hidden[:, start:end],
                               tuple(value[:, start:end] for value in embeddings))
                     for start, end in ((0, 3), (3, 8))]
        expected = tuple(torch.cat([document[index] for document in documents], dim=1)
                         for index in range(2))
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target)
        sum(value.square().sum() for value in actual).backward()
        sum(value.square().sum() for value in expected).backward()
        torch.testing.assert_close(hidden.grad, separate_hidden.grad)
        for parameter, target in zip(module.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, target.grad)

    def test_router_aux_does_not_seed_padding_attention_gradients(self) -> None:
        """The routed FFN must not seed gradients on an isolated all-zero padding document."""
        torch.manual_seed(237)
        config = _config()
        config.pad_token_id = 2
        config.router_aux_loss_coef = config.moe_aux_loss_coeff = 0.0001
        config.hc_mult = 4
        config.hc_sinkhorn_iters = 20
        with patch("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                   mock_open(read_data='{"layer_ids": []}')):
            model = DeepseekV41Model(config)
        ids = torch.tensor([[1, 4, 8, 9, 11, 2, 2, 2]])
        packed = SharedCompressedPackedSequence(torch.tensor([0, 5, 8], dtype=torch.int32), 0, 8, 8)
        gradients = []

        def capture(module, args, output):
            del module, args
            output[0].register_hook(gradients.append)

        handle = model.layers[0].self_attn.register_forward_hook(capture)
        try:
            output = model(input_ids=ids, packed_seq_params=packed, router_token_mask=ids != 2)
            output.last_hidden_state[:, :5].square().sum().backward()
        finally:
            handle.remove()
        self.assertEqual(len(gradients), 1)
        self.assertGreater(gradients[0][:, :5].count_nonzero().item(), 0)
        self.assertEqual(gradients[0][:, 5:].count_nonzero().item(), 0)

    def test_shifted_mhc_preserves_dspark_targets_and_backbone_gradients(self) -> None:
        """The deferred FFN residual must reach the detached drafter targets and backbone gradients."""
        torch.manual_seed(94)
        config = _config()
        config.num_hidden_layers = 2
        config.layer_types = ["sliding_attention"] * 2
        config.mlp_layer_types = ["moe"] * 2
        config.v41_compress_ratios = [0, 0]
        config.v41_dspark_target_layer_ids = [0, 1]
        config.router_aux_loss_coef = 0.1
        config.hc_mult = 4
        config.hc_sinkhorn_iters = 20
        with patch(
                "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                mock_open(read_data='{"layer_ids": []}')):
            model = DeepseekV41Model(config)
        input_ids = torch.tensor([[1, 2, 3, 4]])
        packed = SharedCompressedPackedSequence(
            cu_seq_lens=torch.tensor([0, 1, 4], dtype=torch.int32),
            local_query_start=0,
            local_query_length=4,
            global_sequence_length=4,
        )

        output = model(input_ids=input_ids, packed_seq_params=packed).last_hidden_state
        self.assertEqual(len(model.dspark_target_hiddens), 2)
        for target in model.dspark_target_hiddens:
            self.assertFalse(target.requires_grad)
        self.assertFalse(model.dspark_inputs_embeds.requires_grad)
        output.square().sum().backward()
        self.assertIsNotNone(model.layers[0].ffn_hc.fn.grad)

    def test_forward_and_backward_match_native_formula(self) -> None:
        """FP32/BF16, positive/nonpositive limits, and empty inputs retain parity."""
        for dtype, limit, shape in product(
                (torch.float32, torch.bfloat16), (-1.0, 0.0, 1.5, 10.0),
                ((3, 16), (2, 3, 16), (0, 16))):
            with self.subTest(dtype=dtype, limit=limit, shape=shape):
                torch.manual_seed(82)
                config = _config()
                config.swiglu_limit = limit
                shared = DeepseekV4MLP(config).to(dtype=dtype)
                for parameter in shared.parameters():
                    torch.nn.init.normal_(parameter)
                reference = copy.deepcopy(shared)
                shared = _shared_expert(config).to(dtype=dtype)
                shared.load_state_dict(reference.state_dict())
                states = torch.randn(shape, dtype=dtype, requires_grad=True)
                expected_states = states.detach().clone().requires_grad_()
                actual = shared(states)
                expected = _native_shared_oracle(reference, expected_states)
                upstream = torch.randn_like(actual)
                (actual * upstream).sum().backward()
                (expected * upstream).sum().backward()
                self.assertEqual(actual.dtype, dtype)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(states.grad, expected_states.grad, rtol=0, atol=0)
                for parameter, expected_parameter in zip(shared.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)

    def test_bfloat16_rounds_after_swiglu(self) -> None:
        """A scalar witness distinguishes native FP32 activation from the HF path."""
        config = SimpleNamespace(
            hidden_size=1, intermediate_size=1, mlp_bias=False, hidden_act="silu", swiglu_limit=10.0,
        )
        shared = DeepseekV4MLP(config).to(dtype=torch.bfloat16)
        with torch.no_grad():
            shared.gate_proj.weight.fill_(2.421875)
            shared.up_proj.weight.fill_(-4.40625)
            shared.down_proj.weight.fill_(1.0)
        states = torch.ones(1, 1, dtype=torch.bfloat16)
        old_result = shared(states)
        config = _config()
        config.hidden_size = config.moe_intermediate_size = 1
        config.swiglu_limit = 10.0
        reference = shared
        shared = _shared_expert(config).to(dtype=torch.bfloat16)
        shared.load_state_dict(reference.state_dict())
        self.assertEqual(shared(states).item(), -9.8125)
        self.assertNotEqual(shared(states).item(), old_result.item())

    def test_down_projection_receives_input_dtype(self) -> None:
        """Do not promote projection weights or pass FP32 activations to BF16 linear."""
        shared = _shared_expert(_config()).to(dtype=torch.bfloat16)
        seen = []
        handle = shared.down_proj.register_forward_pre_hook(lambda _module, args: seen.append(args[0].dtype))
        try:
            shared(torch.ones(2, 16, dtype=torch.bfloat16))
        finally:
            handle.remove()
        self.assertEqual(seen, [torch.bfloat16])
        self.assertTrue(all(parameter.dtype == torch.bfloat16 for parameter in shared.parameters()))

    def test_meta_materialization_and_checkpoint_load(self) -> None:
        """The shared expert preserves HF state through meta construction plus strict loading."""
        reference = DeepseekV4MLP(_config())
        with torch.device("meta"):
            shared = _shared_expert(_config())
        shared.to_empty(device="cpu")
        shared.load_state_dict(reference.state_dict(), strict=True)
        states = torch.randn(2, 16)
        torch.testing.assert_close(shared(states), _native_shared_oracle(reference, states), rtol=0, atol=0)

    def test_decoder_replicates_full_and_reindex_projections(self) -> None:
        """Only the main heads and output groups must divide evenly across TP."""
        config = _config()
        config.num_hidden_layers = 2
        config.index_n_heads = 3
        config.layer_types = ["sliding_attention"] * 2
        config.mlp_layer_types = ["moe"] * 2
        config.v41_compress_ratios = [2, 2]
        config.v41_kv_source_layer_ids = [0]
        config.v41_index_source_layer_ids = [0, 1]
        with patch("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                   mock_open(read_data='{"layer_ids": []}')):
            model = DeepseekV41Model(config)
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2}, {})
        self.assertEqual(len(model.layers), 2)
        for i, layer in enumerate(model.layers):
            attn = layer.self_attn
            layout = csa2_family._sharding(module=attn, module_fqn="", member=None, context=context)
            csa2_family._validate_layout(module=attn, sharding=layout, context=context)
            self.assertEqual("indexer.wk.weight" in layout.params, i == 0)
            for name in ("indexer.q_b_proj.weight", "indexer.weights_proj.weight"):
                self.assertTrue(layout.params[name]["tp"].is_replicate())
            self.assertEqual(attn.indexer.weights_proj.weight.shape[0], 3)
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_engram_projection_path(self, probe) -> None:
        """Feature: Decoder-owned Engram path.
        Description: Construct device and host tables with a rule matching layer zero.
        Expectation: Both storage choices keep the WKV key and select only its matrix multiply.
        """
        del probe
        assets = dict(small_config().assets, num_embeddings=[12], head_dim=16)
        policy = LowPrecisionConfig(enabled=True, linear=[{"match": "model.layers.0.engram.wkv"}])
        for backend in ("device", "host"):
            cfg = _config()
            cfg.hidden_size = 32
            cfg.engram_storage_backend = backend
            with self.subTest(backend=backend), patch(
                    "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                    mock_open(read_data=json.dumps(assets))):
                model = DeepseekV41Model(cfg, module_fqn="model", context={"low_precision": policy})
                engram = model.layers[0].engram
                self.assertEqual(engram.wkv._hp_linear_rule, policy.linear[0])
                self.assertIn("layers.0.engram.wkv.weight", dict(model.named_parameters()))
                self.assertEqual(engram.embed.weight.is_meta, backend == "host")

    def test_model_constructor_binds_text_and_multimodal_shared_experts(self) -> None:
        """The real backbone installs the math before any EP recipe runs."""
        optimized_modules = yaml.safe_load("""
            shared_expert:
              preserve_source_layout: true
              activation_dtype: float32
              swiglu_limit: -1.0
        """)
        for vision_enabled in (False, True):
            with self.subTest(vision_enabled=vision_enabled):
                config = _config(swiglu_limit=-1.0)
                config.optimized_modules = optimized_modules
                config.v41_vision_enabled = vision_enabled
                with patch(
                        "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                        mock_open(read_data='{"layer_ids": []}')):
                    model = DeepseekV41Model(config).to(dtype=torch.bfloat16)
                for layer in model.layers:
                    shared = layer.mlp.shared_experts
                    self.assertIs(shared.forward.__self__, shared)
                    states = torch.randn(2, 3, config.hidden_size, dtype=torch.bfloat16)
                    torch.testing.assert_close(shared(states), _native_shared_oracle(shared, states), rtol=0, atol=0)

    def test_ep_factories_keep_bound_shared_branch(self) -> None:
        """Both EP factories execute the same real shared branch and its gradients."""
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                config = _config()
                config.swiglu_limit = -1.0
                module = DeepseekV41MoE(config, context=None)
                module.to(dtype=torch.bfloat16)
                reference = DeepseekV4MLP(config).to(dtype=torch.bfloat16)
                reference.load_state_dict(module.shared_experts.state_dict())
                shared_forward = module.shared_experts.forward
                self.assertTrue(module.shared_experts.split_forward_supported)
                ep_mesh = Mock()
                ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
                compute = deepseek_v41_ep_compute_fn(
                    module=module, mesh=None, tp_mesh=None, cp_mesh=None,
                    ep_mesh=ep_mesh, use_grouped_gemm=grouped,
                )
                self.assertEqual(module.shared_experts.forward, shared_forward)
                self.assertFalse(module.shared_experts.split_forward_supported)
                states = torch.randn(2, 3, 16, dtype=torch.bfloat16, requires_grad=True)
                expected_states = states.detach().clone().requires_grad_()
                routed = torch.zeros_like(states)
                with patch(
                        "hyper_parallel.models.deepseek_v41.deepseek_v41_spec.ep_routed_forward", return_value=routed):
                    actual = compute(module, states)
                expected = _native_shared_oracle(reference, expected_states)
                actual.float().sum().backward()
                expected.float().sum().backward()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(states.grad, expected_states.grad, rtol=0, atol=0)
                for parameter, expected_parameter in zip(module.shared_experts.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
