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
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, mock_open, patch

import torch
from torch.nn import functional

try:
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
except ImportError as exc:
    raise unittest.SkipTest(f"DeepSeek-V4 Transformers dependency unavailable: {exc}") from exc

from hyper_parallel.components.modules import GroupedExperts, PipelinedMhc
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence
)
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import (
    EPMegaGroupedExperts, _MegaExpertsRuntime
)
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.deepseek_v41.components.modality_moe import (
    ModalityMoE, deepseek_v41_ep_compute_fn, deepseek_v41_megamoe_compute_fn
)
from hyper_parallel.models.deepseek_v41.deepseek_v41_spec import MODEL_SPEC
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Model
from hyper_parallel.models.deepseek_v41.validation.native_module_parity import HyperParallelMoE
from hyper_parallel.models.module_build import attach_build_context, build_module_context, prepare_model_components
from tests.common.grouped_experts_family import mock_grouped_expert_kernels


def _config() -> DeepseekV4Config:
    """Build a tiny real backbone without Engram assets or compressed attention."""
    config = DeepseekV4Config(  # pylint: disable=unexpected-keyword-arg
        vocab_size=32, hidden_size=16, moe_intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=1, head_dim=8, q_lora_rank=8,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        layer_types=["sliding_attention"], mlp_layer_types=["moe"],
        swiglu_limit=1.5, sliding_window=4, o_groups=2, o_lora_rank=4,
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


def _native_shared_oracle(module: torch.nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Express released Expert.forward without using the bound candidate forward."""
    # Keep the oracle independent of the HF activation and candidate binder.
    gate = functional.linear(  # pylint: disable=not-callable
        states, module.gate_proj.weight, module.gate_proj.bias,
    ).float()
    up = functional.linear(  # pylint: disable=not-callable
        states, module.up_proj.weight, module.up_proj.bias,
    ).float()
    if module.limit > 0:
        up = torch.clamp(up, min=-module.limit, max=module.limit)
        gate = torch.clamp(gate, max=module.limit)
    intermediate = (functional.silu(gate) * up).to(states.dtype)
    return functional.linear(  # pylint: disable=not-callable
        intermediate, module.down_proj.weight, module.down_proj.bias,
    )


class TestV41SharedExpert(unittest.TestCase):
    """Check activation precision, autograd, state compatibility, and entry points."""

    def test_megamoe_workspace_prepared_once_before_forward(self) -> None:
        """Prepare model-owned expert sharing before the first native submission.

        Feature: DSV4.1-owned MegaMoe workspace preparation.
        Description: Run text/VLM backbones twice with two configured expert layers.
        Expectation: The first expert call sees shared resources, prepared only once.
        """
        for vision_enabled in (False, True):
            with self.subTest(vision_enabled=vision_enabled):
                config = _config()
                config.num_hidden_layers = 2
                config.layer_types = ["sliding_attention"] * 2
                config.mlp_layer_types = ["moe"] * 2
                config.v41_compress_ratios = [0, 0]
                config.v41_vision_enabled = vision_enabled
                with patch(
                        "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                        mock_open(read_data='{"layer_ids": []}')):
                    model = DeepseekV41Model(config)
                ep_group = Mock(size=lambda: 2)
                ep_axis = SimpleNamespace(get_group=lambda: ep_group, size=lambda: 2)
                mesh_context = SimpleNamespace(ep_size=2, tp_size=1, pp_size=1, sequence_parallel=False)
                binding = SimpleNamespace(mesh_binding=SimpleNamespace(
                    mesh_context=mesh_context, axis_mesh=lambda _axis: ep_axis,
                ))
                ep_mesh = Mock()
                ep_mesh.get_group.return_value = ep_group
                ep_mesh.__getitem__ = Mock(return_value=ep_axis)
                experts = []
                for layer in model.layers:
                    expert = GroupedExperts(module=layer.mlp.experts, context={"ep_size": 2}, megakernel=True)
                    expert.bind_parallel(binding)
                    layer.mlp.experts = expert
                    self.addCleanup(expert.close_runtime)
                    compute = deepseek_v41_megamoe_compute_fn(
                        module=layer.mlp, mesh=None, tp_mesh=None, cp_mesh=None, ep_mesh=ep_mesh,
                    )
                    layer.mlp.forward = MethodType(compute, layer.mlp)
                    experts.append(expert)

                with (patch.object(EPMegaGroupedExperts, "prepare_runtime_group",
                                   wraps=EPMegaGroupedExperts.prepare_runtime_group) as prepare,
                      patch.object(_MegaExpertsRuntime, "configure", autospec=True) as configure,
                      patch.object(_MegaExpertsRuntime, "share") as share):
                    def execute(hidden_states: torch.Tensor, *_args: object, **_kwargs: object) -> torch.Tensor:
                        self.assertTrue(share.called)
                        return torch.zeros_like(hidden_states)

                    forward = Mock(side_effect=execute)
                    configure.side_effect = lambda runtime, _group: setattr(runtime, "executor", forward)
                    for _ in range(2):
                        output = model(input_ids=torch.tensor([[1, 2, 3, 4]])).last_hidden_state
                        self.assertTrue(torch.isfinite(output).all())
                    prepare.assert_called_once_with(experts)
                    share.assert_called_once()
                    self.assertEqual(configure.call_count, 2)
                    self.assertEqual(forward.call_count, 4)

    @mock_grouped_expert_kernels()
    def test_shifted_mhc_preserves_dspark_targets_and_backbone_gradients(self) -> None:
        """Keep DSpark targets and backbone training equivalent after mHC replacement.

        Feature: Single-pass mHC and DSpark backbone integration.
        Description: Compare two real backbone layers with ordinary and shifted mHC.
        Expectation: Outputs, detached DSpark targets, and parameter gradients match.
        """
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
            reference = DeepseekV41Model(config)
            shifted = DeepseekV41Model(config)
        shifted.load_state_dict(reference.state_dict(), strict=True)
        for layer in shifted.layers:
            layer.attn_hc = PipelinedMhc(module=layer.attn_hc, shifted=True, use_fused_ops=False)
            layer.ffn_hc = PipelinedMhc(module=layer.ffn_hc, shifted=True, use_fused_ops=False)
        input_ids = torch.tensor([[1, 2, 3, 4]])
        packed = SharedCompressedPackedSequence(
            cu_seq_lens=torch.tensor([0, 1, 4], dtype=torch.int32),
            local_query_start=0,
            local_query_length=4,
            global_sequence_length=4,
        )

        expected = reference(input_ids=input_ids, packed_seq_params=packed).last_hidden_state
        actual = shifted(input_ids=input_ids, packed_seq_params=packed).last_hidden_state

        torch.testing.assert_close(actual, expected)
        for layer, expected_layer in zip(shifted.layers, reference.layers):
            torch.testing.assert_close(layer.mlp.gate.last_aux_loss, expected_layer.mlp.gate.last_aux_loss)
        self.assertEqual(len(shifted.dspark_target_hiddens), 2)
        for target, expected_target in zip(shifted.dspark_target_hiddens, reference.dspark_target_hiddens):
            torch.testing.assert_close(target, expected_target)
            self.assertFalse(target.requires_grad)
        self.assertFalse(shifted.dspark_inputs_embeds.requires_grad)
        expected.square().sum().backward()
        actual.square().sum().backward()
        for name, parameter in shifted.named_parameters():
            expected_grad = reference.get_parameter(name).grad
            if expected_grad is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, expected_grad)

    def test_model_constructor_binds_text_and_multimodal_shared_experts(self) -> None:
        """The real backbone installs the math before any EP recipe runs."""
        for vision_enabled in (False, True):
            with self.subTest(vision_enabled=vision_enabled):
                config = _config()
                config.v41_vision_enabled = vision_enabled
                config.swiglu_limit = -1.0
                with patch(
                        "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                        mock_open(read_data='{"layer_ids": []}')):
                    model = DeepseekV41Model(config).to(dtype=torch.bfloat16)
                if vision_enabled:
                    attach_build_context(model, build_module_context(config=config, model_spec=MODEL_SPEC))
                    mesh = LogicalDeviceMesh(("cp",), (2,))
                    plan = ShardingPlanner().plan(model, mesh, cp_size=2)
                    layout = plan.modules["aligner"]
                    self.assertEqual(layout.params, {
                        name: {"cp": Replicate()} for name, _ in model.aligner.named_parameters()
                    })
                    self.assertFalse(layout.is_boundary)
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
                module = HyperParallelMoE(config).to(dtype=torch.bfloat16)
                module.is_hash = False
                reference = copy.deepcopy(module.shared_experts)
                shared_forward = module.shared_experts.forward
                ep_mesh = Mock()
                ep_mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
                compute = deepseek_v41_ep_compute_fn(
                    module=module, mesh=None, tp_mesh=None, cp_mesh=None,
                    ep_mesh=ep_mesh, use_grouped_gemm=grouped,
                )
                self.assertIs(module.shared_experts.forward, shared_forward)
                states = torch.randn(2, 3, 16, dtype=torch.bfloat16, requires_grad=True)
                expected_states = states.detach().clone().requires_grad_()
                routed = torch.zeros_like(states)
                with patch(
                        "hyper_parallel.models.deepseek_v41.components.modality_moe.ep_routed_forward",
                        return_value=routed,
                ):
                    actual = compute(module, states)
                expected = _native_shared_oracle(reference, expected_states)
                actual.float().sum().backward()
                expected.float().sum().backward()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(states.grad, expected_states.grad, rtol=0, atol=0)
                for parameter, expected_parameter in zip(module.shared_experts.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)


class TestModalityMoE(unittest.TestCase):
    """Exercise real public child families without optional grouped kernels on CPU."""


    @mock_grouped_expert_kernels()
    def test_materialize_adopt_and_plan_modality_moe(self) -> None:
        """Feature: Complete native modality-MoE family.
        Description: Materialize composed families, route natural text/image tokens, and adopt their state.
        Expectation: Bare state initializes, forward/backward stays finite, keys and parameter objects survive.
        """
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        config = SimpleNamespace(
            hidden_size=8,
            intermediate_size=12,
            num_local_experts=4,
            num_hidden_layers=2,
            initializer_range=0.02,
            swiglu_limit=1.5,
            num_experts_per_tok=2,
            scoring_func="sigmoid",
            routed_scaling_factor=1.0,
            router_aux_loss_coef=0.0,
            router_bias_update_rate=0.0,
            v41_vision_enabled=True,
        )
        with torch.device("meta"):
            model = ModalityMoE(config=config)
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))
        torch.testing.assert_close(model.gate.bias, torch.zeros(4), atol=0, rtol=0)
        torch.testing.assert_close(model.gate.bias_vl, torch.zeros(4), atol=0, rtol=0)
        hidden = torch.randn(2, 7, 8, requires_grad=True)
        image_mask = torch.arange(7).remainder(2).bool().expand(2, -1)
        expected = model(hidden, image_mask=image_mask)
        adopted = ModalityMoE(module=model, context={"num_layers": 2})
        self.assertEqual(tuple(dict(model.named_parameters())), tuple(dict(adopted.named_parameters())))
        for name, parameter in model.named_parameters():
            self.assertIs(adopted.get_parameter(name), parameter)
        torch.testing.assert_close(adopted(hidden, image_mask=image_mask), expected, atol=0, rtol=0)
        expected.float().square().mean().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

        adopted.zero_grad(set_to_none=True)
        model = torch.nn.Sequential(adopted)
        context = {**build_module_context(), "ep_size": 2, "ep": True}
        model, _ = prepare_model_components(model, context)
        plan = ShardingPlanner().plan(model, LogicalDeviceMesh(("dp",), (2,)), ep_size=2)
        self.assertEqual(plan.modules["0"].params, {})
        self.assertEqual(plan.modules["0"].in_src, plan.modules["0"].in_dst)
        self.assertEqual(plan.parallel_modules["0.gate"].binding_kind, "mesh")
        self.assertEqual(plan.parallel_modules["0.experts"].binding_kind, "ep")
        self.assertNotIn("forward", vars(model[0]))
