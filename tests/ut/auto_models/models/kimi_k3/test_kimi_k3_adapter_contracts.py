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
"""Contract tests for Kimi K3 registration and KDA CP injection."""
# pylint: disable=wrong-import-position

import copy
import unittest
from types import FunctionType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn
from transformers import KimiLinearConfig, KimiLinearForCausalLM, Qwen3Config
from transformers.masking_utils import create_causal_mask

from hyper_parallel.components.modules import AttentionResidual
from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as state_cp
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.distributed.tensor_parallel.param_role import ParameterClassifier, ParamRole
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE, KimiLatentMoEModule
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.source_compat import prepare_training_mask_protocol
from hyper_parallel.models.kimi_linear.kimi_linear_spec import MODEL_SPEC
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.models.replacement import apply_module_replacements, compile_module_replacements
from tests.common.grouped_experts_family import mock_grouped_expert_kernels
from tests.common.mark_utils import arg_mark


class TestKimiK3AdapterRegistration(unittest.TestCase):
    """Pin model-family discovery and KDA-specific parameter roles."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_top_level_and_text_specs_share_kda_providers(self):
        """Feature: Kimi model family registration.

        Description: Inspect text and full-model adapter providers.
        Expectation: Both variants expose the same canonical KDA replacement and sharding policies.
        """
        top_spec = get_model_adapter("KimiK3ForConditionalGeneration")
        text_spec = get_model_adapter("KimiLinearForCausalLM")
        self.assertIsNotNone(top_spec)
        self.assertIsNotNone(text_spec)
        self.assertIsNone(top_spec.context_parallel)
        self.assertIsNone(text_spec.context_parallel)
        self.assertIsNotNone(top_spec.replacements)
        self.assertIsNotNone(text_spec.replacements)
        self.assertIsNot(top_spec.replacements, text_spec.replacements)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_kda_specific_parameter_roles_override_generic_rules(self):
        """Feature: Kimi KDA parameter roles.

        Description: Inspect the model-specific role rules before generic matching.
        Expectation: ShortConv, state and low-rank gate parameters receive their explicit roles.
        """
        rules = get_model_adapter("kimi_k3").sharding_rules()
        classifier = ParameterClassifier()
        expected = {
            "self_attn.q_conv1d.weight": ParamRole.COLWISE,
            "self_attn.A_log": ParamRole.REPLICATED,
            "self_attn.dt_bias": ParamRole.REPLICATED,
            "self_attn.f_a_proj.weight": ParamRole.REPLICATED,
            "self_attn.g_a_proj.weight": ParamRole.REPLICATED,
            "self_attn.f_b_proj.weight": ParamRole.COLWISE,
            "self_attn.g_b_proj.weight": ParamRole.COLWISE,
        }
        for name, role in expected.items():
            with self.subTest(parameter=name):
                self.assertIs(classifier.classify_param(name, rules), role)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_attention_residual_projections_keep_source_weights(self) -> None:
        """The K3 family owns the three native projection weights under TP and CP."""
        source = nn.Module()
        source.config = SimpleNamespace(text_config=SimpleNamespace(
            hidden_act="situ", mla_use_output_gate=True, attn_res_block_size=12,
            num_hidden_layers=1, is_kda_layer=lambda _: True,
        ))
        source.language_model = nn.Module()
        source.language_model.model = nn.Module()
        text = source.language_model.model
        text.layers = nn.ModuleList([nn.Module()])
        text.layers[0].self_attention_res_proj = nn.Linear(8, 1, bias=False)
        text.layers[0].mlp_res_proj = nn.Linear(8, 1, bias=False)
        text.output_attn_res_proj = nn.Linear(8, 1, bias=False)
        state = dict(source.named_parameters())
        spec = get_model_adapter("kimi_k3")
        (request,) = (item for item in spec.replacements(model=source, context={})
                      if item.target is AttentionResidual)
        plan = compile_module_replacements(source, defaults=(request,))
        model, transforms = apply_module_replacements(source, plan)
        self.assertFalse(transforms)
        self.assertEqual(tuple(model.state_dict()), tuple(state))
        layout = ShardingPlanner().plan(model, LogicalDeviceMesh(("tp", "cp"), (2, 2)), tp_size=2, cp_size=2)
        for name, weight in state.items():
            with self.subTest(name=name):
                self.assertIs(model.get_parameter(name), weight)
                module_layout = layout.modules[name.removesuffix(".weight")]
                self.assertEqual(module_layout.params, {"weight": {"tp": Replicate(), "cp": Replicate()}})
                self.assertFalse(module_layout.is_boundary)
        source.config.text_config.attn_res_block_size = None
        self.assertFalse(any(item.target is AttentionResidual
                             for item in spec.replacements(model=source, context={})))


class TestKDACombinedAdapter(unittest.TestCase):
    """Validate KDA state exchange and subgroup construction."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_invalid_contracts_rejected_before_transport(self):
        """Feature: KDA state CP validation.

        Description: Pass incompatible shapes, dtypes, rank orders and options.
        Expectation: Invalid calls fail before transport is invoked.
        """
        state = torch.zeros(1, 2, 128, 128)
        protocols = [state_cp.KDAStateAllGather(None, 0, 4),
                     state_cp.KDAStateAllGatherP2P(None, None, 0, (0, 2, 4, 6), 2)]
        with patch.object(state_cp, "dist") as transport:
            for protocol in protocols:
                with self.assertRaises(ValueError):
                    protocol.forward(state, state.double())
                with self.assertRaises(ValueError):
                    protocol.backward(state, (state[..., :64],))
                for invalid in (state[:0], torch.empty_like(state, device="meta")):
                    with self.assertRaises(ValueError):
                        protocol.forward(invalid, invalid)
            transport.all_gather_into_tensor.assert_not_called()
            transport.irecv.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unique"):
            state_cp.KDAStateAllGatherP2P(None, None, 0, (0, 0, 4, 6), 2)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_mesh_split_preserves_world_root_and_noncontiguous_peers(self):
        """Feature: Root-preserving KDA subgroup creation.

        Description: Split an interleaved CP axis and reject a partial root or reordered peers.
        Expectation: Valid siblings share WORLD metadata; invalid meshes fail before group creation.
        """
        mesh = MagicMock()
        mesh.ndim = 1
        mesh.size.return_value = 4
        mesh.rank_list = (0, 2, 4, 6)
        mesh._get_root_mesh.return_value.size.return_value = 8
        with patch.object(state_cp.dist, "get_world_size", return_value=8), \
                patch.object(state_cp.dist, "get_process_group_ranks", return_value=[0, 2, 4, 6]):
            state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh._unflatten.assert_called_once_with(0, (2, 2), ("state", "ulysses"))
            mesh._unflatten.reset_mock()
            mesh._get_root_mesh.return_value.size.return_value = 4
            with self.assertRaisesRegex(ValueError, "WORLD root"):
                state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh.rank_list = (2, 0, 4, 6)
            with self.assertRaisesRegex(ValueError, "communication group order"):
                state_cp.split_kda_mesh(mesh, 2, ("state", "ulysses"))
            mesh._unflatten.assert_not_called()


class TestKimiK3Vision(unittest.TestCase):
    """Exercise real vision blocks without optional remote-source or accelerator dependencies."""

    @staticmethod
    def _config() -> SimpleNamespace:
        return SimpleNamespace(
            patch_size=2, init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=4,
            pos_emb_type="divided_fixed", num_attention_heads=2, num_hidden_layers=2, hidden_size=16,
            intermediate_size=32, merge_kernel_size=(2, 2), merge_type="sd2_tpool", qkv_hidden_size=24,
            initializer_range=0.02,
        )

    def test_temporal_vision_materialization_and_geometry(self) -> None:
        """Compare eager and SDPA using the same source state and variable clip layout."""
        with torch.device("meta"):
            model = TemporalVisionTransformer(config=self._config())
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        context = MaterializationContext(reason="random_init", device=torch.device("cpu"))
        rebuild_materialized_state(model, context)
        grid = torch.tensor([[1, 4, 4], [2, 4, 4]])
        inputs = torch.randn(48, 3, 2, 2, requires_grad=True)
        outputs = model(inputs, grid)
        sum(item.square().mean() for item in outputs).backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        weights = copy.deepcopy(model.state_dict())
        temporal = model.patch_embed.pos_emb.time_weight.clone()
        rotary = model.encoder.rope_2d.freqs_cis.clone()
        model.to_empty(device="cpu")
        _initialize_model_weights(model)
        rebuild_materialized_state(model, context)
        torch.testing.assert_close(model.patch_embed.pos_emb.time_weight, temporal, atol=0, rtol=0)
        torch.testing.assert_close(model.encoder.rope_2d.freqs_cis, rotary, atol=0, rtol=0)
        torch.testing.assert_close(model.encoder.final_layernorm.weight, torch.ones(16), atol=0, rtol=0)


        sdpa = TemporalVisionTransformer(config=self._config(), attention_backend="sdpa")
        sdpa.load_state_dict(weights)
        sdpa_inputs = inputs.detach().clone().requires_grad_()
        actual = sdpa(sdpa_inputs, grid)
        self.assertEqual([tuple(item.shape) for item in actual], [(4, 4, 16), (4, 4, 16)])
        for actual_item, expected_item in zip(actual, outputs):
            torch.testing.assert_close(actual_item, expected_item, rtol=1e-5, atol=1e-6)
        sum(item.square().mean() for item in actual).backward()
        torch.testing.assert_close(sdpa_inputs.grad, inputs.grad, rtol=1e-4, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "CPU"):
            sdpa(inputs, torch.empty(2, 3, device="meta", dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "patch count"):
            sdpa(inputs, torch.tensor([[1, 4, 4]]))


class TestKimiLatentMoE(unittest.TestCase):
    """Check dispatch/reduction gradients and the independent optimizer matrix contract."""

    def test_token_oracle_and_source_identities(self) -> None:
        """Feature: Differentiable latent experts.
        Description: Compare sorted dispatch against an independent per-token expert loop in both compute dtypes.
        Expectation: Outputs and all used gradients agree, and source adoption preserves parameter objects.
        """
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        config = SimpleNamespace(
            hidden_size=8,
            moe_intermediate_size=12,
            hidden_act="situ",
            activation_situ_beta=1.5,
            activation_situ_linear_beta=2.0,
            num_experts=4,
            num_experts_per_token=2,
            num_expert_group=2,
            topk_group=1,
            num_shared_experts=1,
            routed_expert_hidden_size=4,
            latent_moe_use_norm=True,
            rms_norm_eps=1e-6,
            moe_router_activation_func="sigmoid",
            moe_renormalize=True,
            routed_scaling_factor=1.0,
        )
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(19)
                model = KimiLatentMoE(config=config).to(dtype)
                reference = KimiLatentMoEModule(config=config).to(dtype)
                reference.load_state_dict(model.state_dict())
                hidden = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
                other = hidden.detach().clone().requires_grad_()
                ids, weights = reference.gate(other)
                latent = reference.routed_expert_down_proj(other.flatten(0, 1))
                rows = []
                for token, choices in enumerate(ids.tolist()):
                    values = torch.stack([reference.experts[index](latent[token : token + 1])[0] for index in choices])
                    rows.append((values.float() * weights[token, :, None]).sum(0).to(dtype))
                routed = reference.routed_expert_up_proj(reference.routed_expert_norm(torch.stack(rows)))
                expected = routed.view_as(other) + reference.shared_experts(other)
                actual = model(hidden)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                actual.float().square().mean().backward()
                expected.float().square().mean().backward()
                tolerance = 0.02 if dtype == torch.bfloat16 else 1e-6
                torch.testing.assert_close(hidden.grad, other.grad, atol=tolerance, rtol=tolerance)
                for name, param in model.named_parameters():
                    grad = reference.get_parameter(name).grad
                    if grad is None:
                        self.assertIsNone(param.grad)
                    else:
                        torch.testing.assert_close(param.grad, grad, atol=tolerance, rtol=tolerance)
                for expert in reference.experts:
                    expert.config = config
                reference.shared_experts.config = config
                adopted = KimiLatentMoE(module=reference)
                for name, param in reference.named_parameters():
                    self.assertIs(adopted.get_parameter(name), param)
                self.assertEqual(set(adopted.state_dict()), set(model.state_dict()))


    def test_real_hf_training_masks(self) -> None:
        """Feature: Actual HF causal/padding/packed mask semantics.
        Description: Translate the pinned source call into the real installed HF helper on three visibility cases.
        Expectation: Standard causal, padded and packed-position masks exactly match direct native calls.
        """
        namespace = {"create_causal_mask": create_causal_mask}

        def constructor(_instance):
            pass

        for name in ("KimiLinearModel", "KimiLinearForCausalLM", "Root"):
            namespace[name] = type(name, (), {"__init__": FunctionType(constructor.__code__, namespace)})
        prepare_training_mask_protocol(namespace["Root"])
        bound = getattr(SimpleNamespace(**namespace), "create_causal_mask")
        config = Qwen3Config.from_dict(
            {"hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1, "intermediate_size": 16}
        )
        config._attn_implementation = "eager"
        hidden = torch.randn(1, 4, 8)
        for padding, positions in (
            (None, torch.tensor([[0, 1, 2, 3]])),
            (torch.tensor([[0, 1, 1, 1]]), torch.tensor([[0, 1, 2, 3]])),
            (None, torch.tensor([[0, 1, 0, 1]])),
        ):
            options = {"config": config, "attention_mask": padding, "position_ids": positions, "past_key_values": None}
            expected = create_causal_mask(inputs_embeds=hidden, **options)
            actual = bound(input_embeds=hidden, cache_position=torch.arange(4), **options)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class TestKimiLinearSpec(unittest.TestCase):
    """Exercise unbounded nested forget gates and ungated NoPE MLA in the same native model."""

    @mock_grouped_expert_kernels()
    def test_hybrid_values_and_gradients(self) -> None:
        """Feature: Kimi Linear default public families.
        Description: Preserve full linear/full-attention and dense/sparse roles with source FP32/BF16 state.
        Expectation: Source keys and parameter identities remain intact; logits and all gradients match.
        """
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        config = KimiLinearConfig(
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            vocab_size=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_local_experts=4,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "full_attention"],
            mlp_layer_types=["dense", "sparse"],
            linear_head_dim=8,
            linear_num_heads=2,
        )
        config._attn_implementation = "eager"
        config.use_cache = False
        for dtype, q_rank in ((torch.float32, 8), (torch.bfloat16, 8),
                              (torch.float32, None), (torch.bfloat16, None)):
            config.q_lora_rank = q_rank
            with self.subTest(dtype=dtype):
                source = KimiLinearForCausalLM(config).to(dtype).eval()
                adopted = copy.deepcopy(source)
                identities = dict(adopted.named_parameters())
                target, _ = prepare_model_components(
                    adopted, build_module_context(model_spec=MODEL_SPEC, config=config)
                )
                self.assertIsNotNone(ShardingPlanner().plan(target, LogicalDeviceMesh(("dp",), (1,))))
                self.assertEqual(tuple(target.state_dict()), tuple(source.state_dict()))
                for name, parameter in identities.items():
                    self.assertIs(parameter, target.get_parameter(name))
                self.assertTrue(target.model.layers[1].self_attn.use_nope)
                self.assertFalse(target.model.layers[1].self_attn.fuse_latent_qkv)
                ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]])
                mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
                expected = source(input_ids=ids, attention_mask=mask, use_cache=False).logits
                actual = target(input_ids=ids, attention_mask=mask, use_cache=False).logits
                torch.testing.assert_close(actual, expected, rtol=1e-5 if dtype == torch.float32 else 2e-2,
                                           atol=1e-6 if dtype == torch.float32 else 2e-3)
                expected.float().square().mean().backward()
                actual.float().square().mean().backward()
                reference = dict(source.named_parameters())
                for name, parameter in target.named_parameters():
                    torch.testing.assert_close(
                        parameter.grad,
                        reference[name].grad,
                        rtol=1e-4 if dtype == torch.float32 else 3e-2,
                        atol=1e-6 if dtype == torch.float32 else 3e-3,
                        msg=lambda message, key=name: key + ": " + message,
                    )


if __name__ == "__main__":
    unittest.main()
