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

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.components.modules.attention.kimi_delta_attention import cp_kimi_delta_attention as state_cp
from hyper_parallel.distributed.tensor_parallel.param_role import (
    ParamRole,
    ParameterClassifier,
)
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.models._transformers import auto_model
from tests.common.mark_utils import arg_mark

_WRAPPER_NAMES = (
    "kimi_delta_attention_ulysses_cp_wrapper",
    "kimi_delta_attention_p2p_cp_wrapper",
)
_MESH_FAMILY = frozenset({"mesh", "tp_mesh", "cp_mesh", "ep_mesh"})








class TestKimiK3AdapterRegistration(unittest.TestCase):
    """Pin model-family discovery and KDA-specific parameter roles."""

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_top_level_spec_uses_remote_source_and_model_families(self):
        """Feature: Kimi K3 model-family registration.

        Description: Inspect the remote-source hook and separate nested text identity.
        Expectation: The K3 adapter declares replacements while Kimi Linear remains independent.
        """
        top_spec = get_model_adapter("KimiK3ForConditionalGeneration")
        text_spec = get_model_adapter("KimiLinearForCausalLM")
        self.assertIsNotNone(top_spec)
        self.assertIsNotNone(text_spec)
        self.assertIsNotNone(top_spec.source_import)
        self.assertIsNotNone(top_spec.replacements)
        self.assertIsNone(text_spec.replacements)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_kimi_replacements_point_to_existing_module_families(self):
        """Declare KDA, gated MLA and dense SiTU at their source module paths."""
        spec = get_model_adapter("kimi_k3")
        text_config = SimpleNamespace(
            hidden_act="situ",
            mla_use_output_gate=True,
            num_hidden_layers=2,
            is_kda_layer=lambda index: index == 0,
        )
        model = SimpleNamespace(config=SimpleNamespace(text_config=text_config))
        requests = spec.replacements(model=model, context={})
        by_target = {request.target.__name__: request for request in requests}

        self.assertIn("KimiDeltaAttention", by_target)
        self.assertIn("GatedMultiLatentAttention", by_target)
        self.assertIn("SiTUMLP", by_target)
        self.assertEqual(by_target["KimiDeltaAttention"].match, ("language_model.model.layers.0.self_attn",))
        self.assertEqual(by_target["GatedMultiLatentAttention"].match, ("language_model.model.layers.1.self_attn",))
        self.assertEqual(by_target["KimiDeltaAttention"].kwargs["backend"], "ascendc")
        self.assertEqual(by_target["KimiDeltaAttention"].kwargs["conv_backend"], "ascendc")
        self.assertFalse(by_target["GatedMultiLatentAttention"].kwargs["fuse_latent_qkv"])
        self.assertEqual(by_target["GatedMultiLatentAttention"].kwargs["source_contract"], "tensor")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_source_import_hook_runs_before_build_context(self):
        """Install source compatibility before construction starts."""
        order = []
        spec = SimpleNamespace(source_import=lambda: order.append("source"))
        with patch.object(auto_model, "resolve_effective_model_spec", return_value=spec), \
                patch.object(
                    auto_model,
                    "build_module_context",
                    side_effect=lambda *args, **kwargs: order.append("context"),
                ), \
                patch.object(auto_model, "_current_device", return_value="cpu"):
            auto_model._resolve_module_construction({}, object(), None, "auto")
        self.assertEqual(order, ["source", "context"])

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_source_import_hook_is_optional(self):
        """Keep construction unchanged when an adapter does not provide the hook."""
        order = []
        spec = SimpleNamespace(source_import=None)
        with patch.object(auto_model, "resolve_effective_model_spec", return_value=spec), \
                patch.object(
                    auto_model,
                    "build_module_context",
                    side_effect=lambda *args, **kwargs: order.append("context"),
                ), \
                patch.object(auto_model, "_current_device", return_value="cpu"):
            auto_model._resolve_module_construction({}, object(), None, "auto")
        self.assertEqual(order, ["context"])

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






class TestKDACombinedAdapter(unittest.TestCase):
    """Pin the recipe options for all pairwise and three-way combinations."""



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


if __name__ == "__main__":
    unittest.main()
