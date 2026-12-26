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
"""Qwen3.5 MoE projection and recipe compatibility tests."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeAttention, Qwen3_5MoeRMSNorm

from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.models.qwen3_5_moe import qwen3_5_moe_spec
from hyper_parallel.models.qwen3_5_moe.attention_replacements import (
    PreservedGatedGroupedQueryAttention,
    _pack_gated_qkv,
)
from hyper_parallel.trainer.config.parallelism import entries_to_module_replacement_requests
from hyper_parallel.trainer.config.parser import parse_training_args


class TestRecipe(unittest.TestCase):
    """Verify that alternate plans and overrides are scoped to one build."""

    def test_overrides_do_not_change_default_recipe(self):
        recipe = Path(qwen3_5_moe_spec.__file__).parent / "recipe"
        path = str(recipe / "qwen3_5_moe_vlm.yaml")
        rules = (recipe / "vlm_cp1_overrides.yaml").read_text()
        tuned = parse_training_args([
            path, "--fsdp_config.use_layer_plan=true", "--fsdp_config.comm_fusion_modules=[root]",
            "--fsdp_config.embedding_row_capacity=4096", "--fsdp_config.comm_fusion_zero_copy=true",
            "--optimizer.coalesce_adamw=true", "--training.fuse_grad_normalization=true",
            "--fsdp_config.scale_local_gradients_in_bf16=true", f"--plan_overrides={rules}",
        ])
        default = parse_training_args([path])
        requests = entries_to_module_replacement_requests(tuned.plan_overrides)
        self.assertEqual(len(requests), 4)
        self.assertTrue(requests[1].kwargs["exchange_expert_counts"])
        self.assertTrue(requests[2].kwargs["offset_norm"])
        self.assertTrue(tuned.optimizer.coalesce_adamw)
        self.assertEqual(len(entries_to_module_replacement_requests(default.plan_overrides)), 2)
        self.assertFalse(default.optimizer.coalesce_adamw)
        self.assertFalse(default.training.fuse_grad_normalization)
        self.assertFalse(default.fsdp_config.use_layer_plan)
        self.assertEqual(default.fsdp_config.embedding_row_capacity, 0)

    def test_plan_keeps_expert_ownership(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.language_model = torch.nn.Module()
        layer = torch.nn.Module()
        model.model.language_model.layers = torch.nn.ModuleList([layer])
        layer.self_attn = torch.nn.Linear(4, 4)
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Linear(4, 4)
        layer.mlp.gate = torch.nn.Linear(4, 4)
        adapter = qwen3_5_moe_spec.QWEN3_5_MOE_SPEC
        plan = adapter.layer_fsdp_plan(model)
        self.assertEqual([unit.role for unit in plan], ["decoder_layer", "experts"])
        self.assertEqual([unit.comm_fusion for unit in plan], [True, False])
        self.assertEqual(plan[1].fqn, plan[0].fqn + ".mlp.experts")
        self.assertEqual([unit.role for unit in adapter.fsdp_plan(model)], ["attention", "router", "experts"])


class TestAttentionReplacements(unittest.TestCase):
    """Parameter-preserving GQA and offset RMSNorm semantics."""

    def test_pack_gated_qkv_matches_reference_order(self):
        q = torch.randn(8192, 16)
        k = torch.randn(512, 16)
        v = torch.randn(512, 16)
        packed = _pack_gated_qkv(q, k, v, 2, 8, 256, 256)
        self.assertEqual(tuple(packed.shape), (9216, 16))
        q_gate = q.reshape(2, 8, 2, 256, 16)
        expected = torch.cat(
            (q_gate[:, :, 0].reshape(2, 2048, 16), k.reshape(2, 256, 16),
             v.reshape(2, 256, 16), q_gate[:, :, 1].reshape(2, 2048, 16)), dim=1,
        ).flatten(0, 1)
        torch.testing.assert_close(packed, expected, atol=0, rtol=0)

    def test_gated_gqa_forward_matches_hf(self):
        config = SimpleNamespace(
            hidden_size=64, num_attention_heads=16, num_key_value_heads=2,
            head_dim=256, attention_bias=False, attention_dropout=0.0,
            rms_norm_eps=1e-6, _attn_implementation="sdpa", rope_interleaved=False,
        )
        torch.manual_seed(0)
        reference = Qwen3_5MoeAttention(config, 0).float()
        source = Qwen3_5MoeAttention(config, 0).float()
        source.load_state_dict(reference.state_dict())
        live = PreservedGatedGroupedQueryAttention(module=source, offset_norm=True).float()
        self.assertIs(live.q_proj.weight, source.q_proj.weight)
        self.assertIs(live.k_norm.weight, source.k_norm.weight)
        live.train()
        hidden = torch.randn(1, 4, 64, requires_grad=True)
        cos = torch.ones(1, 4, 64)
        sin = torch.zeros(1, 4, 64)
        mask = torch.triu(torch.full((1, 1, 4, 4), float("-inf")), diagonal=1)
        out_live, _ = live(hidden, (cos, sin), mask)
        out_ref, _ = reference(hidden, (cos, sin), mask)
        torch.testing.assert_close(out_live, out_ref, atol=1e-5, rtol=1e-5)

    def test_offset_norm_matches_hf(self):
        torch.manual_seed(1)
        ref = Qwen3_5MoeRMSNorm(64, eps=1e-6)
        torch.nn.init.normal_(ref.weight, std=0.02)
        live = OffsetRMSNormModule(module=ref)
        x = torch.randn(2, 4, 64, dtype=torch.bfloat16)
        torch.testing.assert_close(ref(x), live(x), atol=0, rtol=0)
        self.assertIs(live.weight, ref.weight)


if __name__ == "__main__":
    unittest.main()
