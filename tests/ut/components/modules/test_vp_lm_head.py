# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Vocabulary projection ownership, Trainer setup and model protocol tests."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config
from transformers.modeling_outputs import BaseModelOutputWithPast

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMLoss
from hyper_parallel.components.modules.common.vp_lm_head import VocabParallelLMHead, build_vp_lm_head
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.mesh import DistributedSetup, LogicalDeviceMesh, MeshContext
from hyper_parallel.distributed.module_binding import MeshBinding, ParallelBinding
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.module_build import build_module_context
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from hyper_parallel.trainer.config.parallelism import AcceleratorConfig
from tests.common.engram_family import mock_vp_group


def _setup(backend: str | None) -> DistributedSetup:
    config = SimpleNamespace(
        accelerator=AcceleratorConfig(vp_size=2, vp_lm_head=backend), fsdp_config=object(),
        optimizer=SimpleNamespace(fp32_main_params=False), loss_fn=SimpleNamespace(callable=ChunkedCausalLMLoss),
    )
    return DistributedSetup.from_config(config, MeshContext(vp_size=2), strategy_enabled=True)


class TestVocabParallelLMHead(unittest.TestCase):
    """Check independent head selection with a mocked vocabulary group."""

    def setUp(self) -> None:
        """Build a CPU-only language model configuration."""
        self.config = Qwen3Config.from_dict({
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "use_cache": False, "tie_word_embeddings": False,
        })

    def test_opt_in(self) -> None:
        """Feature: Explicit head selection.
        Description: Build Qwen3 with a VP mesh and toggle the head independently.
        Expectation: The default projection is unchanged and explicitly sharded heads reject tying.
        """
        setup = _setup(None)
        self.assertTrue(setup.loss_reads_head_weight)
        model = Qwen3ForCausalLM(self.config, context=build_module_context(setup))
        self.assertNotIsInstance(model.lm_head, VocabParallelLMHead)
        logits = model.lm_head(torch.ones(1, 2, 32))
        self.assertEqual(logits.shape, (1, 2, 64))
        projection = build_vp_lm_head(
            32, 64, context=build_module_context(_setup("native")), weight=model.lm_head.weight,
        )
        self.assertIs(projection.weight, model.lm_head.weight)
        self.assertNotIn("weight", get_family_build_info(projection).request.kwargs)
        self.config.tie_word_embeddings = True
        with self.assertRaisesRegex(ValueError, "untied"):
            Qwen3ForCausalLM(self.config, context=build_module_context(_setup("native")))

    def test_invalid_combinations(self) -> None:
        """Feature: VP layout validation.
        Description: Try unsupported parallel combinations and an indivisible vocabulary.
        Expectation: Each invalid setting fails before any collective executes.
        """
        for options in ({"tp_size": 2}, {"pp_size": 2}, {"loss_parallel": True}, {"vp_size": 1},
                        {"vp_lm_head": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "vp_lm_head"):
                AcceleratorConfig(**{"vp_lm_head": "native", "vp_size": 2, **options})
        head = build_vp_lm_head(32, 63, context=build_module_context(_setup("ascendc")))
        context = FamilyShardingContext((), {"vp": 2, "tp": 1}, {})
        with self.assertRaisesRegex(ValueError, "divisible"):
            collect_owned_layouts(head, context)

    def test_projection_contract(self) -> None:
        """Feature: Vocabulary projection ownership.
        Description: Bind a mocked VP group and route partially supervised tokens through Qwen3.
        Expectation: The head has a dedicated FSDP unit and consumes the masked labels once.
        """
        setup = _setup("ascendc_full")
        setup.mesh_context.cp_size = 2
        setup.mesh_context.dp_size = 2
        self.config.ulysses_cp_size = 2
        self.assertFalse(setup.loss_reads_head_weight)
        model = Qwen3ForCausalLM(self.config, context=build_module_context(setup))
        self.assertIn("lm_head", [unit.fqn for unit in transformer_fsdp_plan(model)])
        head = model.lm_head
        mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (2, 2, 1))
        plan = ShardingPlanner().plan(model, mesh, cp_size=2, vp_size=2, sequence_parallel=False)
        self.assertEqual(plan.modules["lm_head"].params, {"weight": {"vp": Shard(0)}})
        self.assertEqual(plan.parallel_modules["lm_head"].options["parameter_axes"], {"weight": "vp"})
        hidden = torch.randn(1, 3, 32)
        with self.assertRaisesRegex(ValueError, "aligned targets"):
            head(hidden)
        group = mock_vp_group(2, 1)
        axis = SimpleNamespace(get_local_rank=lambda: 1, get_group=lambda: group)
        head.bind_parallel(ParallelBinding(MeshBinding(SimpleNamespace(vp_size=2, vp_mesh=axis))))
        self.assertIs(head.partition.vp_group, group)
        self.assertEqual(head.partition.global_row_start, 32)
        with (
            patch.object(model.model, "forward", return_value=BaseModelOutputWithPast(last_hidden_state=hidden)),
            patch("hyper_parallel.components.modules.common.vp_lm_head.vp_head_loss",
                  return_value=torch.tensor(1.75)) as compute,
        ):
            result = model(chunk_loss_targets=torch.tensor([[0, -100, 43]]), chunk_loss_mask=torch.tensor([[0, 1, 1]]),
                           chunk_loss_chunk_size=16, chunk_loss_ignore_index=-100)
        self.assertIsNone(result.logits)
        self.assertEqual(result.valid_token_count.item(), 1)
        self.assertEqual(result.loss_sum.item(), 1.75)
        torch.testing.assert_close(compute.call_args.args[2], torch.tensor([[-100, -100, 43]]))
        self.assertEqual(compute.call_args.kwargs, {"chunk_size": 16, "ignore_index": -100, "backend": "ascendc_full"})
