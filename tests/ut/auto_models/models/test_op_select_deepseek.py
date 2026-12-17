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
"""Compare short CPU training runs through the real DeepSeek decoder loops."""

import logging
import tempfile
import unittest
from pathlib import Path

import torch
from transformers.models.deepseek_v32.configuration_deepseek_v32 import DeepseekV32Config
from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32ForCausalLM

from hyper_parallel.components.losses.aux_loss import aux_loss_scale_context, bind_aux_loss_scale
from hyper_parallel.components.modules import DeepseekSparseAttention
from hyper_parallel.components.ops import ops
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM
from tests.common.deepseek_attention import tiny_v41_config


class TestDeepseekTraining(unittest.TestCase):
    """Keep initial weights and training data fixed while changing operator selection."""

    def setUp(self) -> None:
        self.addCleanup(ops.set_backends, ops.get_backends())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(301)

    def test_v32(self) -> None:
        """The HF model with replaced attention trains with real packed DSA and student KL."""
        config = DeepseekV32Config(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=4,
            v_head_dim=8, index_n_heads=4, index_head_dim=8, index_topk=4, use_cache=False, dsa_loss_coeff=.1,
        )
        model = DeepseekV32ForCausalLM(config)
        for layer in model.model.layers:
            layer.self_attn = DeepseekSparseAttention(module=layer.self_attn)
        self._compare(model, ("packed_causal_topk", "absorbed_with_stats", "packed_sparse_teacher"))

    def test_v41(self) -> None:
        """Run a four-layer backbone covering sliding windows, compression and shared banks."""
        config = tiny_v41_config()
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory) / "engram.json"
            assets.write_text('{"layer_ids": []}', encoding="utf-8")
            config.v41_engram_assets_path = str(assets)
            model = DeepseekV41ForCausalLM(config)
            self._compare(model, ("compressed_causal_topk", "compressed_banks", "compressed_teacher"))

    def _compare(self, model, variants):
        """Compare native and automatic dispatch over identical SGD steps and initial weights."""
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        samples = torch.randint(2, 64, (3, 1, 12))
        families = ("dsa_indexer", "deepseek_sparse_attention", "dsa_indexer_kl")
        expected = {(family, variant, "native") for family, variant in zip(families, variants)}
        results = []
        for selections in (dict.fromkeys(families, "native"), {}):
            ops.set_backends(selections)
            model.load_state_dict(initial, strict=True)
            optimizer = torch.optim.SGD(model.parameters(), lr=.01, foreach=False)
            history = []
            for tokens in samples:
                optimizer.zero_grad(set_to_none=True)
                with aux_loss_scale_context():
                    loss = model(tokens, labels=tokens).loss
                    bind_aux_loss_scale(loss)
                    loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True,
                                                       foreach=False)
                self.assertTrue(expected.issubset(ops.used_backends()), ops.used_backends())
                optimizer.step()
                history.append((loss.item(), norm.item()))
            logging.getLogger(__name__).info("%s used=%s loss/grad_norm=%s", variants, ops.used_backends(), history)
            results.append((history, {key: value.clone() for key, value in model.state_dict().items()}))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
