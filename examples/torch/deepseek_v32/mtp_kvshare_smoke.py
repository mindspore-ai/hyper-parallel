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
"""Single-NPU MTP KVShare: actual CANN operands, gradients and replay parity."""

import argparse
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules import DeepseekSparseAttention, MTPLayer, MultiTokenPrediction
from hyper_parallel.components.modules.attention.deepseek_sparse_attention import deepseek_sparse_attention as dsa


class Decoder(nn.Module):
    """Native DSA with RoPE tables derived from the current MTP positions."""

    def __init__(self):
        super().__init__()
        config = SimpleNamespace(
            hidden_size=128, num_attention_heads=32, q_lora_rank=128, kv_lora_rank=512,
            qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
            index_n_heads=32, index_head_dim=128, index_topk=1024, num_hidden_layers=1,
            layer_idx=1, model_type="deepseek_v32", index_share_for_mtp_iteration=True,
            rotary_interleaved=False, dsa_loss_coeff=0.0,
        )
        self.attn = DeepseekSparseAttention(config=config)

    def forward(self, hidden_states, **kwargs):
        """Rotate only the current query in consumer iterations."""
        positions = kwargs["position_ids"].float()
        inv_freq = 10000 ** (-torch.arange(0, 64, 2, device=hidden_states.device).float() / 64)
        phases = positions.unsqueeze(-1) * inv_freq
        phases = torch.cat((phases, phases), -1)
        kwargs["position_embeddings"] = (phases.cos().to(hidden_states.dtype), phases.sin().to(hidden_states.dtype))
        return self.attn(hidden_states, **kwargs)[0]


def build():
    """Use a single trained MTP layer for three prediction steps."""
    layer = MTPLayer(128, Decoder())
    return MultiTokenPrediction([layer] * 3).to(device="npu", dtype=torch.bfloat16).train()


def run(device: int):
    """Validate kernel-coordinate safety, dense reference and checkpoint gradients."""
    torch.npu.set_device(device)
    torch.manual_seed(1648)
    torch.use_deterministic_algorithms(True)
    model, replay = build(), build()
    replay.load_state_dict(model.state_dict())
    embedding = nn.Embedding(64, 128).to(device="npu", dtype=torch.bfloat16)
    tokens = torch.randint(0, 64, (1, 129), device="npu")
    hidden = torch.randn(1, 129, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    replay_hidden = hidden.detach().clone().requires_grad_()
    sparse_op = dsa.dsa_sparse_attention
    records = []

    def record(*args, **kwargs):
        output = sparse_op(*args, **kwargs)
        records.append((args, output[0]))
        return output

    with patch.object(dsa, "dsa_sparse_attention", side_effect=record), \
            patch.object(dsa, "dsa_indexer", wraps=dsa.dsa_indexer) as indexer:
        output = model(hidden, tokens, embedding=embedding)
        if indexer.call_count != 1 or len(records) != 3:
            raise AssertionError("Expected one Indexer and three sparse-attention calls")
        sum(value.float().square().mean() for value in output.hidden_states).backward()
    embedding_grad = embedding.weight.grad.clone()
    embedding.zero_grad(set_to_none=True)
    actual = replay(replay_hidden, tokens, embedding=embedding, checkpoint_layers=True)
    sum(value.float().square().mean() for value in actual.hidden_states).backward()
    for left, right in zip(output.hidden_states, actual.hidden_states):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    torch.testing.assert_close(hidden.grad, replay_hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(embedding_grad, embedding.weight.grad, rtol=0, atol=0)
    for (name, left), (_, right) in zip(model.named_parameters(), replay.named_parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0, msg=name)
        if left.grad is not None and not torch.isfinite(left.grad).all():
            raise AssertionError(f"Nonfinite gradient: {name}")
    producer = records[0][0]
    for step, (args, kernel_output) in enumerate(records):
        q, key, qr, kr, indices, scale, _qends, kends = args
        if key is not producer[1] or kr is not producer[3] or kends.tolist() != [128]:
            raise AssertionError("Consumer replaced the producer KV bank")
        torch.testing.assert_close(indices, producer[4][:128-step], rtol=0, atol=0)
        # Indexer K exceeds sequence length, so every original causal prefix is
        # selected. Compare to an independent dense prefix reference on CPU.
        full_q = torch.cat((q, qr), -1).detach().float().cpu()[0]
        full_k = torch.cat((key, kr), -1).detach().float().cpu()[0]
        values = key.detach().float().cpu()[0]
        scores = torch.einsum("qhd,khd->hqk", full_q, full_k) * scale
        mask = torch.arange(128).unsqueeze(0) > torch.arange(128-step).unsqueeze(1)
        scores.masked_fill_(mask, -torch.inf)
        reference = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values)
        torch.testing.assert_close(kernel_output[0, ..., :512].float().cpu(), reference, rtol=0.03, atol=0.02)
    print("PASS: three-step CANN KVShare, fixed Top-K, dense-prefix reference, all gradients and exact replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    run(parser.parse_args().device)
