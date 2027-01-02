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
"""Real NPU smoke for native models, without claiming full Trainer acceptance."""

from __future__ import annotations

import json

import pytest
import torch
from transformers import DeepseekV32Config

from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32ForCausalLM


def test_native_deepseek_v32() -> None:
    """Train three tiny BF16 steps using actual attention/expert kernels on one device."""
    if not torch.npu.is_available():
        pytest.skip("Native DeepSeek accelerator smoke requires an Ascend NPU")
    torch.npu.set_device(0)
    torch.manual_seed(37)
    config = DeepseekV32Config.from_dict({
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 32,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "mlp_layer_types": ["dense", "sparse"],
        "index_n_heads": 4,
        "index_head_dim": 128,
        "index_topk": 512,
        "max_position_embeddings": 128,
        "use_cache": False,
        "attention_dropout": 0.0,
    })
    config.architectures = ["DeepseekV32ForCausalLM"]
    config._experts_implementation = "eager"  # pylint: disable=protected-access
    model = HyperAutoModelForCausalLM.from_config(
        config, model_factory=DeepseekV32ForCausalLM, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(dtype=torch.bfloat16)
    inputs = torch.arange(16, device="npu").unsqueeze(0)
    initial = model.lm_head.weight.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    losses = []
    for step in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        loss = model(inputs, labels=inputs).loss
        loss.backward()
        assert torch.isfinite(loss), f"Step {step} expected a finite loss, got {loss}"
        moe = model.model.layers[1].mlp
        for name, weight in (
            ("lm_head", model.lm_head.weight),
            ("experts.gate_up_proj", moe.experts.gate_up_proj),
            ("shared_experts.down_proj", moe.shared_experts.down_proj.weight),
        ):
            assert weight.grad is not None, f"Step {step} expected a gradient for {name}, got None"
            assert torch.isfinite(weight.grad).all(), f"Step {step} found a nonfinite gradient for {name}"
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    torch.npu.synchronize()
    assert not torch.equal(model.lm_head.weight, initial), f"lm_head remained unchanged after {len(losses)} steps"
    metrics = {"family": "deepseek_v32", "dtype": "bfloat16", "steps": 3, "losses": losses}
    print(json.dumps(metrics), flush=True)
