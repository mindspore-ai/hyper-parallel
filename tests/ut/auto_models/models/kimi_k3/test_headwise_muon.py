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

"""K3 Per-Head Muon recipe, parameter routing and numerical checks."""

from pathlib import Path

import pytest
import torch
from torch import nn

from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.models import kimi_k3
from hyper_parallel.models.kimi_k3.components.headwise_muon import build_per_head_muon
from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration
from hyper_parallel.trainer.config.parser import load_training_config


@pytest.fixture(name="model")
def _model(k3_config) -> KimiK3ForConditionalGeneration:
    """Make the two MLA bottlenecks unequal and the vision head width distinct from KDA."""
    k3_config.text_config.q_lora_rank = 12
    k3_config.text_config.v_head_dim = 4
    k3_config.vision_config.qkv_hidden_size = 24
    return KimiK3ForConditionalGeneration(k3_config)


def test_recipe_per_head_step(model):
    """Compare two steps against an optimizer with one independent parameter per head."""
    training = load_training_config(Path(kimi_k3.__file__).with_name("recipe") / "kimi_k3_crop.yaml")
    optimizer = training.optimizer.target.build(model=model).get_optimizer()
    muon, = (opt for opt in optimizer.chained_optimizers if isinstance(opt, Muon))
    assert muon.defaults["lr"] == 1e-5
    assert muon.defaults["weight_decay"] == 0.0
    assert muon.defaults["ns_variant"] == "legacy"
    groups = {p.model_name: opt for opt in optimizer.chained_optimizers for g in opt.param_groups for p in g["params"]}
    layer = "language_model.model.layers.0."
    for name in ("self_attn.q_conv1d.weight", "mlp_res.projection"):
        assert isinstance(groups[layer + name], AdamW), f"{name} should use AdamW"
    weight = model.get_parameter(layer + "self_attn.q_proj.weight")
    assert groups[layer + "self_attn.q_proj.weight"] is muon, "KDA query should use Muon"
    heads = [nn.Parameter(t.clone()) for t in weight.detach().chunk(2)]
    reference = Muon(heads, lr=1e-5, weight_decay=0.0, ns_variant="legacy")
    generator = torch.Generator().manual_seed(50)
    for _ in range(2):
        weight.grad = torch.randn(weight.shape, generator=generator)
        for head, grad in zip(heads, weight.grad.chunk(2)):
            head.grad = grad.clone()
        optimizer.step()
        reference.step()
        torch.testing.assert_close(weight, torch.cat(heads), rtol=0, atol=1e-7)


def test_logical_views(model):
    """Check all view layouts against real checkpoint names, dimensions and storage."""
    builder = build_per_head_muon(model, adamw_config={"lr": 1e-4}, muon_config={"muon_ns_steps": 3})
    assert builder.muon_config["lr"] == 1e-4 and builder.muon_config["ns_steps"] == 3, "Muon overrides lost"
    reshape = builder.muon_config["reshape_fn"]
    layers = "language_model.model.layers."
    layouts = {
        layers + "0.self_attn.k_proj.weight": [(2, 8, 16)],
        layers + "0.self_attn.v_proj.weight": [(2, 8, 16)],
        layers + "1.self_attn.q_b_proj.weight": [(2, 8, 12)],
        layers + "1.self_attn.kv_b_proj.weight": [(4, 4, 4)],
        layers + "1.self_attn.linear_qkv.weight": [(12, 16), (8, 16)],
        "vision_tower.encoder.blocks.0.wqkv.weight": [(6, 12, 16)],
        layers + "1.block_sparse_moe.experts.gate_up_proj": [(8, 8, 8)],
        layers + "1.block_sparse_moe.experts.down_proj": [(4, 8, 8)],
        layers + "0.self_attn.o_proj.weight": [(16, 16)],
    }
    for name, expected in layouts.items():
        matrix = model.get_parameter(name)
        blocks = reshape(name, matrix)
        shapes = [tuple(t.shape) for t in blocks]
        assert shapes == expected, f"{name} expected {expected}, got {shapes}"
        assert all(t.untyped_storage() is matrix.untyped_storage() for t in blocks), f"{name} was copied"
        torch.testing.assert_close(torch.cat([t.flatten() for t in blocks]), matrix.flatten(), msg=name)


def test_interleaved_unequal_keys_and_values(model):
    """K and V views must update their own rows in every head."""
    model.config.text_config.v_head_dim = 2
    reshape = build_per_head_muon(model, adamw_config={}).muon_config["reshape_fn"]
    matrix = torch.zeros(12, 3)
    keys, values = reshape("self_attn.kv_b_proj.weight", matrix)
    keys.fill_(1)
    values.fill_(2)
    expected = torch.tensor([1., 1., 1., 1., 2., 2.] * 2)
    torch.testing.assert_close(matrix, expected[:, None].expand_as(matrix))


def test_reject_invalid_layout(model):
    """A partial head or an overriding callback must never silently change the algorithm."""
    reshape = build_per_head_muon(model, adamw_config={}).muon_config["reshape_fn"]
    model.config.vision_config.qkv_hidden_size = 15
    with pytest.raises(ValueError, match="vision QKV"):
        build_per_head_muon(model, adamw_config={})
    with pytest.raises(ValueError, match="whole"):
        reshape("self_attn.q_proj.weight", torch.empty(5, 8))
    with pytest.raises(ValueError, match="bottleneck"):
        reshape("self_attn.linear_qkv.weight", torch.empty(9, 8))
    with pytest.raises(ValueError, match="gate/up"):
        reshape("experts.gate_up_proj", torch.empty(2, 7, 4))
    with pytest.raises(ValueError, match="reshape_fn"):
        build_per_head_muon(model, adamw_config={}, muon_config={"muon_reshape_fn": None})
