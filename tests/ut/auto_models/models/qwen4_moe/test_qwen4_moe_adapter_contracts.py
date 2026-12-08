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
"""Qwen4-MoE adapter ownership contracts."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.recipe_spec import EP, TP
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.models.replacement import (
    ModuleReplacementRequest,
    apply_module_replacements,
    compile_module_replacements,
)
from tests.ut.dual_mode_dtensor.conftest import _meta_mesh


class _TinyPLE(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple_embedding = nn.Module()
        self.ple_embedding.ngram_embedding = nn.Embedding(32, 8)
        self.key_proj = nn.Linear(8, 8, bias=False)


class _TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ple = _TinyPLE()
        self.mlp = nn.Module()
        self.mlp.experts = _TinyExperts()
        self.mlp.gate = nn.Linear(8, 4, bias=False)


class _TinyExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(4, 8, 8))
        self.down_proj = nn.Parameter(torch.empty(4, 8, 4))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Return the input while preserving the Qwen4 expert call signature."""
        del top_k_index, top_k_weights
        return hidden_states


class _TinyQwen4(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen4_moe",
            architectures=["Qwen4MoeForConditionalGeneration"],
        )
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.norm = nn.LayerNorm(8)
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([_TinyLayer()])
        mixer = nn.Module()
        mixer.input_mix_weight_up = nn.Linear(4, 8, bias=False)
        mixer.input_mix_weight_down = nn.Linear(8, 4, bias=False)
        self.model.language_model.hyper_connection_mixer = mixer
        self.lm_head = nn.Linear(8, 32, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return the tiny fixture input unchanged."""
        return input_ids


@pytest.mark.parametrize("loss_parallel", [False, True])
def test_qwen4_tp_ep_shards_ple_experts_and_vocabulary(loss_parallel):
    """Feature: Qwen4 TP and EP ownership.
    Description: Plan a tiny Qwen4 model with the supported TP+EP topology.
    Expectation: PLE, expert, and vocabulary tensors use their intended axes.
    """
    model = _TinyQwen4()
    mesh = _meta_mesh((2, 2), ("dp", TP))
    plan = ShardingPlanner().plan(model, mesh, tp_size=2, ep_size=2, loss_parallel=loss_parallel)

    ple_fqn = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    assert plan.modules[ple_fqn].params["weight"][TP] == Shard(1)
    assert plan.modules[ple_fqn].out_src["output"][TP] == Shard(-1)
    assert plan.modules[ple_fqn].out_dst["output"][TP] == Replicate()
    experts = plan.modules["model.language_model.layers.0.mlp"]
    assert experts.params["experts.gate_up_proj"][EP] == Shard(0)
    assert TP not in experts.params["experts.gate_up_proj"]
    assert plan.modules["lm_head"].params["weight"][TP] == Shard(0)
    assert plan.modules["lm_head"].out_src["output"][TP] == Shard(-1)
    assert plan.modules["lm_head"].out_dst["output"][TP] == (Shard(-1) if loss_parallel else Replicate())
    assert experts.params["gate.weight"][TP] == Replicate()
    vision = plan.modules["model.visual"]
    assert vision.params["norm.weight"] == {TP: Replicate()}
    assert not vision.is_boundary
    assert "model.visual.norm" not in plan.modules
    assert plan.modules["model.language_model.layers.0.ple.key_proj"].params["weight"][TP] == Replicate()


@pytest.mark.parametrize("ep_size", [1, 2])
def test_qwen4_covers_hyper_connection_mixer_without_tp(ep_size):
    """Feature: Qwen4 FSDP plan without TP.
    Description: Plan Qwen4 with TP1, with and without expert parallelism.
    Expectation: Both mixer projections are declared without TP sharding or redistribution.
    """
    mesh = _meta_mesh((2, 1), ("dp", TP))
    plan = ShardingPlanner().plan(_TinyQwen4(), mesh, tp_size=1, ep_size=ep_size)

    prefix = "model.language_model.hyper_connection_mixer"
    for name in ("input_mix_weight_up", "input_mix_weight_down"):
        spec = plan.modules[f"{prefix}.{name}"]
        assert spec.params["weight"] == {TP: Replicate()}
        assert not spec.is_boundary


def test_qwen4_adapter_resolves_both_checkpoint_identities():
    """Feature: Qwen4 adapter discovery.
    Description: Resolve the multimodal and nested text configuration identities.
    Expectation: Both identities publish the same minimal TP ownership providers.
    """
    multimodal = get_model_adapter("qwen4_moe")
    text = get_model_adapter("qwen4_moe_text")

    assert multimodal.architecture == "Qwen4MoeForConditionalGeneration"
    assert text.architecture == "Qwen4MoeForCausalLM"
    assert multimodal.sharding is text.sharding
    assert multimodal.replacements is text.replacements is None
    assert multimodal.expert_parallel is None
    assert text.expert_parallel is None


@pytest.mark.parametrize("ep_size,variant", [(1, "local"), (4, "ep")])
def test_qwen4_recipe_selects_grouped_experts_and_preserves_weights(ep_size, variant):
    """Feature: Qwen4 official grouped-expert EP path.
    Description: Apply an explicit family replacement with and without EP.
    Expectation: The selected family member preserves checkpoint parameters.
    """
    model = _TinyQwen4()
    sparse_block = model.model.language_model.layers[0].mlp
    source = model.model.language_model.layers[0].mlp.experts
    source_parameters = tuple(source.parameters())
    context = {
        "tp_size": 4,
        "cp_size": 1,
        "ep_size": ep_size,
        "pp_size": 1,
        "num_layers": 1,
    }
    request = ModuleReplacementRequest(match=("*.mlp.experts",), target=GroupedExperts)
    plan = compile_module_replacements(model, overrides=(request,))

    model, conversions = apply_module_replacements(
        model,
        plan,
        context=context,
        weights_mapping=[],
    )

    experts = model.model.language_model.layers[0].mlp.experts
    assert model.model.language_model.layers[0].mlp is sparse_block
    build_info = get_family_build_info(experts)
    assert build_info is not None
    assert build_info.resolved.variant == variant
    assert tuple(experts.parameters()) == source_parameters
    assert len(conversions) == 2


def test_qwen4_tp_rejects_a_model_without_ple():
    """Feature: Qwen4 TP topology validation.
    Description: Request TP for a model that has no PLE embedding.
    Expectation: Planning fails instead of silently applying only the vocabulary shard.
    """
    model = _TinyQwen4()
    del model.model.language_model.layers[0].ple
    mesh = _meta_mesh((2,), (TP,))

    with pytest.raises(ValueError, match="requires a PLE ngram_embedding"):
        ShardingPlanner().plan(model, mesh, tp_size=2, loss_parallel=True)
