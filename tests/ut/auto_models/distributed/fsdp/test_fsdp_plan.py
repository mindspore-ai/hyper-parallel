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
"""FSDP plan contracts for decoder, MoE, multimodal and diffusion models."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from hyper_parallel.components.losses import ChunkedCausalLMLoss
from hyper_parallel.components.modules import MTPLayer, build_mtp
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec, prefetch_links
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models._transformers import model_builder
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan, transformer_fsdp_plan
from hyper_parallel.models.registry import get_model_adapter


def _layer(sparse=True):
    """Build a test layer with a dense MLP or an MoE block and Engram."""
    layer = nn.Module()
    layer.self_attn = nn.Linear(4, 4)
    layer.norm = nn.LayerNorm(4)
    layer.mlp = nn.Linear(4, 4)
    if sparse:
        layer.mlp = nn.Module()
        layer.mlp.gate = nn.Linear(4, 4)
        layer.mlp.shared_experts = nn.Linear(4, 4)
        layer.mlp.experts = nn.Linear(4, 4)
        layer.engram = nn.Module()
        layer.engram.embed = nn.Embedding(8, 4)
        layer.engram.wkv = nn.Linear(4, 4)
    return layer


def _model():
    model = nn.Module()
    model.config = SimpleNamespace(model_type="deepseek_v3")
    model.embed_tokens = nn.Embedding(8, 4)
    model.layers = nn.ModuleList([_layer(), _layer(False), _layer()])
    model.lm_head = nn.Linear(4, 8, bias=False)
    return model


def test_fixed_offset_across_dense_gap_keeps_norm_on_root():
    """Engram and Dense calls occupy positions without changing the four-unit MoE stride."""
    model = _model()
    manager = FSDP2Manager(FSDP2Config(), SimpleNamespace())
    units = manager._find_wrap_modules(model)
    owners = manager._resolve_parameter_owners(model, units)
    assert owners[model.layers[0].norm.weight] is model
    for unit in units:
        unit.module.set_modules_to_forward_prefetch = MagicMock()
        unit.module.set_modules_to_backward_prefetch = MagicMock()
    manager._configure_plan_prefetch(units)
    calls = [unit.module for unit in units]
    for index, module in enumerate(calls):
        ahead = calls[1:5] if index == 0 else calls[index + 4:index + 5]
        behind = calls[-5:-1][::-1] if index == len(calls) - 1 else ([calls[index - 4]] if index >= 4 else [])
        module.set_modules_to_forward_prefetch.assert_called_once_with(ahead)
        module.set_modules_to_backward_prefetch.assert_called_once_with(behind)


def test_checkpoint_paths_roles_and_explicit_boundaries():
    """Resolve real paths before installing wrappers, including disabled prefetch."""
    model = _model()
    model.layers[0] = checkpoint_wrapper(model.layers[0])
    plan = shared_first_fsdp_plan(model)
    assert [u.role for u in plan[3:7]] == ["attention", "shared_experts", "router", "experts"]
    assert all(model.get_submodule(u.fqn) is not None for u in plan)
    links = prefetch_links(plan, 1, 1)
    assert links[plan[3].fqn][0] == ("layers.1.self_attn",)
    assert links["lm_head"][1][0] == "layers.2.mlp.experts"
    assert all(pair == ((), ()) for pair in prefetch_links(plan, 0, 0).values())


def test_mtp_depths_preserve_trunk_prefetch_and_expert_order():
    """Feature: Multi-depth MTP with checkpointing.
    Description: Plan shared-first expert execution alongside a language stack.
    Expectation: The prediction branch preserves the original trunk plan and prefetch links.
    """
    model = _model()
    trunk = shared_first_fsdp_plan(model)
    model.predictor = build_mtp(2, layer_factory=lambda _: MTPLayer(4, _layer()))
    model.predictor.layers[0] = checkpoint_wrapper(model.predictor.layers[0])
    plan = shared_first_fsdp_plan(model)
    assert plan[:len(trunk)] == trunk
    depth_units = plan[len(trunk):]
    assert {unit.scope for unit in depth_units} == {"predictor.layers"}
    assert [unit.role for unit in depth_units] == [
        "engram_embed", "engram_wkv", "attention", "shared_experts", "router", "experts",
    ] * 2
    assert all(model.get_submodule(unit.fqn) is not None for unit in depth_units)
    links = prefetch_links(plan, 1, 1)
    assert {unit.fqn: links[unit.fqn] for unit in trunk} == prefetch_links(trunk, 1, 1)


def test_single_mtp_depth_and_tied_vocab_ownership():
    """Feature: Single-depth prediction with tied vocabulary.
    Description: Resolve FSDP owners on a model with a separate prediction branch.
    Expectation: The root retains shared tables and fusion parameters.
    """
    model = _model()
    model.lm_head.weight = model.embed_tokens.weight
    model.predictor = MTPLayer(4, _layer(False))
    manager = FSDP2Manager(FSDP2Config(), SimpleNamespace())
    units = manager._find_wrap_modules(model)
    branch = [unit for unit in units if unit.spec.scope == "predictor"]
    assert [unit.fqn for unit in branch] == ["predictor.mtp_block.self_attn", "predictor.mtp_block.mlp"]
    owners = manager._resolve_parameter_owners(model, units)
    assert owners[model.embed_tokens.weight] is model
    assert owners[model.predictor.eh_proj.weight] is model
    assert owners[model.predictor.mtp_block.mlp.weight] is model.predictor.mtp_block.mlp


def test_adapter_supplied_mtp_layers_and_appended_depth():
    """Feature: Model-supplied prediction depths.
    Description: Plan custom callable depths and an appended public layer together.
    Expectation: Both branches keep their own scopes and execution order.
    """
    model = _model()
    model.layers.append(MTPLayer(4, _layer(False)))
    model.draft = build_mtp(1, layer_factory=lambda _: _layer(False))
    plan = transformer_fsdp_plan(model)
    assert [unit.scope for unit in plan[-4:]] == ["layers.3", "layers.3", "draft.layers", "draft.layers"]
    assert [unit.role for unit in plan[-4:]] == ["attention", "dense_mlp"] * 2
    assert all(unit.scope == "layers" for unit in plan[:-4])


def test_tied_and_functional_weights_remain_on_root():
    """No child hook can materialize a projection read directly by a loss."""
    model = _model()
    model.lm_head.weight = model.embed_tokens.weight
    assert not {"embedding", "head"} & {u.role for u in transformer_fsdp_plan(model)}
    model.lm_head = nn.Linear(4, 8)
    model._hp_qwen3_moe_chunk_loss_bound = True
    assert "head" not in {u.role for u in transformer_fsdp_plan(model)}


@pytest.mark.parametrize("plan", [
    [FSDPUnitSpec("missing", "a")],
    [FSDPUnitSpec("lm_head", "a")] * 2,
    [FSDPUnitSpec("lm_head", "a", forward_prefetch=("missing",))],
    [FSDPUnitSpec("lm_head", "a", backward_prefetch=("lm_head",))],
])
def test_invalid_plan_rejected_before_wrapping(plan):
    """The complete boundary list must be unambiguous and closed over targets."""
    model = _model()
    model._hp_model_adapter_spec = SimpleNamespace(fsdp_plan=lambda _: plan)
    with pytest.raises(ValueError, match="fsdp_plan"):
        FSDP2Manager._find_adapter_declared_wrap_modules(model)


def test_vision_and_wan_stacks_are_independent():
    """Optional vision stays separate while the three Wan calls share a queue."""
    model = nn.Module()
    model.visual = nn.Module()
    model.visual.blocks = nn.ModuleList([_layer(), _layer()])
    model.blocks = nn.ModuleList([nn.Module(), nn.Module()])
    for block in model.blocks:
        block.attn1 = nn.Linear(4, 4)
        block.attn2 = nn.Linear(4, 4)
        block.ffn = nn.Linear(4, 4)
    plan = get_model_adapter("wan").fsdp_plan(model)
    links = prefetch_links(plan, 1, 1)
    assert links["visual.blocks.0"][0] == ("visual.blocks.1",)
    for name in ("attn1", "attn2", "ffn"):
        assert links[f"blocks.0.{name}"][0] == (f"blocks.1.{name}",)


@pytest.mark.parametrize("model_type", ["qwen3_5_moe_text", "qwen3_5_moe"])
def test_qwen3_5_moe_registered_plan(model_type):
    """Both specs prefetch shared experts before routing and isolate the vision stack."""
    model = _model()
    model.layers = nn.ModuleList([_layer(), _layer()])
    for layer in model.layers:
        del layer.engram
        layer.mlp.shared_expert = layer.mlp.shared_experts
        del layer.mlp.shared_experts
    if model_type == "qwen3_5_moe":
        model.visual = nn.Module()
        model.visual.patch_embed = nn.Linear(4, 4)
        model.visual.blocks = nn.ModuleList([_layer(), _layer()])
        model.visual.merger = nn.Linear(4, 4)
    plan = get_model_adapter(model_type).fsdp_plan(model)
    links = prefetch_links(plan, 1, 1)
    parts = ("self_attn", "mlp.shared_expert", "mlp.gate", "mlp.experts")
    assert links["embed_tokens"][0] == tuple(f"layers.0.{part}" for part in parts)
    for part in parts:
        assert links[f"layers.0.{part}"][0] == (f"layers.1.{part}",)
    if model_type == "qwen3_5_moe":
        assert links["visual.blocks.0"][0] == ("visual.blocks.1",)
        assert "visual.patch_embed" not in links and "visual.merger" not in links
        assert {u.fqn for u in plan if u.comm_fusion} == {"visual.blocks.0", "visual.blocks.1"}


@pytest.mark.parametrize("tower", ["vision", "vision_tower", "vision_model", "visual"])
def test_vit_fusion_does_not_spread_to_projectors_or_text(tower):
    """Fuse only standalone units inside the vision tower, including its terminal norm."""
    model = _model()
    vision = nn.Module()
    setattr(model, tower, vision)
    vision.layers = nn.ModuleList([_layer(), _layer()])
    vision.norm = nn.LayerNorm(4)
    model.mm_projector = nn.Linear(4, 4)
    plan = transformer_fsdp_plan(model)
    expected = {f"{tower}.layers.0", f"{tower}.layers.1"}
    if tower == "vision":
        expected.add("vision.norm")
    assert {unit.fqn for unit in plan if unit.comm_fusion} == expected


def test_qwen3_moe_48_layer_a5_schedule():
    """Check the 146 child units and both boundary fan-outs against the A5 policy."""
    model = _model()
    model.config.model_type = "qwen3_moe"
    model.layers = nn.ModuleList([_layer() for _ in range(48)])
    for layer in model.layers:
        del layer.engram
        del layer.mlp.shared_experts
    plan = get_model_adapter("qwen3_moe").fsdp_plan(model)
    assert len(plan) == 146
    links = prefetch_links(plan, 1, 1)
    parts = ("self_attn", "mlp.gate", "mlp.experts")
    assert links["embed_tokens"][0] == tuple(f"layers.0.{part}" for part in parts)
    assert links["lm_head"][1] == tuple(f"layers.47.{part}" for part in reversed(parts))
    assert links["layers.47.self_attn"][0] == ("lm_head",)
    assert links["layers.0.mlp.experts"][1] == ("embed_tokens",)
    for index in range(47):
        for part in parts:
            current, following = f"layers.{index}.{part}", f"layers.{index + 1}.{part}"
            assert links[current][0] == (following,)
            assert links[following][1] == (current,)


def test_chunk_loss_policy_known_before_loss_binding():
    """Feature: Functional output weights.
    Description: Inspect the FSDP plan before Trainer binds the chunked loss or runs MTP.
    Expectation: The root retains the output weights when the loss reads them directly.
    """
    config = SimpleNamespace(fsdp_config=FSDP2Config(), optimizer=SimpleNamespace(fp32_main_params=False),
                             loss_fn=SimpleNamespace(callable=ChunkedCausalLMLoss))
    setup = DistributedSetup.from_config(config, MeshContext(), strategy_enabled=True)
    assert setup.loss_reads_head_weight
    model = _model()

    def check_plan(module: nn.Module, *_args: object) -> nn.Module:
        """Inspect the plan before the loss reads the shared output weights."""
        assert "head" not in {u.role for u in transformer_fsdp_plan(module)}
        return module

    with patch.object(model_builder, "_apply_fsdp2_with_external", side_effect=check_plan) as apply:
        model_builder.apply_model_infrastructure(model, mesh=setup.mesh_context, distributed_setup=setup)
    apply.assert_called_once()
    model = _model()
    assert "head" in {u.role for u in transformer_fsdp_plan(model)}
    model.mtp_weight = 0.1
    assert "head" not in {u.role for u in transformer_fsdp_plan(model)}


def test_engram_uses_the_same_three_call_offset_as_moe():
    """Inserted Engram units cover the local router and experts in an ordinary MoE."""
    model = _model()
    model.layers[1] = _layer()
    del model.layers[1].engram
    for layer in model.layers:
        del layer.mlp.shared_experts
    links = prefetch_links(transformer_fsdp_plan(model), 1, 1)
    assert links["layers.0.engram.embed"][0] == ("layers.0.mlp.gate",)
    assert links["layers.0.engram.wkv"][0] == ("layers.0.mlp.experts",)
    assert links["layers.1.self_attn"][0] == ("layers.2.engram.embed",)
    assert links["layers.1.mlp.gate"][0] == ("layers.2.engram.wkv",)
    assert links["layers.1.mlp.experts"][0] == ("layers.2.self_attn",)
    assert links["layers.2.engram.wkv"][1] == ("layers.1.mlp.gate",)


def test_dense_stride_is_two_and_depth_is_directional():
    """One depth advances two calls and two depths advance four calls."""
    model = _model()
    model.layers = nn.ModuleList([_layer(False) for _ in range(3)])
    links = prefetch_links(transformer_fsdp_plan(model), 1, 2)
    assert links["layers.0.self_attn"][0] == ("layers.1.self_attn",)
    assert links["layers.2.mlp"][1] == ("layers.0.mlp",)
    assert links["layers.2.mlp"][0] == ()


def test_dense_prefix_uses_moe_offset_and_seeds_first_four_calls():
    """The first MoE router is included in the initial embedding requests."""
    model = _model()
    model.layers = nn.ModuleList([_layer(False), _layer(), _layer()])
    for layer in model.layers[1:]:
        del layer.engram
    links = prefetch_links(transformer_fsdp_plan(model), 1, 1)
    assert links["embed_tokens"][0] == ("layers.0.self_attn", "layers.0.mlp", "layers.1.self_attn", "layers.1.mlp.gate")
    assert links["layers.0.self_attn"][0] == ("layers.1.mlp.experts",)
    assert links["layers.0.mlp"][0] == ("layers.1.mlp.shared_experts",)
    assert links["layers.1.mlp.experts"][1] == ("layers.0.self_attn",)
    assert links["layers.1.mlp.shared_experts"][1] == ("layers.0.mlp",)
