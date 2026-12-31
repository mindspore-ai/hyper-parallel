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
"""Check K3's optional training branch at document, media and stage boundaries."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.modules import MTPLayer
from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.models._transformers.checkpoint_loader import load_pretrained_weights
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights, apply_model_infrastructure
from hyper_parallel.models.kimi_k3.components.mtp import KimiMTPSequence
from hyper_parallel.models.kimi_k3.kimi_k3_spec import (
    MODEL_SPEC, export_checkpoint, export_hf_backbone, initialize_from_hf_backbone,
)
from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.pipeline import PipelineConfig, partition_model
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback


@pytest.fixture(name="joint_model")
def _joint_model(k3_config):
    """Use the Trainer's meta construction, including MTP norm and fusion initialization."""
    torch.manual_seed(321)
    k3_config.text_config.num_nextn_predict_layers = 1
    with torch.device("meta"):
        model = KimiK3ForConditionalGeneration(k3_config)
    return apply_model_infrastructure(model, is_meta_device=True, device=torch.device("cpu"))


def test_mixed_initialization_rules(k3_config):
    """Keep the text, patch, KDA, attention residual and depth-scaled expert rules distinct."""
    assert MODEL_SPEC.initialization(SimpleNamespace(config=k3_config)) is None
    text, vision = k3_config.text_config, k3_config.vision_config
    text.initializer_range = 0.018
    vision.initializer_range = 0.013
    vision.norm_type = "layernorm"
    vision.patch_embed_proj_bias = True
    with torch.device("meta"):
        model = KimiK3ForConditionalGeneration(k3_config)
    model = apply_model_infrastructure(model, is_meta_device=True, device=torch.device("cpu"))
    report = vars(model)["_hp_initialization_report"]
    rules = {name: item.rule for item in report for name in item.names}
    assert len(report) == len(rules) == len(model.state_dict())
    assert rules["vision_tower.patch_embed.pos_emb.weight"] == init_rules.normal(std=1)
    assert rules["vision_tower.patch_embed.proj.weight"] == init_rules.normal(std=0.013)
    assert rules["vision_tower.encoder.blocks.0.wo.weight"] == init_rules.normal(std=0.018)
    assert rules["language_model.model.layers.0.self_attn.A_log"] == init_rules.uniform(a=1, b=16, take_log=True)
    assert rules["language_model.model.layers.0.self_attention_res.projection"] == init_rules.zeros()
    assert rules["language_model.model.layers.1.block_sparse_moe.experts.down_proj"] == init_rules.normal(std=0.009)
    assert not model.vision_tower.patch_embed.proj.bias.count_nonzero()
    assert not model.get_input_embeddings().weight[text.pad_token_id].count_nonzero()
    assert not model.language_model.model.layers[0].self_attention_res.projection.count_nonzero()


def test_partial_import_only_initializes_missing_mtp(joint_model, tmp_path):
    """A same-layout partial import must not resample any of the loaded backbone."""
    state = joint_model.state_dict()
    backbone = {name: value.clone() for name, value in state.items() if ".mtp." not in name}
    actions = {name: "initialize" for name in state if ".mtp." in name}
    path = str(tmp_path / "model.safetensors")
    save_file(backbone, path)
    for value in state.values():
        value.fill_(float("nan"))
    result = load_pretrained_weights(joint_model, path, strict=False, missing_actions=actions)
    assert set(result.missing_keys) == set(actions)
    assert {key for item in vars(joint_model)["_hp_initialization_report"]
            if item.rule is not None for key in item.names} == set(actions)
    for name, value in backbone.items():
        torch.testing.assert_close(state[name], value, rtol=0, atol=0)
    assert all(state[name].isfinite().all() for name in actions)
    assert not joint_model.language_model.mtp.mtp_block.block_sparse_moe.gate.e_score_correction_bias.count_nonzero()


def test_model_initializes_main_and_draft_projections(k3_config, monkeypatch):
    """Feature: K3 main and prediction tower initialization.
    Description: Capture the model's projection weights before returning to the framework.
    Expectation: Neither projection changes after the model returns.
    """
    k3_config.text_config.num_nextn_predict_layers = 1
    with torch.device("meta"):
        model = KimiK3ForConditionalGeneration(k3_config)
    model.to_empty(device="cpu")
    language = model.language_model
    projections = (language.model.layers[0].self_attn.q_proj, language.mtp.mtp_block.self_attn.o_proj)
    native_init = model.initialize_weights
    expected = []

    def _capture_model_values() -> None:
        native_init()
        expected.extend(layer.weight.detach().clone() for layer in projections)

    monkeypatch.setattr(model, "initialize_weights", _capture_model_values)
    _initialize_model_weights(model)
    for projection, weight in zip(projections, expected, strict=True):
        torch.testing.assert_close(projection.weight, weight, rtol=0, atol=0)
    torch.testing.assert_close(language.mtp.enorm.weight, torch.ones_like(language.mtp.enorm.weight))


def test_disabled_mtp_matches_default(k3_config):
    """The default and an explicit zero keep the same initialized backbone and output API."""
    torch.manual_seed(101)
    plain = KimiK3ForConditionalGeneration(k3_config)
    torch.manual_seed(101)
    k3_config.text_config.num_nextn_predict_layers = 0
    disabled = KimiK3ForConditionalGeneration(k3_config)
    assert disabled.language_model.mtp is None
    assert not any(".mtp." in key for key in disabled.state_dict())
    torch.testing.assert_close(disabled.state_dict(), plain.state_dict(), rtol=0, atol=0)
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(disabled(input_ids=ids, labels=ids).loss, plain(input_ids=ids, labels=ids).loss)


@pytest.mark.parametrize("depth,weight", [(2, 0.3), (True, 0.3), (1, 0), (1, float("nan"))])
def test_reject_invalid_mtp(k3_config, depth, weight):
    """A disabled auxiliary objective must never silently train a second router."""
    k3_config.text_config.num_nextn_predict_layers = depth
    k3_config.text_config.mtp_loss_scaling_factor = weight
    with pytest.raises(ValueError, match="num_nextn_predict_layers|mtp_loss_scaling_factor"):
        KimiK3ForConditionalGeneration(k3_config)


def test_document_lookahead():
    """A masked next input can still provide context for the following supervised token."""
    features = torch.arange(16.).view(1, 8, 2).requires_grad_()
    labels = torch.tensor([[12, 13, 14, -100, -100, 23, -100, -100]])
    padding = torch.tensor([[False] * 7 + [True]])
    packed = SimpleNamespace(start=0, end=8, global_offsets=(0, 4, 8))
    future, targets, excluded = KimiMTPSequence()(features, labels, padding, packed)
    assert targets.tolist() == [[13, 14, -100, -100, 23, -100, -100, -100]]
    assert excluded.tolist() == [[False, False, False, True, False, False, True, True]]
    assert torch.count_nonzero(future[excluded]) == 0
    future.sum().backward()
    assert features.grad[0, :, 0].tolist() == [0, 1, 1, 1, 0, 1, 1, 0]


def test_unpacked_cp_rejects_local_labels(joint_model):
    """A locally shifted target would silently discard the token on the next rank."""
    ids = torch.tensor([[1, 2, 3]])
    joint_model.language_model.mtp.sequence.cp_mesh = SimpleNamespace()
    with pytest.raises(ValueError, match="CP requires shift_labels"):
        joint_model(input_ids=ids, labels=ids)


def test_chunked_auxiliary_loss(joint_model):
    """A non-uniform last chunk must preserve both feature and shared-head gradients."""
    lm = joint_model.language_model
    lm.mtp.chunk_size = 6
    hidden = torch.randn(2, 7, 16, requires_grad=True)
    targets = torch.randint(0, 32, (2, 7))
    targets[0, 1:4] = -100
    full = F.cross_entropy(lm.lm_head(hidden).flatten(0, 1), targets.flatten(), reduction="sum")
    inputs = (hidden, lm.lm_head.weight)
    # torch checkpoint infers its default accelerator when all inputs are on CPU.
    previous = DefaultDeviceType.get_device_type()
    try:
        DefaultDeviceType.set_device_type("cpu")
        actual = lm.mtp._loss_sum(lm.lm_head, hidden, targets)  # pylint: disable=protected-access
        torch.testing.assert_close(actual, full)
        torch.testing.assert_close(torch.autograd.grad(0.1 * actual, inputs), torch.autograd.grad(0.1 * full, inputs))
    finally:
        DefaultDeviceType.set_device_type(previous)


def test_shared_head_and_denominator(joint_model):
    """Compare against two full CEs on an uneven batch, including a row without auxiliary targets."""
    lm = joint_model.language_model
    branch = lm.mtp
    assert isinstance(branch, MTPLayer) and not branch.mtp_block.is_linear_attn
    assert branch.mtp_block.is_moe and branch.mtp_block.block_size is None
    ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    labels = torch.tensor([[2, 3, 4, -100], [6, 7, 8, -100]])
    mask = torch.tensor([[1, 0, 1, 0], [1, 0, 0, 0]])
    predictions = []
    branch.register_forward_hook(lambda _m, _args, output: predictions.append(output))
    plain = joint_model(input_ids=ids)
    assert plain.loss is None and not predictions
    result = joint_model(input_ids=ids, shift_labels=labels, supervision_mask=mask)
    torch.testing.assert_close(plain.logits, result.logits)
    main = F.cross_entropy(result.logits[mask.bool()], labels[mask.bool()], reduction="sum")
    draft = F.cross_entropy(lm.lm_head(predictions[0])[0, 1:2], torch.tensor([4]))
    torch.testing.assert_close(result.loss, (main + 0.3 * draft) / 3)
    result.loss.backward()
    assert branch.eh_proj.weight.grad.abs().sum() > 0
    MoEMonitorCallback(joint_model).on_step_end()
    assert branch.mtp_block.block_sparse_moe.quantile_balancer.update_count == 1
    assert joint_model(input_ids=ids, shift_labels=labels.fill_(-100)).loss.item() == 0


def test_auxiliary_media_gradient(joint_model):
    """Detach the trunk input to isolate the lookahead gradient through real projected pixels."""
    ids = torch.tensor([[1, 31, 2, 3]])
    pixels = torch.randn(16, 3, 2, 2, requires_grad=True)
    calls = []
    joint_model.vision_tower.register_forward_hook(lambda *_: calls.append(1))
    lm = joint_model.language_model
    lm.mtp.register_forward_pre_hook(lambda _m, args: (args[0].detach(), args[1]))
    result = joint_model(input_ids=ids, labels=ids, pixel_values=pixels, grid_thws=torch.tensor([[1, 4, 4]]))
    main = F.cross_entropy(result.logits[0, 4:6], ids[0, 2:])
    (result.loss - main).backward()
    assert calls == [1] and pixels.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in joint_model.mm_projector.parameters())


def test_pipeline_mtp_ownership(joint_model):
    """The final stage trains the branch and sends both embedding gradients back to the first."""
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    stages = []
    state = joint_model.state_dict()
    for rank in range(2):
        with torch.device("meta"):
            stage = KimiK3ForConditionalGeneration(joint_model.config)
        context = build_module_context(model_spec=MODEL_SPEC, config=stage.config)
        stage, _ = prepare_model_components(stage, context)
        partition_model(stage, SimpleNamespace(pp_rank=rank, pp_size=2), PipelineConfig(split_points=[1]))
        stage = apply_model_infrastructure(stage, is_meta_device=True, device=torch.device("cpu"))
        local_names = {name for item in vars(stage)["_hp_initialization_report"] for name in item.names}
        assert local_names == set(stage.state_dict())
        stage.load_state_dict({name: state[name] for name in local_names}, strict=True)
        stages.append(stage)
    assert stages[0].language_model.mtp is None
    plan = MODEL_SPEC.fsdp_plan(stages[1])
    assert not any(unit.role == "head" for unit in plan)
    assert [unit.role for unit in plan if ".mtp." in unit.fqn] == ["attention", "router", "experts", "shared_experts"]
    activations = stages[0](input_ids=ids)
    assert len(activations) == 3
    staged = stages[1](pipeline_inputs=activations, labels=ids)
    full = joint_model(input_ids=ids, labels=ids)
    torch.testing.assert_close(staged.loss, full.loss)
    staged.loss.backward()
    full.loss.backward()
    for stage in stages:
        for name, param in stage.named_parameters():
            torch.testing.assert_close(param.grad, joint_model.get_parameter(name).grad)


def test_mtp_checkpoint_policy(joint_model, tmp_path):
    """Never drop the new weights without an explicit request to export a released-format backbone."""
    state = joint_model.state_dict()
    assert export_checkpoint(joint_model, state, False)[0] is state
    with pytest.raises(ValueError, match="backbone-only"):
        export_checkpoint(joint_model, state, None)
    config, backbone = export_hf_backbone(joint_model, state)
    assert config.text_config.num_nextn_predict_layers == 0
    assert joint_model.config.text_config.num_nextn_predict_layers == 1
    assert not any(".mtp." in key for key in backbone)
    assert any(".mtp." in key for key in state)
    path = str(tmp_path / "model.safetensors")
    save_file({k: t.contiguous() for k, t in backbone.items()}, path)
    with torch.device("meta"):
        fresh = KimiK3ForConditionalGeneration(joint_model.config)
    fresh = apply_model_infrastructure(fresh, is_meta_device=True, device=torch.device("cpu"))
    initial = deepcopy(fresh.language_model.mtp.state_dict())
    initialize_from_hf_backbone(fresh, path)
    torch.testing.assert_close(fresh.language_model.mtp.state_dict(), initial, rtol=0, atol=0)
    for name, value in fresh.state_dict().items():
        if ".mtp." not in name:
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    del backbone["language_model.lm_head.weight"]
    save_file({k: t.contiguous() for k, t in backbone.items()}, path)
    with pytest.raises(RuntimeError, match="lm_head"):
        initialize_from_hf_backbone(fresh, path)
    save_file({"language_model.mtp.eh_proj.weight": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="backbone-only"):
        initialize_from_hf_backbone(fresh, path)
