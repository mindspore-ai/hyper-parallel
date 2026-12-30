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
"""Standalone K3 graph tests without a local HF modeling repository or NPU."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from transformers import AutoConfig, PretrainedConfig

from hyper_parallel.codegen.planner_overlay import CodegenShardingPlanner
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.modules import (
    AttentionResidual, AttentionResidualModule, GatedMultiLatentAttention, KimiDeltaAttention, MLP, RMSNorm,
    RMSNormModule,
)
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard, StridedShard
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models import HyperAutoModelForCausalLM, kimi_k3
from hyper_parallel.models._transformers import auto_model
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.kimi_k3.components.headwise_muon import build_per_head_muon
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.data.batch import KimiK3OmniBatch, KimiK3OmniCollator
from hyper_parallel.models.kimi_k3.data.omni_transform import KimiK3OmniTransform
from hyper_parallel.models.kimi_k3.data.packed_runtime import KimiK3PackedRuntime
from hyper_parallel.models.kimi_k3.kimi_k3_spec import export_checkpoint
from hyper_parallel.models.kimi_k3.modeling_kimi_k3 import (
    KimiK3ForConditionalGeneration, KimiLinearModel,
)
from hyper_parallel.models.module_build import model_weight_mapping, prepare_model_components
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback
from hyper_parallel.trainer.config.parser import load_training_config


def _hf_config(path, **kwargs):
    """Exercise the Transformers subconfig merge with a local stand-in for the published dimensions."""
    assert path == "moonshotai/Kimi-K3", f"Unexpected K3 model ID {path!r}"
    quantization = {"format": "mxfp4-pack-quantized"}
    text = PretrainedConfig.from_dict({
        "num_hidden_layers": 93, "hidden_size": 7168, "num_experts": 896, "num_experts_per_token": 16,
        "moe_intermediate_size": 3072, "vocab_size": 163840, "quantization_config": quantization,
    })
    return PretrainedConfig.from_dict({
        "architectures": ["KimiK3ForConditionalGeneration"],
        "text_config": text,
        "vision_config": PretrainedConfig.from_dict({"vt_num_hidden_layers": 27}),
        "quantization_config": quantization,
    }, **kwargs)


@pytest.mark.parametrize("filename, expected", [
    ("kimi_k3.yaml", (93, 7168, 896, 16, 3072, 27)),
    ("kimi_k3_crop.yaml", (13, 896, 112, 8, 384, 3)),
])
def test_training_recipe(monkeypatch, filename, expected):
    """Resolve the Trainer YAML and check the training dimensions without materializing weights."""
    monkeypatch.setattr(AutoConfig, "from_pretrained", _hf_config)
    monkeypatch.setattr(auto_model, "_current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(auto_model, "instantiate_infrastructure", lambda **kwargs: (None, None))
    monkeypatch.setattr(HyperAutoModelForCausalLM, "_build_model", lambda *args, **kwargs: kwargs)
    training = load_training_config(Path(kimi_k3.__file__).with_name("recipe") / filename)
    assert training.optimizer.target.callable is build_per_head_muon, f"{filename} lost per-head Muon"
    block_size = training.model.config_overrides["text_config"].get("attn_res_block_size")
    assert block_size == (5 if filename == "kimi_k3_crop.yaml" else None), f"{filename} uses {block_size=}"
    assert training.dataset.data_transform.callable is KimiK3OmniTransform
    assert training.dataloader.collate_fn.callable is KimiK3OmniCollator
    assert training.dataloader.get_batch.callable is KimiK3OmniBatch
    assert training.dataloader.get_batch.runtime_input_adapter.callable is KimiK3PackedRuntime
    assets = training.dataset.model_assets
    assert training.model.pretrained_model_name_or_path == assets.pretrained_model_name_or_path == "moonshotai/Kimi-K3"
    assert training.model.revision == assets.revision, f"{filename} processor and model revisions must agree"
    built = training.model.build()
    assert not built["load_base_model"], f"{filename} must not load the released MXFP4 checkpoint"
    config = built["hf_config"]
    assert config.k3_vision_enabled is True, f"{filename} must enable vision by default"
    backend = getattr(config.vision_config, "_attn_implementation", None)
    assert backend == "sdpa", f"{filename} expected sdpa vision attention, got {backend}"
    assert config.text_config.vocab_size == 163840, f"{filename} lost the original vocabulary"
    text = config.text_config
    assert training.ops["kda"] == training.ops["causal_conv1d"] == "ascendc", f"{filename} has unexpected KDA backends"
    actual = (text.num_hidden_layers, text.hidden_size, text.num_experts, text.num_experts_per_token,
              text.moe_intermediate_size, config.vision_config.vt_num_hidden_layers)
    assert actual == expected, f"{filename} dimensions mismatch, expected {expected}, got {actual}"
    for owner in (config, text):
        assert getattr(owner, "quantization_config", None) is None, f"{filename} retained checkpoint quantization"


def test_mpipe_replicated_vision() -> None:
    """Allow a TP and CP sharded decoder to use a replicated vision tower."""
    recipe = Path(kimi_k3.__file__).with_name("recipe") / "kimi_k3_crop.yaml"
    training = load_training_config(recipe, cli_overrides=[
        "--training.global_batch_size=8", "--accelerator.pp_size=2", "--accelerator.tp_size=2",
        "--accelerator.cp_size=2", "--fsdp_config.dp_shard_size=2", "--pipeline.schedule=mpipe",
        "--pipeline.owner_backward=true", "--dataloader.get_batch.mpipe=true",
    ])
    parallel = training.accelerator
    assert training.pipeline.owner_backward and training.dataloader.get_batch.mpipe
    assert parallel.tp_size == parallel.cp_size == 2 and not parallel.encoder_parallel.enabled


def test_recipe_backend_overrides(k3_config):
    """Propagate the eager reference override to every block and keep short convolution independent."""
    recipe = Path(kimi_k3.__file__).with_name("recipe") / "kimi_k3_crop.yaml"
    overrides = ["--model.config_overrides.vision_config.attn_implementation=eager", "--ops.kda=native"]
    training = load_training_config(recipe, cli_overrides=overrides)
    assert (training.ops["kda"], training.ops["causal_conv1d"]) == ("native", "ascendc"), f"Got {training.ops}"
    vision = k3_config.vision_config
    vision.vt_num_hidden_layers = 2
    vision.attn_implementation = training.model.config_overrides["vision_config"]["attn_implementation"]
    tower = TemporalVisionTransformer(config=PretrainedConfig(**vars(vision)))
    actual = [block.attn_implementation for block in tower.encoder.blocks]
    assert actual == ["eager", "eager"], f"Unexpected attention backends {actual}"


def test_attention_cp_overrides(k3_config):
    """Route independent recipe options to KDA, trunk MLA and the optional MTP MLA."""
    recipe = Path(kimi_k3.__file__).with_name("recipe") / "kimi_k3_crop.yaml"
    training = load_training_config(recipe, cli_overrides=[
        "--accelerator.cp_size=4", "--model.config_overrides.text_config.kda_cp.ulysses_degree=1",
        "--model.config_overrides.text_config.kda_cp.state_cp_method=allgather",
        "--model.config_overrides.text_config.mla_cp.strategy=latent_kv_head",
        "--model.config_overrides.text_config.mla_cp.ulysses_degree=2",
        "--model.config_overrides.text_config.mla_cp.kv_exchange=all_to_all_v",
        "--model.config_overrides.text_config.mla_cp.overlap=true",
    ])
    options = training.model.config_overrides["text_config"]
    text = k3_config.text_config
    text.kda_cp, text.mla_cp = options["kda_cp"], options["mla_cp"]
    text.num_nextn_predict_layers = 1
    model = KimiK3ForConditionalGeneration(k3_config, context={"cp_size": training.accelerator.cp_size})
    kda, mla = model.language_model.model.layers
    attn = kda.self_attn
    actual = (attn.ulysses_degree, attn.convolve_after_exchange, attn.state_backend, attn.state_cp_method)
    expected = (1, False, "ascendc", "allgather")
    assert actual == expected, f"KDA CP mismatch, {expected=}, {actual=}"
    for block in (mla, model.language_model.mtp.mtp_block):
        plan = block.self_attn.cp_plan
        actual = (plan.ulysses_degree, plan.strategy, plan.overlap, plan.all_gather_degree, plan.kv_exchange)
        expected = (2, "latent_kv_head", True, 2, "all_to_all_v")
        assert actual == expected, f"MLA CP mismatch, {expected=}, {actual=}"


@pytest.mark.parametrize("cp_size", [1, 2])
def test_decoder_uses_common_rms_norm(k3_config, cp_size):
    """Check the shared RMSNorm family and the distinct decoder and MLA epsilon values."""
    text = k3_config.text_config
    decoder = KimiLinearModel(text, context={"cp_size": cp_size})
    layer = decoder.layers[1]
    norms = [(decoder.norm, text.hidden_size, text.rms_norm_eps)]
    for block in decoder.layers:
        norms.extend((module, text.hidden_size, text.rms_norm_eps)
                     for module in (block.input_layernorm, block.post_attention_layernorm))
    norms.extend([
        (layer.block_sparse_moe.routed_expert_norm, text.routed_expert_hidden_size, text.rms_norm_eps),
        (layer.self_attn.q_a_layernorm, text.q_lora_rank, 1e-6),
        (layer.self_attn.kv_a_layernorm, text.kv_lora_rank, 1e-6),
    ])
    for module, width, eps in norms:
        target = get_family_build_info(module).request.target
        assert target is RMSNorm, f"Expected RMSNorm, got {target}"
        assert module.eps == eps, f"Expected epsilon {eps}, got {module.eps}"
        assert module.weight.shape == (width,), f"Expected shape {(width,)}, got {module.weight.shape}"
        assert list(module.state_dict()) == ["weight"], f"Expected only weight, got {list(module.state_dict())}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_decoder_rms_norm_scaling(k3_config, dtype, weight_dtype):
    """Check native RMSNorm output and both gradients with non-unit scales."""
    decoder = KimiLinearModel(k3_config.text_config)
    first, second = decoder.layers
    for norm in (first.input_layernorm, second.post_attention_layernorm, decoder.norm,
                 second.block_sparse_moe.routed_expert_norm, second.self_attn.kv_a_layernorm):
        _check_rms_norm_scaling(norm.to(dtype=weight_dtype), dtype)


def _check_rms_norm_scaling(norm: torch.nn.Module, dtype: torch.dtype) -> None:
    """Compare one decoder norm and both gradients with the FP32 reference."""
    width = norm.weight.numel()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.91, 1.13, width))
    x = torch.linspace(-1.3, 1.7, 6 * width, dtype=dtype).reshape(2, 3, width).requires_grad_()
    grad = torch.linspace(-1.1, 1.0, x.numel(), dtype=dtype).reshape_as(x)
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.eps)
    expected = (normalized * norm.weight.float()).to(dtype)
    actual = norm(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, norm.weight), grad),
                               torch.autograd.grad(expected, (x, norm.weight), grad), rtol=0, atol=0)


@pytest.mark.parametrize("fully_sharded", [False, True])
def test_embedding_padding_initialization(k3_config, fully_sharded, monkeypatch):
    """TP-local forward row 15 and global initialization row 31 refer to the same token."""
    k3_config.text_config.pad_token_id = 31
    model = KimiK3ForConditionalGeneration(k3_config)
    embedding = model.get_input_embeddings()
    embedding.padding_idx = 15
    local = torch.empty(16, k3_config.text_config.hidden_size)
    if fully_sharded:
        # Put the test process at (DP=1, TP=1), owning vocabulary rows 24 through 31.
        monkeypatch.setattr("hyper_parallel.core.dtensor.dtensor._LAYOUT_CACHE", {})
        mesh = DeviceMesh("cpu", [[3, 2], [1, 0]], mesh_dim_names=("dp", "tp"), _init_backend=False)
        local = DTensor.from_local(local[8:], mesh, (StridedShard(0, 2), Shard(0)))
    embedding.weight = torch.nn.Parameter(local)
    model.initialize_weights()
    weight = embedding.weight.to_local() if fully_sharded else embedding.weight
    torch.testing.assert_close(weight[-1], torch.zeros_like(weight[-1]), rtol=0, atol=0)
    assert weight[:-1].ne(0).any(dim=1).all()
    assert embedding.padding_idx == 15


def _check_attention_residuals(decoder: KimiLinearModel) -> None:
    """Check the common family's initialization at all three residual sites."""
    residuals = [decoder.output_attn_res]
    for layer in decoder.layers:
        residuals.extend((layer.self_attention_res, layer.mlp_res))
    for module in residuals:
        assert isinstance(module, AttentionResidualModule)
        assert get_family_build_info(module).request.target is AttentionResidual
        assert module.eps == decoder.config.rms_norm_eps
        torch.testing.assert_close(module.projection, torch.zeros_like(module.projection), rtol=0, atol=0)
        torch.testing.assert_close(module.norm_weight, torch.ones_like(module.norm_weight))


@pytest.mark.parametrize("block_size", [2, None])
def test_direct_graph(k3_config, block_size):
    """Verify module choice, media alignment, training gradients and QB lifecycle."""
    torch.manual_seed(71)
    k3_config.text_config.attn_res_block_size = block_size
    with torch.device("meta"):
        model = KimiK3ForConditionalGeneration(k3_config)
    model.to_empty(device="cpu")
    _initialize_model_weights(model)
    first, second = model.language_model.model.layers
    for module, factory in ((first.self_attn, KimiDeltaAttention), (first.mlp, MLP),
                            (second.self_attn, GatedMultiLatentAttention), (second.block_sparse_moe, KimiLatentMoE)):
        assert get_family_build_info(module).request.target is factory
    assert first.self_attn.num_heads == 2
    if block_size:
        _check_attention_residuals(model.language_model.model)
        assert all(not p.requires_grad for p in first.self_attention_res.parameters())
        assert all(p.requires_grad for p in second.self_attention_res.parameters())
    else:
        assert not any(isinstance(m, AttentionResidualModule) for m in model.modules())
    pixels = torch.randn(16, 3, 2, 2, requires_grad=True)
    ids = torch.tensor([[1, 31, 31, 31, 31, 2, 3]])
    grid = torch.tensor([[1, 4, 4]])
    with pytest.raises(ValueError, match="image_feature_indices"):
        model(input_ids=ids, pixel_values=pixels, image_grid_thw=grid)
    result = model(
        input_ids=ids, pixel_values=pixels, image_grid_thw=grid,
        image_feature_indices=torch.tensor([-1, 0, 1, 2, 3, -1, -1]),
        shift_labels=torch.tensor([[-100, -100, -100, -100, 2, 3, -100]]),
    )
    assert result.logits.shape == (1, 7, 32)
    result.loss.backward()
    assert pixels.grad is not None and torch.isfinite(pixels.grad).all()
    assert first.self_attn.o_proj.weight.grad is not None
    assert second.self_attn.linear_qkv.weight.grad is not None
    if block_size:
        output = model.language_model.model.output_attn_res
        for residual in (first.mlp_res, second.self_attention_res, second.mlp_res, output):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in residual.parameters())
    balancer = second.block_sparse_moe.quantile_balancer
    assert balancer.update_count == 0
    model.eval()
    with torch.no_grad():
        text = model.get_input_embeddings()(ids)
        image, = model.mm_projector(model.vision_tower(pixels, grid))
        fused = torch.cat((text[:, :1], image.unsqueeze(0), text[:, 5:]), dim=1)
        expected = model.language_model(
            inputs_embeds=fused, labels=torch.tensor([[1, -100, -100, -100, -100, 2, 3]]),
        )
        # The HF processor uses one placeholder where Omni supplies four image tokens.
        hf_ids = torch.tensor([[1, 31, 2, 3]])
        loss, logits, states = model(
            hf_ids, pixel_values=pixels, grid_thws=grid, labels=hf_ids, return_dict=False, output_hidden_states=True,
        )
    torch.testing.assert_close(logits, result.logits)
    torch.testing.assert_close(loss, result.loss)
    assert len(states) == k3_config.text_config.num_hidden_layers + 1
    torch.testing.assert_close(result.logits, expected.logits)
    torch.testing.assert_close(result.loss, expected.loss)
    model.train()
    MoEMonitorCallback(model).on_step_end()
    assert balancer.update_count == 1


def test_text_only_vision_rank(k3_config):
    """A text-only VLM rank participates in visual backward without changing the text logits."""
    model = KimiK3ForConditionalGeneration(k3_config)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        expected = model(input_ids=ids).logits
    result = model(input_ids=ids, image_feature_indices=torch.full((3,), -1), labels=ids)
    torch.testing.assert_close(result.logits, expected)
    result.loss.backward()
    grad = model.vision_tower.patch_embed.proj.weight.grad
    assert grad is not None and torch.count_nonzero(grad) == 0


def test_vision_disabled(k3_config):
    """Text batches train without vision parameters and reject image inputs."""
    k3_config.k3_vision_enabled = False
    del k3_config.vision_config
    model = KimiK3ForConditionalGeneration.from_config(k3_config)
    assert model.vision_tower is None and model.mm_projector is None
    assert all(key.startswith("language_model.") for key in model.state_dict())
    ids = torch.tensor([[1, 2, 3]])
    result = model(input_ids=ids, image_feature_indices=torch.full_like(ids, -1), labels=ids)
    result.loss.backward()
    assert torch.isfinite(model.get_input_embeddings().weight.grad).all()
    with pytest.raises(ValueError, match="k3_vision_enabled"):
        model(input_ids=ids, pixel_values=torch.randn(4, 3, 2, 2))


@pytest.mark.parametrize("ep, loader", [(1, "legacy"), (2, "dcp")])
def test_direct_checkpoint_roundtrip(k3_config, tmp_path, ep, loader):
    """Export and load source names without a replacement plan, including unequal latent sections."""
    k3_config.text_config.q_lora_rank = 12
    k3_config.text_config.moe_intermediate_size = 6
    model = KimiK3ForConditionalGeneration(k3_config, context={"ep_size": ep})
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, AttentionResidualModule):
                # A zero projection would hide a reset after checkpoint loading.
                module.projection.uniform_(-0.1, 0.1)
                module.norm_weight.uniform_(0.7, 1.3)
            elif isinstance(module, (RMSNormModule, torch.nn.RMSNorm)):
                module.weight.uniform_(0.7, 1.3)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    source, converted = export_checkpoint(model, model.state_dict(), True)
    assert converted is False
    names = ["language_model.model.output_attn_res"]
    for index in range(k3_config.text_config.num_hidden_layers):
        names.extend(f"language_model.model.layers.{index}.{name}" for name in ("self_attention_res", "mlp_res"))
    for name in names:
        torch.testing.assert_close(source[f"{name}_proj.weight"], original[f"{name}.projection"])
        torch.testing.assert_close(source[f"{name}_norm.weight"], original[f"{name}.norm_weight"])
    prefix = "language_model.model.layers.1."
    assert source[prefix + "self_attn.q_a_proj.weight"].shape == (12, 16)
    assert source[prefix + "self_attn.kv_a_proj_with_mqa.weight"].shape == (8, 16)
    experts = model.language_model.model.layers[1].block_sparse_moe.experts
    gate, up = experts.gate_up_proj.chunk(2, dim=1)
    for name, packed in (("w1", gate), ("w2", experts.down_proj), ("w3", up)):
        for i, weight in enumerate(packed):
            key = f"{prefix}block_sparse_moe.experts.{i}.{name}.weight"
            torch.testing.assert_close(source[key], weight, rtol=0, atol=0)
    checkpoint = tmp_path / "model.safetensors"
    save_file({key: value.contiguous() for key, value in source.items()}, checkpoint)
    target = KimiK3ForConditionalGeneration(k3_config, context={"ep_size": ep})
    checkpointer = HuggingFaceCheckpointer(loader=loader, weights_mapping=model_weight_mapping(target))
    checkpointer.load(str(checkpoint), {"model": target}, strict_model=True)
    for module in target.modules():
        if isinstance(module, AttentionResidualModule):
            module.reset_parameters()
    torch.testing.assert_close(target.state_dict(), original, rtol=0, atol=0)


@pytest.mark.parametrize("ep, moonep, variant, mode", [
    (1, False, "local", None), (2, False, "ep", "before_fc2"), (2, True, "ep_moonep", "output"),
])
def test_registry_prepares_experts_after_construction(k3_config, monkeypatch, ep, moonep, variant, mode):
    """Resolve the registered K3 model and preserve its packed weights when selecting the final EP member."""
    k3_config.text_config.moonep = moonep
    if mode is not None:
        k3_config.text_config.routing_weight_mode = mode
    setup = SimpleNamespace(mesh_context=SimpleNamespace(ep_size=ep))

    def prepare(model: KimiK3ForConditionalGeneration, **_kwargs: object) -> KimiK3ForConditionalGeneration:
        """Verify that the EP variant keeps the original expert weights."""
        moe = model.language_model.model.layers[1].block_sparse_moe
        original = moe.experts
        assert moe.ep_size == 1
        model, _ = prepare_model_components(model, getattr(model, "_hp_module_build_context", None))
        assert moe.experts.gate_up_proj is original.gate_up_proj
        assert moe.experts.down_proj is original.down_proj
        return model

    monkeypatch.setattr(auto_model, "_current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(auto_model, "instantiate_infrastructure", lambda **kwargs: (None, None))
    monkeypatch.setattr(auto_model, "apply_model_infrastructure", prepare)
    model = HyperAutoModelForCausalLM.from_config(k3_config, distributed_setup=setup)
    assert isinstance(model, KimiK3ForConditionalGeneration)
    moe = model.language_model.model.layers[1].block_sparse_moe
    assert moe.ep_size == ep
    assert get_family_build_info(moe.experts).resolved.variant == variant
    actual = moe.experts.config.routing_weight_mode
    assert actual == (mode or "output"), f"{variant} uses {actual} routing for {mode=}"
    assert set(dict(moe.experts.named_parameters())) == {"gate_up_proj", "down_proj"}, f"Unexpected {variant} weights"
    assert all(p.requires_grad for p in moe.experts.parameters()), f"Frozen expert in {variant}"
    assert not moe.gate.e_score_correction_bias.requires_grad, "QB alone should update the bias"
    if ep > 1:
        with pytest.raises(RuntimeError, match="mesh binding"):
            _ = moe.expert_bias_update_groups


@pytest.mark.parametrize("planner", [ShardingPlanner, CodegenShardingPlanner])
def test_family_parameter_layouts(k3_config, planner):
    """Both planners use the final KDA, MLA and router layouts without model naming rules."""
    context = {"tp_size": 2, "ep_size": 2, "sequence_parallel": True}
    mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (1, 1, 2))
    with torch.device("meta"):
        model = KimiK3ForConditionalGeneration(k3_config, context=context)
    plan = planner().plan(model, mesh, **context)
    prefix = "language_model.model.layers."
    kda = plan.modules[prefix + "0.self_attn"].params
    for key in ("q_conv1d.weight", "A_log", "dt_bias", "f_b_proj.weight", "g_proj.weight"):
        assert kda[key]["tp"] == Shard(0)
    assert kda["f_a_proj.weight"]["tp"] == Replicate()
    mla = plan.modules[prefix + "1.self_attn"].params
    for key in ("linear_qkv.weight", "q_a_layernorm.weight", "kv_a_layernorm.weight"):
        assert mla[key]["tp"] == Replicate()
    assert mla["g_proj.weight"]["tp"] == Shard(0)
    moe = plan.modules[prefix + "1.block_sparse_moe"]
    assert moe.params["gate.weight"]["tp"] == Replicate()
    assert not any(key.startswith("shared_experts.") for key in moe.params), "MoE also owns the shared weights"
    branch = plan.modules[prefix + "1.block_sparse_moe.shared_experts"]
    assert branch.params["down_proj.weight"]["tp"] == Shard(1), f"Wrong shared layout {branch.params}"
    assert moe.in_dst["hidden_states"]["tp"] == branch.in_src["hidden_states"]["tp"] == Shard(1), f"Got {branch}"
    assert branch.in_dst["hidden_states"]["tp"] == Replicate(), f"Got {branch.in_dst}"
    assert branch.out_src["output"]["tp"] == Partial(), f"Got {branch.out_src}"
    assert branch.out_dst["output"]["tp"] == Shard(1), f"Got {branch.out_dst}"
    for path in (prefix + "0.self_attention_res", prefix + "1.mlp_res", "language_model.model.output_attn_res"):
        residual = plan.modules[path]
        assert residual.is_boundary
        assert residual.params["projection"]["tp"] == residual.params["norm_weight"]["tp"] == Replicate()
        assert residual.in_src["prefix"]["tp"] == residual.in_src["history"]["tp"] == Shard(1)
        assert residual.out_dst["output"]["tp"] == Shard(1)
    experts = plan.modules[prefix + "1.block_sparse_moe.experts"]
    assert not experts.is_boundary, f"SP already partitions tokens, got an extra boundary {experts}"
    for key in ("gate_up_proj", "down_proj"):
        assert experts.params[key] == {"ep": Shard(0)}
