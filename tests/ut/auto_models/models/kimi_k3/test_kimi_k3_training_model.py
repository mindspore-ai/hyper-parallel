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
"""Training contracts for Kimi's model-owned latent MoE family."""

from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch import nn

from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.modules import GatedMultiLatentAttention, KimiDeltaAttention
from hyper_parallel.components.modules.module_family import get_family_build_info, get_module_family
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.data.batching.build_collate_fn import OmniCollator, TextPackingCollator
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.vision import MoonViTEncoderLayer, TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.kimi_k3_spec import export_checkpoint, get_fsdp_prefetch_group
from hyper_parallel.models.kimi_k3.omni_transform import KimiK3OmniTransform
from hyper_parallel.models.kimi_k3.packed_runtime import KimiK3PackedRuntime
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback


def _moe_config():
    """Use distinct latent and intermediate widths for the routed SiTU experts."""
    return SimpleNamespace(
        hidden_act="situ", hidden_size=4, intermediate_size=6, num_experts=4, num_experts_per_token=2,
        num_shared_experts=1, routed_expert_hidden_size=3, latent_moe_use_norm=True, moe_intermediate_size=6,
        activation_situ_beta=1.0, activation_situ_linear_beta=None, moe_router_activation_func="sigmoid",
        moe_renormalize=True, routed_scaling_factor=1.0, rms_norm_eps=1e-6,
    )


def _source_situ_expert(w1, w2, w3, values, beta=1.0):
    """Evaluate the source separate-matrix SiTU expert formula directly."""
    gate = values @ w1.T
    up = values @ w3.T
    activation = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return (activation * up) @ w2.T


def _source_latent_moe_reference(source, hidden_states):
    """Reference K3 router, latent projection, independent experts and FP32 combine."""
    original_shape = hidden_states.shape
    flat = hidden_states.reshape(-1, source.config.hidden_size)
    logits = flat.float() @ source.gate.weight.float().T
    scores = logits.sigmoid()
    selection = scores + source.gate.e_score_correction_bias.float()
    indices = selection.topk(source.config.num_experts_per_token, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    if source.config.num_experts_per_token > 1 and source.config.moe_renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * source.config.routed_scaling_factor

    latent = source.routed_expert_down_proj(flat)
    order = indices.reshape(-1).argsort()
    sorted_tokens = latent[order // source.config.num_experts_per_token]
    counts = torch.bincount(indices.reshape(-1), minlength=source.config.num_experts).tolist()
    expert_outputs = []
    offset = 0
    gates, ups = source.experts.gate_up_proj.chunk(2, dim=1)
    for w1, w2, w3, count in zip(gates, source.experts.down_proj, ups, counts, strict=True):
        if count:
            expert_outputs.append(_source_situ_expert(w1, w2, w3, sorted_tokens[offset : offset + count]))
            offset += count
    routed = torch.cat(expert_outputs)
    restored = torch.empty_like(routed)
    restored[order] = routed
    routed = (
        restored.view_as(indices.unsqueeze(-1).expand(*indices.shape, restored.shape[-1]))
        .mul(weights.unsqueeze(-1))
        .sum(dim=1)
    )
    normalized = routed * torch.rsqrt(
        routed.float().square().mean(-1, keepdim=True) + source.routed_expert_norm.eps
    )
    normalized = normalized * source.routed_expert_norm.weight
    routed = source.routed_expert_up_proj(normalized)

    shared_gate = flat @ source.shared_experts.gate_proj.weight.T
    shared_up = flat @ source.shared_experts.up_proj.weight.T
    shared_situ = torch.tanh(shared_gate) * torch.sigmoid(shared_gate) * shared_up
    shared = shared_situ @ source.shared_experts.down_proj.weight.T
    return (routed + shared).view(original_shape)


def _source_quantile_bias_update(histogram, expert_bias, top_k):
    """Compute the K3 1000-bin target quantile independently of the balancer class."""
    num_experts, num_bins = histogram.shape
    counts = histogram.sum(dim=-1, dtype=torch.int64)
    target_count = counts.float() * (top_k / num_experts)
    cumulative = histogram.cumsum(dim=-1, dtype=torch.int64)
    target_rank = target_count.ceil().to(torch.int64)
    target_bin = (cumulative < target_rank.unsqueeze(-1)).sum(dim=-1)
    count_in_bin = histogram.gather(-1, target_bin.unsqueeze(-1)).squeeze(-1)
    count_before = cumulative.gather(-1, target_bin.unsqueeze(-1)).squeeze(-1) - count_in_bin
    fraction = (target_count - count_before.float()) / count_in_bin.float()
    bin_width = (expert_bias.max() - expert_bias.min() + 2.0) / num_bins
    position = target_bin.float() + fraction
    return (position - position.mean()) * bin_width


def test_kimi_latent_moe_direct_forward_and_gradients():
    """Compare the direct family against the source equations using the same weights."""
    module = KimiLatentMoE(config=_moe_config())
    assert get_family_build_info(module).origin == "direct"
    assert get_family_build_info(module.experts).origin == "direct"
    source_inputs = torch.randn(2, 3, module.config.hidden_size, requires_grad=True)
    module_inputs = source_inputs.detach().clone().requires_grad_()
    output = module(module_inputs)
    reference_output = _source_latent_moe_reference(module, source_inputs)
    assert output.shape == source_inputs.shape
    assert torch.allclose(output, reference_output, atol=1e-6, rtol=1e-6)
    params = tuple(parameter for parameter in module.parameters() if parameter.requires_grad)
    reference_grads = torch.autograd.grad(
        reference_output.square().mean(), (source_inputs, *params), allow_unused=True
    )
    module_grads = torch.autograd.grad(output.square().mean(), (module_inputs, *params), allow_unused=True)
    for reference_grad, module_grad in zip(reference_grads, module_grads):
        if reference_grad is None:
            # The distributed expert unit evaluates empty local experts to keep collective order.
            assert module_grad is None or torch.count_nonzero(module_grad) == 0
            continue
        assert module_grad is not None
        assert torch.isfinite(reference_grad).all()
        assert torch.isfinite(module_grad).all()
        assert torch.allclose(module_grad, reference_grad, atol=2e-6, rtol=2e-5)


def test_gated_mla_accepts_tp2_and_retains_topology_checks():
    """Allow head-sharded gate execution while rejecting invalid TP/CP factorizations."""
    config = SimpleNamespace(num_attention_heads=8)
    validate = get_module_family(GatedMultiLatentAttention).validate
    for tp, cp, degree in ((2, 1, 1), (2, 2, 2), (4, 2, 2)):
        validate(
            config=config, module=None, context=None,
            member=SimpleNamespace(axis_sizes={"tp": tp, "cp": cp}, arguments={"ulysses_degree": degree}),
        )
    for tp, cp, degree in ((3, 1, 1), (2, 4, 1)):
        try:
            validate(
                config=config, module=None, context=None,
                member=SimpleNamespace(axis_sizes={"tp": tp, "cp": cp}, arguments={"ulysses_degree": degree}),
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid gated MLA topology accepted: TP{tp}/CP{cp}/U{degree}")


@pytest.mark.parametrize("ep", [1, 2])
def test_kimi_latent_moe_ep_checkpoint_roundtrip(tmp_path, ep):
    """Load numbered source weights and export them from the expert-axis storage."""
    source = KimiLatentMoE(config=_moe_config())
    source_state = {f"moe.{name}": value for name, value in source.state_dict().items()
                    if not name.startswith("experts.")}
    for index in range(source.config.num_experts):
        for name, shape in (("w1", (6, 3)), ("w2", (3, 6)), ("w3", (6, 3))):
            source_state[f"moe.experts.{index}.{name}.weight"] = torch.randn(shape)
    checkpoint = tmp_path / "model.safetensors"
    save_file(source_state, checkpoint)
    for loader in ("dcp", "legacy"):
        model = nn.Module()
        model.config = source.config
        model.moe = KimiLatentMoE(config=_moe_config(), context={"ep_size": ep})
        transforms = model.moe.make_transforms()
        for transform in transforms:
            transform.scope_prefix = "moe"
        with torch.no_grad():
            model.moe.experts.gate_up_proj.zero_()
        HuggingFaceCheckpointer(loader=loader, weights_mapping=transforms).load(
            str(checkpoint), {"model": model}, strict_model=True,
        )
        expected = torch.stack([source_state[f"moe.experts.{i}.w1.weight"] for i in range(source.num_experts)])
        torch.testing.assert_close(model.moe.experts.gate_up_proj.chunk(2, dim=1)[0], expected, rtol=0, atol=0)
        exported, save_original_format = export_checkpoint(model, model.state_dict(), True)
        assert save_original_format is False, f"{loader}: expected False, got {save_original_format}"
        assert exported.keys() == source_state.keys(), (
            f"{loader}: missing {source_state.keys() - exported.keys()}, extra {exported.keys() - source_state.keys()}"
        )
        for name, tensor in exported.items():
            torch.testing.assert_close(tensor, source_state[name], rtol=0, atol=0)


def test_kimi_moe_shared_expert_owns_its_sp_boundary():
    """One planner applies nested SiTU sharding to the shared branch."""
    context = {"tp_size": 2, "cp_size": 2, "ep_size": 4, "sequence_parallel": True}
    model = nn.Module()
    model.moe = KimiLatentMoE(config=_moe_config(), context=context)
    shared = model.moe.shared_experts
    info = get_family_build_info(shared)
    assert info.resolved.family.name == "mlp" and info.resolved.variant == "situ"
    assert info.origin == "direct"
    mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (2, 2, 2))
    plan = ShardingPlanner().plan(model, mesh, **context)
    moe = plan.modules["moe"]
    assert not any(key.startswith("shared_experts.") for key in moe.params)
    assert plan.modules["moe.experts"].params["gate_up_proj"] == {"ep": Shard(0)}
    assert moe.in_dst["hidden_states"]["tp"] == Shard(1)
    branch = plan.modules["moe.shared_experts"]
    assert branch.params["down_proj.weight"]["tp"] == Shard(1)
    assert branch.in_src["hidden_states"]["tp"] == Shard(1)
    assert branch.in_dst["hidden_states"]["tp"] == Replicate()
    assert branch.out_src["output"]["tp"] == Partial()
    assert branch.out_dst["output"]["tp"] == Shard(1)


@pytest.mark.parametrize("ep", [1, 2])
def test_kimi_moe_tp_without_sp(ep):
    """Partition replicated tokens once, leaving the intermediate dimension complete."""
    context = {"tp_size": 2, "ep_size": ep, "sequence_parallel": False}
    model = nn.Module()
    model.moe = KimiLatentMoE(config=_moe_config(), context=context)
    mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (1, 1, 2))
    plan = ShardingPlanner().plan(model, mesh, **context)
    assert plan.modules["moe"].in_src["hidden_states"]["tp"] == Replicate()
    assert plan.modules["moe.shared_experts"].params["down_proj.weight"]["tp"] == Shard(1)
    experts = plan.modules["moe.experts"]
    for key in ("hidden_states", "topk_ids", "topk_weights"):
        assert experts.in_src[key]["tp"] == Replicate()
        assert experts.in_dst[key]["tp"] == Shard(0)
    placement = {"ep": Shard(0)} if ep > 1 else {}
    assert experts.params == {"gate_up_proj": placement, "down_proj": placement}
    assert experts.out_src["output"]["tp"] == Shard(0)
    assert experts.out_dst["output"]["tp"] == Replicate()


@pytest.mark.parametrize("ep", [1, 2])
def test_kimi_packed_experts_trainability(ep):
    """All grouped matrices receive gradients while only QB owns the correction bias."""
    moe = KimiLatentMoE(config=_moe_config(), context={"ep_size": ep})
    assert get_family_build_info(moe.experts).origin == "direct"
    assert get_family_build_info(moe.experts).resolved.variant == ("ep" if ep > 1 else "local")
    assert set(dict(moe.experts.named_parameters())) == {"gate_up_proj", "down_proj"}
    assert all(parameter.requires_grad for parameter in moe.experts.parameters())
    assert not moe.gate.e_score_correction_bias.requires_grad


def test_kimi_moe_tp_keeps_routed_width_complete():
    """An odd routed width is valid when the shared MLP width divides evenly."""
    config = _moe_config()
    config.moe_intermediate_size = 5
    config.num_shared_experts = 2
    moe = KimiLatentMoE(config=config, context={"tp_size": 2})
    assert moe.experts.gate_up_proj.shape == (4, 10, 3)
    assert moe.experts.down_proj.shape == (4, 3, 5)
    config.num_shared_experts = 1
    with pytest.raises(ValueError, match="shared intermediate size"):
        KimiLatentMoE(config=config, context={"tp_size": 2})


def test_kimi_moe_rejects_inconsistent_topology():
    """Keep the selected family member consistent with the planner topology."""
    model = nn.Module()
    model.moe = KimiLatentMoE(config=_moe_config())
    mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (2, 1, 1))
    with pytest.raises(ValueError, match="final EP layout"):
        ShardingPlanner().plan(model, mesh, ep_size=2)


def test_kimi_latent_moe_accepts_parallel_axes_but_requires_binding():
    """Parallel execution requires mesh binding, including CP's global QB domain."""
    for axis in ("tp", "cp", "ep"):
        module = KimiLatentMoE(config=_moe_config(), context={f"{axis}_size": 2, "sequence_parallel": axis == "tp"})
        try:
            module(torch.randn(1, 3, module.hidden_dim))
        except RuntimeError as error:
            assert "mesh binding" in str(error)
        else:
            raise AssertionError(f"Unbound {axis.upper()}2 unexpectedly executed")


def test_kimi_latent_moe_quantile_balance_updates_after_optimizer_step_and_restores():
    """Exercise multi-expert latent routing, QB state updates, and checkpoint restore."""
    module = KimiLatentMoE(config=_moe_config())
    assert not module.gate.e_score_correction_bias.requires_grad
    assert module.gate.weight.requires_grad
    assert module.quantile_balancer.num_experts == 4
    assert module.quantile_balancer.top_k == 2

    optimizer = torch.optim.SGD(module.parameters(), lr=1e-2, foreach=False)
    hidden_states = torch.randn(2, 3, module.config.hidden_size)
    output = module(hidden_states)
    histogram = module.quantile_balancer.required_bias_histogram.clone()
    assert histogram.sum(-1).tolist() == [6, 6, 6, 6]
    output.square().mean().backward()
    previous_bias = module.gate.e_score_correction_bias.detach().clone()
    expected_bias = _source_quantile_bias_update(histogram, previous_bias, module.top_k)
    optimizer.step()
    MoEMonitorCallback(module).on_step_end()

    assert module.quantile_balancer.update_count == 1
    assert module.quantile_balancer.required_bias_histogram.count_nonzero().item() == 0
    assert torch.isfinite(module.gate.e_score_correction_bias).all()
    assert torch.allclose(module.gate.e_score_correction_bias, expected_bias, atol=1e-6, rtol=0)
    assert torch.allclose(module.gate.e_score_correction_bias.mean(), torch.tensor(0.0), atol=1e-6)
    assert not torch.equal(module.gate.e_score_correction_bias, previous_bias)

    restored = KimiLatentMoE(config=_moe_config())
    restored.load_state_dict(module.state_dict(), strict=True)
    assert restored.quantile_balancer.update_count == 0
    assert torch.equal(
        restored.gate.e_score_correction_bias,
        module.gate.e_score_correction_bias,
    )
    restored.eval()
    restored(torch.randn(1, 2, module.config.hidden_size))
    assert restored.expert_bias_statistics is None


def test_moe_monitor_reduces_quantile_histogram_once_per_group(monkeypatch):
    """Aggregate both microbatches over the router's token axes and exclude the monitor's fallback group."""
    module = KimiLatentMoE(config=_moe_config())
    groups = (object(), object())
    monkeypatch.setattr(type(module), "expert_bias_update_groups", property(lambda self: groups))
    seen = []

    def reduce_histogram(tensor: torch.Tensor, *, group: object) -> None:
        """Simulate one other rank contributing the same histogram."""
        assert tensor is module.expert_bias_statistics
        seen.append(group)
        tensor.mul_(2)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_histogram)
    monitor = MoEMonitorCallback(module, dp_group=object())
    monitor.on_step_end()
    assert not seen
    for _ in range(2):
        module(torch.randn(1, 3, 4), padding_mask_T=torch.tensor([[False, False, True]]))
    histogram = module.expert_bias_statistics.clone()
    assert histogram.sum(-1).tolist() == [4] * 4
    bias = module.gate.e_score_correction_bias
    expected = _source_quantile_bias_update(histogram * 4, bias.detach().clone(), module.top_k)
    monitor.on_step_end()
    assert seen == list(groups)
    assert module.quantile_balancer.update_count == 1
    torch.testing.assert_close(bias, expected, atol=1e-6, rtol=0)
    assert not module.expert_bias_statistics.any()


def test_moe_monitor_coalesces_quantile_histograms(monkeypatch):
    """Reduce both active layers together and return each synchronized histogram to its own router."""
    layers = nn.ModuleList(KimiLatentMoE(config=_moe_config()) for _ in range(3))
    group = object()
    monkeypatch.setattr(type(layers[0]), "expert_bias_update_groups", property(lambda self: (group,)))
    for layer in layers[:2]:
        layer(torch.randn(1, 3, 4))
    local = torch.stack([layer.expert_bias_statistics for layer in layers[:2]])
    remote = torch.zeros_like(local)
    bins = torch.tensor([[50, 100, 150, 200], [200, 150, 100, 50]])
    remote.scatter_(2, bins.unsqueeze(-1), 4)
    seen = []

    def reduce_histograms(tensor: torch.Tensor, *, group: object) -> None:
        """Simulate a second rank with distinct cutoff distributions for the two layers."""
        seen.append(group)
        torch.testing.assert_close(tensor, local)
        tensor.add_(remote)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_histograms)
    MoEMonitorCallback(layers).on_step_end()
    assert seen == [group]
    for layer, histogram in zip(layers[:2], local + remote):
        expected = _source_quantile_bias_update(histogram, torch.zeros(4), layer.top_k)
        torch.testing.assert_close(layer.gate.e_score_correction_bias, expected, atol=1e-6, rtol=0)
        assert layer.quantile_balancer.update_count == 1
        assert not layer.expert_bias_statistics.any()
    assert layers[2].quantile_balancer.update_count == 0


def test_packed_image_indices_follow_context_parallel_cut():
    """Projector rows remain in source order when a CP cut intersects an image."""
    runtime = KimiK3PackedRuntime()
    batch = {
        "cu_seq_lens": torch.tensor([0, 5, 8]),
        "image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 4]]),
        "image_token_starts": torch.tensor([3, 6]),
    }
    first = RuntimeInputContext((1, 4), {"cp": 0, "tp": 0}, {"cp": 2, "tp": 1}, {"sequence_parallel": False})
    second = RuntimeInputContext((1, 4), {"cp": 1, "tp": 0}, {"cp": 2, "tp": 1}, {"sequence_parallel": False})
    before = runtime.build_runtime_inputs(batch=batch, context=first)
    after = runtime.build_runtime_inputs(batch=batch, context=second)
    assert before["image_feature_indices"].tolist() == [-1, -1, -1, 0]
    assert after["image_feature_indices"].tolist() == [1, -1, 2, 3]
    assert before["packed_sequence_info"].continues_next
    assert after["packed_sequence_info"].continues_previous


def test_omni_loss_mask_matches_aligned_targets():
    """Count the first assistant target at the preceding token position."""
    batch = OmniParallelBatch._normalize_source_batch({
        "input_ids": torch.tensor([[7, 8, 9]]),
        "labels": torch.tensor([[-100, 8, 9]]),
        "shift_labels": torch.tensor([[8, 9, -100]]),
    })
    assert batch["loss_mask"].tolist() == [[True, True, False]]


def test_kda_replacement_preserves_custom_gate():
    """A source norm can implement SiLU without declaring an activation attribute."""
    class SiLUGatedNorm(nn.RMSNorm):
        def forward(self, values: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
            """Apply the source module's SiLU gate after normalization."""
            return super().forward(values) * nn.functional.silu(gate)

    source = KimiDeltaAttention(hidden_size=4, num_heads=2, head_k_dim=2, head_v_dim=2)
    source.o_norm = SiLUGatedNorm(2, eps=1e-6)
    member = KimiDeltaAttention(module=source)
    values = torch.ones(2)
    gate = torch.zeros(2, requires_grad=True)
    actual = member.o_norm(values, gate)
    expected = nn.functional.rms_norm(values, (2,), source.o_norm.weight, eps=1e-6) * nn.functional.silu(gate)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), gate)[0],
                               torch.autograd.grad(expected.sum(), gate)[0])


def test_text_qb_excludes_alignment_padding_with_both_attention_layouts():
    """Unsupervised real tokens belong to QB, unlike the alignment tail."""
    sample = {"input_ids": torch.tensor([0, 1, 2, 3, 0]), "labels": torch.tensor([-100, -100, 3, 0, -100])}
    data = TextPackingCollator(alignment_size=4)([sample])
    for mode in ("dense", "compressed"):
        runtime = TextParallelBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", tokenizer=None,
            dataloader_context=DataLoaderParallelContext(tp_source_rank=None), pp_shared_data=False,
            data_config={"create_attention_mask_in_dataloader": True}, source_type="packed_text",
            attention_mode=mode, runtime_input_adapter=KimiK3PackedRuntime(),
        )
        inputs, _ = runtime(iter([data]))
        assert inputs["router_padding_mask"].tolist() == [[False] * 5 + [True] * 3]
        moe = KimiLatentMoE(config=_moe_config())
        moe(torch.eye(4)[inputs["input_ids"]], padding_mask_T=inputs["router_padding_mask"])
        assert moe.quantile_balancer.required_bias_histogram.sum(-1).tolist() == [5] * 4


def test_k3_packed_rows_shift_inside_documents_and_keep_media_order():
    """Isolate targets before the CP split and account for temporal pooling once."""
    sample = {"input_ids": torch.arange(8), "labels": torch.arange(8),
              "cu_seq_lens": torch.tensor([0, 3, 8]), "image_grid_thw": torch.tensor([[3, 2, 4]]),
              "image_token_starts": torch.tensor([0])}
    for rows in (1, 2):
        batch = OmniCollator()([sample] * rows)
        for cp_rank in range(2):
            runtime = OmniParallelBatch(
                mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
                dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=cp_rank),
                runtime_input_adapter=KimiK3PackedRuntime(),
            )
            inputs, loss = runtime(iter([batch]))
            region = slice(cp_rank * rows * 4, (cp_rank + 1) * rows * 4)
            expected = ([1, 2, -100, 4, 5, 6, 7, -100] * rows)[region]
            assert inputs["shift_labels"].tolist() == [expected]
            assert loss["loss_mask"].bool().tolist() == [[token >= 0 for token in expected]]
            indices = [0, 1] + [-1] * 6 + [2, 3] + [-1] * 6
            assert inputs["image_feature_indices"].tolist() == indices[region]


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("shifted", [False, True])
def test_k3_text_targets_preserve_source_alignment_across_cp(rows, shifted):
    """Keep the next token across a CP cut, and keep pre-shifted targets verbatim."""
    tokens = torch.arange(rows * 8).reshape(rows, 8)
    boundaries = [0] + [row * 8 + end for row in range(rows) for end in (3, 8)]
    targets = torch.tensor([[1, 2, -100, 4, 5, 6, 7, -100]] * rows)
    batch = {"input_ids": tokens, "labels": targets if shifted else tokens % 8,
             "cu_seq_lens": torch.tensor(boundaries, dtype=torch.int32)}
    for rank in range(2):
        runtime = TextParallelBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", tokenizer=None,
            dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank), pp_shared_data=False,
            data_config={"labels_are_shifted": shifted}, source_type="online",
            attention_mode="compressed", runtime_input_adapter=KimiK3PackedRuntime(),
        )
        inputs, loss = runtime(iter([batch]))
        expected = targets.reshape(1, -1).chunk(2, dim=1)[rank]
        torch.testing.assert_close(inputs["shift_labels"], expected)
        torch.testing.assert_close(loss["loss_mask"].bool(), expected.ne(-100))
    assert "shift_labels" not in batch


def test_k3_raw_packed_weights_follow_supervised_tokens():
    """Shift source weights once, including single-token documents and masked prompts."""
    batch = {"input_ids": torch.arange(8).reshape(1, 8),
             "labels": torch.tensor([[0, 1, 2, 3, -100, 5, 6, 7]]),
             "cu_seq_lens": torch.tensor([0, 3, 4, 8]),
             "loss_mask": torch.tensor([[0., 0.25, 0.5, 1., 0., 0.5, 0.75, 1.]]),
             "stream_loss_mask": torch.arange(8).reshape(1, 8)}
    runtime = OmniParallelBatch(
        mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
        dataloader_context=DataLoaderParallelContext(), runtime_input_adapter=KimiK3PackedRuntime(),
    )
    inputs, loss = runtime(None, external_batch=batch)
    torch.testing.assert_close(inputs["shift_labels"], torch.tensor([[1, 2, -100, -100, 5, 6, 7, -100]]))
    torch.testing.assert_close(loss["loss_mask"], torch.tensor([[0.25, 0.5, 0., 0., 0.5, 0.75, 1., 0.]]))
    torch.testing.assert_close(loss["stream_loss_mask"], torch.tensor([[1, 2, 0, 0, 5, 6, 7, 0]]))
    assert "shift_labels" not in batch


def test_k3_raw_packed_targets_require_complete_document_boundaries():
    """An ambiguous batch must fail before computing any cross-document targets."""
    batch = {"input_ids": torch.arange(4).reshape(1, 4), "labels": torch.arange(4).reshape(1, 4)}
    with pytest.raises(ValueError, match="global cu_seq_lens"):
        KimiK3PackedRuntime().prepare_packed_batch(batch)
    with pytest.raises(ValueError, match="token count"):
        KimiK3PackedRuntime().prepare_packed_batch({**batch, "cu_seq_lens": torch.tensor([0, 3])})


def test_k3_sharegpt_media_expansion():
    """A multi-frame clip produces one pooled spatial grid and aligned labels."""
    class Processor:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 7)
        media_processor = SimpleNamespace(media_proc_cfg={"merge_kernel_size": 2})

        def __call__(self, *, messages, add_generation_prompt, return_tensors):
            assert messages[0]["role"] == "user" and return_tensors == "pt"
            ids = [1, 7, 3] if add_generation_prompt else [1, 7, 3, 4, 5]
            return {"input_ids": torch.tensor([ids]), "grid_thws": torch.tensor([[3, 4, 4]]),
                    "pixel_values": torch.ones(48, 3, 2, 2)}

    transform = KimiK3OmniTransform(max_seq_len=16, processor=Processor(), sample_format="sharegpt")
    sample = {"conversations": [{"from": "human", "value": "Question"}, {"from": "gpt", "value": "Answer"}]}
    assert transform.is_valid_sample(sample)
    result = transform.encode_sample(sample)
    assert result["input_ids"].tolist() == [1, 7, 7, 7, 7, 3, 4, 5]
    assert result["shift_labels"].tolist() == [-100] * 5 + [4, 5, -100]
    packed = SamplePacker().pack_selected_samples([result, result])
    batch = OmniCollator()([packed])
    runtime = OmniParallelBatch(
        mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
        dataloader_context=DataLoaderParallelContext(), runtime_input_adapter=KimiK3PackedRuntime(),
    )
    inputs, loss = runtime(iter([batch]))
    expected = result["shift_labels"].repeat(2).unsqueeze(0)
    torch.testing.assert_close(inputs["shift_labels"], expected)
    torch.testing.assert_close(loss["loss_mask"], expected.ne(-100))


def test_fsdp_prefetch_groups():
    """Keep the MoE parent on the decoder chain and prefetch routed experts separately."""
    layer = "language_model.model.layers.3"
    assert get_fsdp_prefetch_group("vision_tower.encoder.blocks.0") == "vision"
    assert get_fsdp_prefetch_group("mm_projector") == "vision"
    assert get_fsdp_prefetch_group(layer) == "decoder"
    assert get_fsdp_prefetch_group(layer + ".block_sparse_moe") == "decoder"
    assert get_fsdp_prefetch_group(layer + ".block_sparse_moe.experts") == "experts"


def test_vision_layer_uses_supported_attention():
    """Default attention runs standalone and agrees with SDPA for multiple clips."""
    layer = MoonViTEncoderLayer(2, 16, 32)
    assert layer.attn_implementation == "eager"
    sdpa = MoonViTEncoderLayer(2, 16, 32, attn_implementation="sdpa")
    sdpa.load_state_dict(layer.state_dict(), strict=True)
    values = torch.randn(4, 16)
    offsets = torch.tensor([0, 1, 4])
    freqs = torch.ones(4, 4, dtype=torch.complex64)
    torch.testing.assert_close(layer(values, offsets, freqs), sdpa(values, offsets, freqs))
    with pytest.raises(ValueError, match="attention backend"):
        MoonViTEncoderLayer(2, 16, 32, attn_implementation="unknown")


def test_raw_vision_config():
    """Use the released vt_* fields for vision and post-normalized projection."""
    vision = SimpleNamespace(
        vt_hidden_size=16, vt_num_hidden_layers=1, vt_num_attention_heads=2, vt_intermediate_size=32,
        patch_size=2, merge_kernel_size=(2, 2), merge_type="sd2_tpool", pos_emb_type="divided_fixed",
        init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=4, mm_projector_type="patchmergerv2",
        mm_hidden_size=16, text_hidden_size=32, projector_ln_eps=1e-6,
    )
    tower = TemporalVisionTransformer(config=vision)
    assert get_family_build_info(tower).origin == "direct"
    assert not hasattr(vision, "hidden_size")
    projector = SpatialPatchProjection(config=SimpleNamespace(vision_config=vision))
    pixels = torch.randn(48, 3, 2, 2, requires_grad=True)
    grid = torch.tensor([[3, 4, 4]])
    result = projector(tower(pixels, grid))[0]
    assert result.shape == (4, 32)
    result.sum().backward()
    assert pixels.grad is not None and torch.isfinite(pixels.grad).all()
