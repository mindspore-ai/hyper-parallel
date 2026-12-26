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
"""K3 latent MoE, quantile balancing and packed training inputs."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hyper_parallel.components.modules import GatedMultiLatentAttention
from hyper_parallel.components.modules.module_family import get_module_family
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.data.batch import KimiK3OmniBatch, KimiK3OmniCollator, KimiK3TextBatch
from hyper_parallel.models.kimi_k3.data.omni_transform import KimiK3OmniTransform
from hyper_parallel.models.kimi_k3.data.packed_runtime import KimiK3DenseRuntime, KimiK3PackedRuntime
from hyper_parallel.trainer.callbacks.moe_monitor_callback import MoEMonitorCallback


def _moe_config():
    """Use distinct latent and intermediate widths for the routed SiTU experts."""
    return SimpleNamespace(
        hidden_act="situ", hidden_size=4, intermediate_size=6, num_experts=4, num_experts_per_token=2,
        num_shared_experts=1, routed_expert_hidden_size=3, latent_moe_use_norm=True, moe_intermediate_size=6,
        activation_situ_beta=1.0, activation_situ_linear_beta=None, moe_router_activation_func="sigmoid",
        moe_renormalize=True, routed_scaling_factor=1.0, rms_norm_eps=1e-6,
    )


def _situ(values, gate, up, down):
    """Evaluate SiTU with beta=1 for a single MLP or a batch of experts."""
    logits = values @ gate.mT
    return (logits.tanh() * logits.sigmoid() * (values @ up.mT)) @ down.mT


def _dense_moe_reference(moe, inputs):
    """Evaluate all four experts for every token, independently of grouped dispatch and sorting."""
    flat = inputs.flatten(0, 1)
    scores = (flat @ moe.gate.weight.T).sigmoid()
    indices = (scores + moe.gate.e_score_correction_bias).topk(moe.top_k).indices
    selected = scores.gather(1, indices)
    weights = torch.zeros_like(scores).scatter(1, indices, selected / selected.sum(1, keepdim=True))
    gate, up = moe.experts.gate_up_proj.chunk(2, dim=1)
    outputs = _situ(moe.routed_expert_down_proj(flat), gate, up, moe.experts.down_proj)
    routed = (outputs * weights.T.unsqueeze(-1)).sum(0)
    norm = moe.routed_expert_norm
    normalized = nn.functional.rms_norm(routed, routed.shape[-1:], norm.weight, norm.eps)
    shared = moe.shared_experts
    dense = _situ(flat, shared.gate_proj.weight, shared.up_proj.weight, shared.down_proj.weight)
    return (moe.routed_expert_up_proj(normalized) + dense).view_as(inputs)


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
    torch.manual_seed(42)
    moe = KimiLatentMoE(config=_moe_config())
    inputs = torch.randn(2, 3, moe.config.hidden_size, requires_grad=True)
    actual = moe(inputs)
    expected = _dense_moe_reference(moe, inputs)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    params = (inputs, *(p for p in moe.parameters() if p.requires_grad))
    torch.testing.assert_close(torch.autograd.grad(actual.square().mean(), params),
                               torch.autograd.grad(expected.square().mean(), params), atol=2e-6, rtol=2e-5)


def test_gated_mla_topology():
    """Allow TP with Ulysses but reject indivisible heads and hybrid CP with TP."""
    validate = get_module_family(GatedMultiLatentAttention).validate

    def check(tp, cp, degree):
        member = SimpleNamespace(axis_sizes={"tp": tp, "cp": cp}, arguments={"ulysses_degree": degree})
        validate(config=SimpleNamespace(num_attention_heads=8), module=None, context=None, member=member)

    check(2, 1, 1)
    check(4, 2, 2)
    with pytest.raises(ValueError, match="divisible by TP"):
        check(3, 1, 1)
    with pytest.raises(ValueError, match="require TP1"):
        check(2, 4, 1)


@pytest.mark.parametrize("ep", [1, 2])
def test_kimi_moe_tp_without_sp(ep):
    """Partition replicated tokens once, leaving the intermediate dimension complete."""
    context = {"tp_size": 2, "ep_size": ep, "sequence_parallel": False}
    model = nn.Module()
    config = _moe_config()
    config.moe_intermediate_size = 5  # Only the combined shared width must divide evenly.
    config.num_shared_experts = 2
    model.moe = KimiLatentMoE(config=config, context=context)
    experts = model.moe.experts
    assert experts.gate_up_proj.shape == (4, 10, 3), f"Unexpected shape {experts.gate_up_proj.shape}"
    assert experts.down_proj.shape == (4, 3, 5), f"Unexpected shape {experts.down_proj.shape}"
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


def test_kimi_moe_rejects_inconsistent_topology():
    """Reject incompatible shared widths, inconsistent EP plans and unbound parallel modules."""
    config = _moe_config()
    config.moe_intermediate_size = 5
    with pytest.raises(ValueError, match="shared intermediate size"):
        KimiLatentMoE(config=config, context={"tp_size": 2})
    model = nn.Module()
    model.moe = KimiLatentMoE(config=_moe_config())
    mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (2, 1, 1))
    with pytest.raises(ValueError, match="final EP layout"):
        ShardingPlanner().plan(model, mesh, ep_size=2)

    # Every distributed axis requires a bound mesh, including CP for the QB statistics.
    for axis in ("tp", "cp", "ep"):
        module = KimiLatentMoE(config=_moe_config(), context={f"{axis}_size": 2, "sequence_parallel": axis == "tp"})
        with pytest.raises(RuntimeError, match="mesh binding"):
            module(torch.randn(1, 3, module.hidden_dim))


def test_kimi_latent_moe_quantile_balance_updates_after_optimizer_step_and_restores():
    """Exercise multi-expert latent routing, QB state updates, and checkpoint restore."""
    module = KimiLatentMoE(config=_moe_config())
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
    bias = module.gate.e_score_correction_bias
    torch.testing.assert_close(bias, expected_bias, atol=1e-6, rtol=0)
    assert not torch.equal(bias, previous_bias), "QB did not adjust the bias"

    restored = KimiLatentMoE(config=_moe_config())
    restored.load_state_dict(module.state_dict(), strict=True)
    assert restored.quantile_balancer.update_count == 0, "Transient QB state was restored"
    torch.testing.assert_close(restored.gate.e_score_correction_bias, bias, rtol=0, atol=0)
    restored.eval()
    restored(torch.randn(1, 2, module.config.hidden_size))
    assert restored.expert_bias_statistics is None


def test_moe_monitor_coalesces_quantile_histograms(monkeypatch):
    """Reduce both active layers once per group, excluding padding, idle layers and the fallback group."""
    layers = nn.ModuleList(KimiLatentMoE(config=_moe_config()) for _ in range(3))
    groups = (object(), object())
    monkeypatch.setattr(type(layers[0]), "expert_bias_update_groups", property(lambda self: groups))
    monitor = MoEMonitorCallback(layers, dp_group=object())
    for layer in layers[:2]:
        for _ in range(2):
            layer(torch.randn(1, 3, 4), padding_mask_T=torch.tensor([[False, False, True]]))
    local = torch.stack([layer.expert_bias_statistics for layer in layers[:2]])
    torch.testing.assert_close(local.sum(-1), torch.full((2, 4), 4))
    remote = torch.zeros_like(local)
    bins = torch.tensor([[50, 100, 150, 200], [200, 150, 100, 50]])
    remote.scatter_(2, bins.unsqueeze(-1), 4)
    seen = []

    def reduce_histograms(tensor: torch.Tensor, *, group: object) -> None:
        """Simulate a second rank with distinct cutoff distributions for the two layers."""
        torch.testing.assert_close(tensor, local + len(seen) * remote)
        seen.append(group)
        tensor.add_(remote)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_histograms)
    monitor.on_step_end()
    assert seen == list(groups), f"Unexpected reduction groups {seen}"
    for layer, histogram in zip(layers[:2], local + 2 * remote):
        expected = _source_quantile_bias_update(histogram, torch.zeros(4), layer.top_k)
        torch.testing.assert_close(layer.gate.e_score_correction_bias, expected, atol=1e-6, rtol=0)
        assert layer.quantile_balancer.update_count == 1
        assert not layer.expert_bias_statistics.any()
    assert layers[2].quantile_balancer.update_count == 0


def test_text_qb_excludes_alignment_padding_with_both_attention_layouts():
    """Unsupervised real tokens belong to QB, unlike the alignment tail."""
    class Processor:
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 7)

        def __call__(self, *, messages, add_generation_prompt, return_tensors):
            assert messages[0]["role"] == "user" and return_tensors == "pt"
            return {"input_ids": torch.tensor([[0, 1, 2] if add_generation_prompt else [0, 1, 2, 3, 0]])}

    transform = KimiK3OmniTransform(max_seq_len=8, processor=Processor(), sample_format="sharegpt")
    sample = transform.encode_sample({
        "conversations": [{"from": "human", "value": "Question"}, {"from": "gpt", "value": "Answer"}],
    })
    assert sample["shift_labels"].tolist() == [-100, -100, 3, 0, -100]
    data = TextPackingCollator(alignment_size=4)([sample])
    assert data["token_valid_mask"].tolist() == [[True] * 5 + [False] * 3]
    for mode in ("dense", "compressed"):
        runtime = KimiK3TextBatch(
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


def _omni_runtime(rank=0, size=1, adapter=KimiK3PackedRuntime):
    return KimiK3OmniBatch(
        mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
        dataloader_context=DataLoaderParallelContext(cp_world_size=size, cp_rank=rank),
        runtime_input_adapter=adapter(),
    )


def _check_supervision(inputs: dict, loss: dict, expected: torch.Tensor) -> None:
    torch.testing.assert_close(inputs["shift_labels"], expected)
    torch.testing.assert_close(loss["loss_mask"].bool(), expected.ne(-100))
    torch.testing.assert_close(inputs["supervision_mask"], loss["loss_mask"])


@pytest.mark.parametrize("adapter", [KimiK3DenseRuntime, KimiK3PackedRuntime])
def test_k3_mixed_rows_across_cp(adapter):
    """Keep a text row and the next row's image aligned across both CP layouts."""
    batch = KimiK3OmniCollator(max_seq_len=8)([
        {"input_ids": torch.arange(3), "labels": torch.arange(3)},
        {"input_ids": torch.arange(6), "labels": torch.tensor([0, 1, 2, -100, -100, 5]),
         "image_token_starts": torch.tensor([3]), "image_grid_thw": torch.tensor([[1, 2, 4]])},
    ])
    shape = (1, 16) if adapter is KimiK3PackedRuntime else (2, 8)
    labels = torch.tensor([[1, 2, -100, -100, -100, -100, -100, -100], [1, 2, -100, -100, 5, -100, -100, -100]])
    indices = torch.full((2, 8), -1)
    indices[1, 3:5] = torch.arange(2)
    for rank in range(2):
        inputs, loss = _omni_runtime(rank, 2, adapter)(iter([batch]))
        _check_supervision(inputs, loss, labels.view(shape).chunk(2, dim=1)[rank])
        torch.testing.assert_close(inputs["image_feature_indices"], indices.view(shape).chunk(2, dim=1)[rank].flatten())
        padding = ~batch["token_valid_mask"].view(shape).chunk(2, dim=1)[rank]
        torch.testing.assert_close(inputs["router_padding_mask"], padding)
        for key in ("packed_sequence_info", "cu_seq_lens_q", "cu_seq_lens_k"):
            assert (key in inputs) == (adapter is KimiK3PackedRuntime), f"Unexpected {key=} for {adapter=}"


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("shifted", [False, True])
def test_k3_packed_targets_across_cp(rows, shifted):
    """Compare raw Omni and online text supervision at CP cuts inside and between documents."""
    tokens = torch.arange(rows * 8).reshape(rows, 8)
    targets = torch.tensor([[1, 2, -100, 4, 5, 6, 7, -100]] * rows)
    sample = {"input_ids": tokens[0], "labels": tokens[0], "cu_seq_lens": torch.tensor([0, 3, 8]),
              "image_grid_thw": torch.tensor([[3, 2, 4], [1, 2, 4]]), "image_token_starts": torch.tensor([3, 6])}
    if shifted:
        sample["shift_labels"] = targets[0]
    omni = KimiK3OmniCollator(pad_to_length=False)([sample] * rows)
    text = {"input_ids": tokens, "labels": targets if shifted else tokens % 8,
            "cu_seq_lens": torch.tensor([0, 3, 8, 11, 16][:2 * rows + 1], dtype=torch.int32)}
    indices = [-1, -1, -1, 0, 1, -1, 2, 3, -1, -1, -1, 4, 5, -1, 6, 7]
    for rank, expected in enumerate(targets.reshape(1, -1).chunk(2, dim=1)):
        runtime = KimiK3TextBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", tokenizer=None,
            dataloader_context=DataLoaderParallelContext(cp_world_size=2, cp_rank=rank), pp_shared_data=False,
            data_config={"labels_are_shifted": shifted}, source_type="online",
            attention_mode="compressed", runtime_input_adapter=KimiK3PackedRuntime(),
        )
        _check_supervision(*runtime(iter([text])), expected)
        inputs, loss = _omni_runtime(rank, 2)(iter([omni]))
        _check_supervision(inputs, loss, expected)
        region = slice(rank * rows * 4, (rank + 1) * rows * 4)
        assert inputs["image_feature_indices"].tolist() == indices[region], f"Wrong image rows on {rank=}"
        info = inputs["packed_sequence_info"]
        assert info.continues_next == (rows == 1 and rank == 0), f"Wrong continuation on {rank=}"
        assert info.continues_previous == (rows == 1 and rank == 1), f"Wrong continuation on {rank=}"
    assert "shift_labels" not in text


def test_k3_raw_packed_weights_follow_supervised_tokens():
    """Shift source weights once, including single-token documents and masked prompts."""
    batch = {"input_ids": torch.arange(8).reshape(1, 8),
             "labels": torch.tensor([[0, 1, 2, 3, -100, 5, 6, 7]]),
             "cu_seq_lens": torch.tensor([0, 3, 4, 8]),
             "loss_mask": torch.tensor([[0., 0.25, 0.5, 1., 0., 0.5, 0.75, 1.]]),
             "stream_loss_mask": torch.arange(8).reshape(1, 8)}
    inputs, loss = _omni_runtime()(None, external_batch=batch)
    torch.testing.assert_close(inputs["shift_labels"], torch.tensor([[1, 2, -100, -100, 5, 6, 7, -100]]))
    torch.testing.assert_close(loss["loss_mask"], torch.tensor([[0.25, 0.5, 0., 0., 0.5, 0.75, 1., 0.]]))
    torch.testing.assert_close(loss["stream_loss_mask"], torch.tensor([[1, 2, 0, 0, 5, 6, 7, 0]]))
    assert "shift_labels" not in batch


def test_k3_raw_packed_targets_require_complete_document_boundaries():
    """An ambiguous batch must fail before computing any cross-document targets."""
    batch = {"input_ids": torch.arange(4).reshape(1, 4), "labels": torch.arange(4).reshape(1, 4)}
    with pytest.raises(ValueError, match="global cu_seq_lens"):
        _omni_runtime()(None, external_batch=batch)
    with pytest.raises(ValueError, match="token count"):
        _omni_runtime()(None, external_batch={**batch, "cu_seq_lens": torch.tensor([0, 3])})
    with pytest.raises(ValueError, match="one document"):
        documents = {**batch, "cu_seq_lens": torch.tensor([0, 2, 4])}
        _omni_runtime(adapter=KimiK3DenseRuntime)(None, external_batch=documents)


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
    batch = KimiK3OmniCollator(pad_to_length=False)([packed])
    inputs, loss = _omni_runtime()(iter([batch]))
    assert loss["loss_mask"].dtype == torch.bool
    _check_supervision(inputs, loss, result["shift_labels"].repeat(2).unsqueeze(0))
    padded = KimiK3OmniCollator(max_seq_len=12)([result])
    for rank, expected in enumerate(([False] * 6, [False] * 2 + [True] * 4)):
        local, _ = _omni_runtime(rank, 2)(iter([padded]))
        assert local["router_padding_mask"].tolist() == [expected], f"Incorrect image padding on CP rank {rank}"
