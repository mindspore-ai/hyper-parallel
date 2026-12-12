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

import inspect
from types import SimpleNamespace
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from torch import nn

from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer

from hyper_parallel.components.modules.module_family import FamilyRequest, get_family_build_info, resolve_family
from hyper_parallel.components.modules import GatedMultiLatentAttention, KimiDeltaAttention
from hyper_parallel.components.modules.attention.gated_multi_latent_attention.gated_multi_latent_attention import (
    GatedMultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.gated_multi_latent_attention.cp_gated_multi_latent_attention import (
    CPGatedMultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MultiLatentAttentionModule,
)
from hyper_parallel.components.modules.attention.gated_multi_latent_attention import (
    gated_multi_latent_attention_family as gated_mla_family,
)
from hyper_parallel.data.batching.build_collate_fn import OmniCollator, TextPackingCollator
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.distributed._builder.forward_rewriter import _wrap_vocab_parallel_embedding
from hyper_parallel.models.kimi_k3.kimi_k3_spec import export_checkpoint, get_fsdp_prefetch_group
from hyper_parallel.models.kimi_k3.omni_transform import KimiK3OmniTransform
from hyper_parallel.models.kimi_k3.packed_runtime import KimiK3PackedRuntime
from hyper_parallel.models.kimi_k3 import modeling_kimi_k3
from hyper_parallel.models.kimi_k3.components.rms_norm import KimiRMSNorm
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.components.modules.vision.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.gated_mla import (
    CPKimiMultiLatentAttentionModule,
    KimiMultiLatentAttention,
    KimiMultiLatentAttentionModule,
)
from hyper_parallel.models.kimi_k3.components.latent_moe import (
    KimiLatentMoE,
    register_kimi_quantile_balancing_hook,
)


class _SourceSiTU(nn.Module):
    """Small source activation descriptor replaced by the public SiTU implementation."""

    def __init__(self):
        super().__init__()
        self.beta = 1.0
        self.linear_beta = None

    def forward(self, values):
        del values
        raise AssertionError("source activation forward should not be retained")


class _SourceExpert(nn.Module):
    """Minimal source expert with independent gate, up and down matrices."""

    def __init__(self, config, hidden_size):
        super().__init__()
        self.config = config
        self.w1 = nn.Linear(hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, hidden_size, bias=False)
        self.w3 = nn.Linear(hidden_size, config.intermediate_size, bias=False)
        self.act_fn = _SourceSiTU()


class _SourceSharedExpert(nn.Module):
    """Minimal source shared SiTU expert with the released projection names."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = _SourceSiTU()


class _SourceRouter(nn.Module):
    """Source-owned router matrix and correction vector."""

    def __init__(self, config):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(config.num_experts, config.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(config.num_experts), requires_grad=False)
        self.top_k = config.num_experts_per_token
        self.routed_scaling_factor = config.routed_scaling_factor
        self.moe_router_activation_func = config.moe_router_activation_func
        self.num_expert_group = 1
        self.topk_group = 1
        self.moe_renormalize = True


class _SourceMoE(nn.Module):
    """Source module tree matching the released Kimi latent-MoE boundary."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_act="situ",
            hidden_size=4,
            intermediate_size=6,
            num_experts=4,
            num_experts_per_token=2,
            num_shared_experts=1,
            routed_expert_hidden_size=3,
            latent_moe_use_norm=True,
            moe_intermediate_size=6,
            activation_situ_beta=1.0,
            activation_situ_linear_beta=None,
            moe_router_activation_func="sigmoid",
            moe_renormalize=True,
            routed_scaling_factor=1.0,
            rms_norm_eps=1e-6,
        )
        self.experts = nn.ModuleList(
            [
                _SourceExpert(
                    self.config,
                    self.config.routed_expert_hidden_size or self.config.hidden_size,
                )
                for _ in range(self.config.num_experts)
            ]
        )
        self.gate = _SourceRouter(self.config)
        self.routed_expert_down_proj = nn.Linear(self.config.hidden_size, 3, bias=False)
        self.routed_expert_up_proj = nn.Linear(3, self.config.hidden_size, bias=False)
        self.routed_expert_norm = _SourceGatedNorm(3)
        self.shared_experts = _SourceSharedExpert(self.config)


def _source_situ_expert(expert, values, beta=1.0):
    """Evaluate the source separate-matrix SiTU expert formula directly."""
    gate = values @ expert.w1.weight.T
    up = values @ expert.w3.weight.T
    activation = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    return (activation * up) @ expert.w2.weight.T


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
    for expert, count in zip(source.experts, counts):
        if count:
            expert_outputs.append(_source_situ_expert(expert, sorted_tokens[offset : offset + count]))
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


class _SourceGatedNorm(nn.Module):
    """FLA-compatible state contract for source adoption without importing FLA kernels."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = 1e-6


class _SourceKDA(nn.Module):
    """Small released-source KDA tree using ordinary Torch modules."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.num_heads = 2
        self.head_k_dim = self.head_dim = 2
        self.gate_lower_bound = -5.0
        self.use_full_rank_gate = True
        self.layer_idx = 0
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 4, bias=False)
        self.v_proj = nn.Linear(4, 4, bias=False)
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            convolution = nn.Conv1d(4, 4, kernel_size=3, padding=2, groups=4, bias=False)
            convolution.activation = "silu"
            setattr(self, name, convolution)
        self.A_log = nn.Parameter(torch.zeros(2))
        self.dt_bias = nn.Parameter(torch.zeros(4))
        self.f_a_proj = nn.Linear(4, 2, bias=False)
        self.f_b_proj = nn.Linear(2, 4, bias=False)
        self.b_proj = nn.Linear(4, 2, bias=False)
        self.g_proj = nn.Linear(4, 4, bias=False)
        self.o_norm = _SourceGatedNorm(2)
        self.o_proj = nn.Linear(4, 4, bias=False)


def test_kimi_latent_moe_adopts_source_matrices_and_backpropagates():
    """Adopt upstream source keys, retain matrix identities, and train through routed experts."""
    source = _SourceMoE()
    module = KimiLatentMoE(module=source)
    assert get_family_build_info(module).resolved.family.name == "kimi_k3_latent_moe"
    assert module.experts[0].w1.weight is source.experts[0].w1.weight
    assert module.gate.weight is source.gate.weight

    source_inputs = torch.randn(2, 3, source.config.hidden_size, requires_grad=True)
    module_inputs = source_inputs.detach().clone().requires_grad_()
    output = module(module_inputs)
    reference_output = _source_latent_moe_reference(source, source_inputs)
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


def test_kimi_gated_mla_adapts_only_the_kimi_return_contract():
    """Keep the public tuple while both Kimi members expose a single Tensor."""
    hidden_states = torch.randn(1, 2, 4)
    expected = torch.randn_like(hidden_states)
    result = (expected, torch.randn(1, 2, 2))
    for member, adapted in (
        (GatedMultiLatentAttentionModule, False),
        (CPGatedMultiLatentAttentionModule, False),
        (KimiMultiLatentAttentionModule, True),
        (CPKimiMultiLatentAttentionModule, True),
    ):
        module = member.__new__(member)
        nn.Module.__init__(module)
        with patch.object(MultiLatentAttentionModule, "forward", return_value=result):
            actual = module(hidden_states)
        assert actual is (expected if adapted else result)


def test_gated_mla_cp_members_expose_source_constructor():
    """Resolve the public and model-owned CP members through the family constructor."""
    for factory in (GatedMultiLatentAttention, KimiMultiLatentAttention):
        member = resolve_family(FamilyRequest(factory, {}), context={"cp_size": 4})
        assert member.variant == "cp"
        assert "module" in inspect.signature(member.constructor).parameters
        assert "config" in inspect.signature(member.constructor).parameters


def test_gated_mla_accepts_tp2_and_retains_topology_checks():
    """Allow head-sharded gate execution while rejecting invalid TP/CP factorizations."""
    config = SimpleNamespace(num_attention_heads=8)
    for tp, cp, degree in ((2, 1, 1), (2, 2, 2), (4, 2, 2)):
        gated_mla_family.validate_gated_mla_family(
            config=config, module=None, context=None,
            member=SimpleNamespace(axis_sizes={"tp": tp, "cp": cp}, arguments={"ulysses_degree": degree}),
        )
    for tp, cp, degree in ((3, 1, 1), (2, 4, 1)):
        try:
            gated_mla_family.validate_gated_mla_family(
                config=config, module=None, context=None,
                member=SimpleNamespace(axis_sizes={"tp": tp, "cp": cp}, arguments={"ulysses_degree": degree}),
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid gated MLA topology accepted: TP{tp}/CP{cp}/U{degree}")


def test_kimi_latent_moe_ep_checkpoint_roundtrip(tmp_path):
    """Load numbered source weights and export them from the expert-axis storage."""
    source = _SourceMoE()
    source_state = {f"moe.{name}": value for name, value in source.state_dict().items()}
    checkpoint = tmp_path / "model.safetensors"
    save_file(source_state, checkpoint)
    for loader in ("dcp", "legacy"):
        model = nn.Module()
        model.config = source.config
        model.moe = KimiLatentMoE(module=_SourceMoE(), context={"ep_size": 2})
        model._hp_replaced_module_fqns = ("moe",)
        transforms = model.moe.make_transforms()
        for transform in transforms:
            transform.scope_prefix = "moe"
        with torch.no_grad():
            model.moe.experts.w1.zero_()
        HuggingFaceCheckpointer(loader=loader, weights_mapping=transforms).load(
            str(checkpoint), {"model": model}, strict_model=True,
        )
        expected = torch.stack([expert.w1.weight for expert in source.experts])
        torch.testing.assert_close(model.moe.experts.w1, expected, rtol=0, atol=0)
        with patch.object(model, "_hp_used_replacement_weight_conversions", [], create=True):
            exported, save_original_format = export_checkpoint(model, model.state_dict(), True)
        assert save_original_format is False, f"{loader}: expected False, got {save_original_format}"
        assert exported.keys() == source_state.keys(), (
            f"{loader}: missing {source_state.keys() - exported.keys()}, extra {exported.keys() - source_state.keys()}"
        )
        for name, tensor in exported.items():
            torch.testing.assert_close(tensor, source_state[name], rtol=0, atol=0)


def test_kimi_latent_moe_accepts_parallel_axes_but_requires_binding():
    """Parallel execution requires mesh binding, including CP's global QB domain."""
    for axis in ("tp", "cp", "ep"):
        module = KimiLatentMoE(module=_SourceMoE(), context={f"{axis}_size": 2})
        try:
            module(torch.randn(1, 3, module.hidden_dim))
        except RuntimeError as error:
            assert "mesh binding" in str(error)
        else:
            raise AssertionError(f"Unbound {axis.upper()}2 unexpectedly executed")


def test_kimi_latent_moe_quantile_balance_updates_after_optimizer_step_and_restores():
    """Exercise multi-expert latent routing, QB state updates, and checkpoint restore."""
    source = _SourceMoE()
    module = KimiLatentMoE(module=source)
    assert module.quantile_balancer.num_experts == 4
    assert module.quantile_balancer.top_k == 2

    optimizer = torch.optim.SGD(module.parameters(), lr=1e-2, foreach=False)
    hook = register_kimi_quantile_balancing_hook(optimizer, module)
    assert hook is not None
    hidden_states = torch.randn(2, 3, source.config.hidden_size)
    output = module(hidden_states)
    histogram = module.quantile_balancer.required_bias_histogram.clone()
    assert histogram.sum(-1).tolist() == [6, 6, 6, 6]
    output.square().mean().backward()
    previous_bias = module.gate.e_score_correction_bias.detach().clone()
    expected_bias = _source_quantile_bias_update(histogram, previous_bias, module.top_k)
    optimizer.step()

    assert module.quantile_balancer.update_count == 1
    assert module.quantile_balancer.required_bias_histogram.count_nonzero().item() == 0
    assert torch.isfinite(module.gate.e_score_correction_bias).all()
    assert torch.allclose(module.gate.e_score_correction_bias, expected_bias, atol=1e-6, rtol=0)
    assert torch.allclose(module.gate.e_score_correction_bias.mean(), torch.tensor(0.0), atol=1e-6)
    assert not torch.equal(module.gate.e_score_correction_bias, previous_bias)

    restored = KimiLatentMoE(module=_SourceMoE())
    restored.load_state_dict(module.state_dict(), strict=True)
    restored.quantile_balancer.load_state_dict(module.quantile_balancer.state_dict())
    assert restored.quantile_balancer.update_count == 1
    assert torch.equal(
        restored.gate.e_score_correction_bias,
        module.gate.e_score_correction_bias,
    )
    restored.eval()
    restored(torch.randn(1, 2, source.config.hidden_size))
    assert restored.quantile_balancer.required_bias_histogram.count_nonzero().item() == 0


def test_kda_family_adopts_released_source_state_and_returns_tensor():
    """Reuse Kimi's public KDA family for upstream source parameters and output contract."""
    source = _SourceKDA()
    q_weight, norm_weight = source.q_proj.weight, source.o_norm.weight
    module = KimiDeltaAttention(module=source, backend="eager")
    assert get_family_build_info(module).resolved.family.name == "kimi_delta_attention"
    assert module.q_proj.weight is q_weight
    assert module.o_norm.weight is norm_weight

    hidden_states = torch.randn(1, 5, 4, requires_grad=True)
    output = module(hidden_states)
    assert isinstance(output, torch.Tensor)
    assert output.shape == hidden_states.shape
    output.square().mean().backward()
    assert hidden_states.grad is not None
    assert q_weight.grad is not None
    assert norm_weight.grad is not None


def test_model_loader_constructs_the_remote_class_and_preserves_hf_options():
    """The adapter wraps the released source class instead of owning a second model graph."""
    class FakeSource:
        """Small stand-in for the dynamically imported Transformers model class."""

        def _init_weights(self, module):
            del module

        @classmethod
        def _from_config(cls, config, **kwargs):
            del config
            result = cls()
            result.options = kwargs
            result.language_model = SimpleNamespace(
                config=SimpleNamespace(),
                model=SimpleNamespace(),
                tie_weights=lambda *args, **options: (args, options),
            )
            return result

    config = SimpleNamespace(
        auto_map={"AutoModelForCausalLM": "modeling_kimi_k3.KimiK3ForConditionalGeneration"},
        _name_or_path="/checkpoint/kimi-k3",
    )
    with patch.object(modeling_kimi_k3, "prepare_model_import"), \
            patch.object(modeling_kimi_k3, "prepare_training_mask_protocol"), \
            patch.object(modeling_kimi_k3, "prepare_attention_residual_protocol") as prepare_attn_residual, \
            patch.object(modeling_kimi_k3, "configure_attention_residual_backend") as configure_attn_residual, \
            patch.object(modeling_kimi_k3, "get_class_from_dynamic_module", return_value=FakeSource) as load_source:
        model = modeling_kimi_k3.KimiK3ModelFactory.from_config(
            config, attn_implementation="sdpa", trust_remote_code=True,
        )

    load_source.assert_called_once_with(
        "modeling_kimi_k3.KimiK3ForConditionalGeneration", "/checkpoint/kimi-k3", local_files_only=True,
    )
    prepare_attn_residual.assert_called_once_with(FakeSource)
    configure_attn_residual.assert_called_once_with(model, config)
    assert isinstance(model, FakeSource)
    assert "trust_remote_code" not in model.options
    assert model.language_model.config._attn_implementation == "sdpa"
    assert model.language_model.model._use_flash_attention_2 is False
    assert model.tie_weights("word", safe=True) == (("word",), {"safe": True})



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


def test_vocab_parallel_padding_uses_owner_local_index():
    """Only the owning TP shard must suppress the global padding row gradient."""
    for rank, expected_gradient in ((0, [1, 0]), (1, [1, 0])):
        embedding = nn.Embedding(2, 1)
        embedding.padding_idx = 3
        _wrap_vocab_parallel_embedding(embedding, SimpleNamespace(get_local_rank=lambda rank=rank: rank))
        embedding(torch.tensor([0, 2, 3])).sum().backward()
        assert embedding.weight.grad.flatten().tolist() == expected_gradient


def test_vocab_parallel_padding_preserves_embedding_subclass():
    """Preserve the Gemma-style post-lookup scaling and the local padding gradient."""
    class ScaledEmbedding(nn.Embedding):
        def forward(self, input_ids):
            return super().forward(input_ids) * 3

    embedding = ScaledEmbedding(2, 2)
    embedding.weight.data.fill_(1)
    embedding.padding_idx = 3
    _wrap_vocab_parallel_embedding(embedding, SimpleNamespace(get_local_rank=lambda: 1))
    output = embedding(torch.tensor([0, 2, 3]))
    torch.testing.assert_close(output, torch.tensor([[0., 0.], [3., 3.], [3., 3.]]))
    output.sum().backward()
    torch.testing.assert_close(embedding.weight.grad, torch.tensor([[3., 3.], [0., 0.]]))


def test_kda_gate_respects_source_activation():
    """The gated norm must retain both SiLU and sigmoid semantics and derivatives."""
    for activation in ("sigmoid", "silu", "swish"):
        source = _SourceKDA()
        source.o_norm.activation = activation
        member = KimiDeltaAttention(module=source, backend="eager")
        values = torch.ones_like(source.o_norm.weight)
        gate = torch.zeros_like(values, requires_grad=True)
        actual = member.o_norm(values, gate)
        expected = nn.functional.rms_norm(
            values, values.shape, source.o_norm.weight, eps=member.o_norm.variance_epsilon
        )
        expected = expected * (gate.sigmoid() if activation == "sigmoid" else nn.functional.silu(gate))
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
        moe = KimiLatentMoE(module=_SourceMoE())
        moe(nn.functional.one_hot(inputs["input_ids"], 4).float(), padding_mask_T=inputs["router_padding_mask"])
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


def test_nested_moe_prefetch_chains_are_separate():
    """Avoid prefetching a parent whose backward already started."""
    layer = "language_model.model.layers.3"
    paths = [layer, layer + ".block_sparse_moe", layer + ".block_sparse_moe.experts", "mm_projector"]
    assert len({get_fsdp_prefetch_group(path) for path in paths}) == len(paths)


def test_source_rms_norm_preserves_scale_and_bf16_rounding():
    """The model-owned replacement rounds before multiplying by the trainable scale."""
    source = nn.RMSNorm(4, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.copy_(torch.tensor([0.7, 1.1, 1.3, 1.5]))
    norm = KimiRMSNorm(module=source)
    assert norm.weight is source.weight
    x = torch.tensor([[0.45, 1.1, 2.3, 4.6]], dtype=torch.bfloat16, requires_grad=True)
    # The source casts once. Two independent casts would round the two gradient branches separately.
    values = x.float()
    expected = source.weight * (values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + source.eps)).to(x)
    actual = norm(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (x, source.weight)),
                               torch.autograd.grad(expected.sum(), (x, source.weight)), rtol=0, atol=0)


def test_raw_vision_config_and_state_adoption():
    """A single graph handles raw vt_* fields and preserves source Parameter identities."""
    vision = SimpleNamespace(
        vt_hidden_size=16, vt_num_hidden_layers=1, vt_num_attention_heads=2, vt_intermediate_size=32,
        patch_size=2, merge_kernel_size=(2, 2), merge_type="sd2_tpool", pos_emb_type="divided_fixed",
        init_pos_emb_height=4, init_pos_emb_width=4, init_pos_emb_time=4, mm_projector_type="patchmergerv2",
        mm_hidden_size=16, text_hidden_size=32, projector_ln_eps=1e-6,
    )
    source = TemporalVisionTransformer(config=vision)
    adopted = TemporalVisionTransformer(module=source)
    assert not hasattr(vision, "hidden_size")
    for name, parameter in source.named_parameters():
        assert adopted.get_parameter(name) is parameter
    projector = SpatialPatchProjection(config=SimpleNamespace(vision_config=vision))
    pixels = torch.randn(48, 3, 2, 2, requires_grad=True)
    grid = torch.tensor([[3, 4, 4]])
    result = projector(adopted(pixels, grid))[0]
    assert result.shape == (4, 32)
    result.sum().backward()
    assert pixels.grad is not None and torch.isfinite(pixels.grad).all()
