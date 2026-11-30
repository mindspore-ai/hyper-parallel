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
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.models.kimi_k3.components.latent_moe import (
    KimiLatentMoE,
    register_kimi_quantile_balancing_hook,
)
from hyper_parallel.models.kimi_k3 import modeling_kimi_k3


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
        assert (reference_grad is None) == (module_grad is None)
        if reference_grad is None:
            continue
        assert torch.isfinite(reference_grad).all()
        assert torch.isfinite(module_grad).all()
        assert torch.allclose(module_grad, reference_grad, atol=2e-6, rtol=2e-5)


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
        model = modeling_kimi_k3.KimiK3ForConditionalGeneration.from_config(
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
