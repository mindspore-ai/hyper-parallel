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
"""Full-network tests for the Qwen3-Omni thinker over both MoE paths.

Builds a tiny real ``Qwen3OmniMoeForConditionalGeneration`` through
``HyperAutoModelForMultimodalLM.from_config`` and checks both sparse-MoE
paths end to end:

* T1 — the default (no override) stock eager path: forward produces finite
  logits, a text-only batch reaches gradients on every decoder parameter
  (per-expert weights included, routed sparsely) and leaves the audio /
  vision towers untouched.
* T2 — the declarative replacement path: the same build entry with a
  ``module_replacements`` spec swaps every thinker sparse-MoE block for the
  family block; checkpoint converters reproduce the stock expert weights
  exactly and the packed network's logits match the stock network's.

CPU boundary: the shared grouped-experts kernels (token permute/unpermute,
grouped GEMM, swiglu) are NPU-only. T2 patches pure-Torch reference kernels
onto the ``grouped_experts`` module so the full network runs on CPU; parity
against the real NPU kernels is covered by the 8-card step-0 loss-parity
run, not here.
"""

import pytest
import torch

from tests.common.mark_utils import arg_mark

_NUM_LAYERS = 2
_NUM_EXPERTS = 4
_TOP_K = 2
_HIDDEN = 32
_INTERMEDIATE = 16
_VOCAB = 128


def _tiny_omni_config():
    """Build a tiny real Qwen3OmniMoeConfig (shrunken towers, 2 decoder layers)."""
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (  # pylint: disable=import-outside-toplevel
        Qwen3OmniMoeConfig,
    )

    config = Qwen3OmniMoeConfig()
    config.enable_audio_output = False
    text = config.thinker_config.text_config
    text.num_hidden_layers = _NUM_LAYERS
    text.hidden_size = _HIDDEN
    text.num_attention_heads = 4
    text.num_key_value_heads = 2
    text.intermediate_size = 32
    text.moe_intermediate_size = _INTERMEDIATE
    text.num_experts = _NUM_EXPERTS
    text.num_experts_per_tok = _TOP_K
    text.vocab_size = _VOCAB
    # Stock rotary init crashes without mrope sections (multimodal RoPE).
    text.rope_scaling = {"mrope_section": [16, 8, 8]}
    vision = config.thinker_config.vision_config
    vision.depth = 2
    vision.hidden_size = 16
    vision.num_heads = 2
    vision.out_hidden_size = _HIDDEN
    audio = config.thinker_config.audio_config
    audio.num_mel_bins = 8
    audio.encoder_layers = 2
    audio.d_model = 16
    audio.encoder_ffn_dim = 32
    audio.encoder_attention_heads = 2
    audio.downsample_hidden_size = 8
    audio.output_dim = _HIDDEN
    return config


def _build_model(**kwargs):
    """Build the tiny thinker through the shared AutoModels entry, on CPU."""
    from hyper_parallel.models._transformers import (  # pylint: disable=import-outside-toplevel
        HyperAutoModelForMultimodalLM,
    )

    torch.manual_seed(0)
    model = HyperAutoModelForMultimodalLM.from_config(
        _tiny_omni_config(),
        torch_dtype=torch.float32,
        attn_implementation="eager",
        **kwargs,
    )
    if next(model.parameters()).device.type != "cpu":
        model = model.to("cpu")
    return model


def _reference_moe_token_permute(tokens, indices):
    """CPU reference for ``torch_npu.npu_moe_token_permute`` (token -> expert major)."""
    flat_indices = indices.reshape(-1)
    order = torch.argsort(flat_indices, stable=True)
    token_ids = torch.arange(tokens.shape[0]).repeat_interleave(indices.shape[1])
    return tokens[token_ids[order]], order


def _reference_moe_token_unpermute(permuted, sorted_indices, probs):
    """CPU reference for ``torch_npu.npu_moe_token_unpermute`` with top-k weights."""
    num_tokens, top_k = probs.shape
    scattered = torch.zeros_like(permuted)
    scattered[sorted_indices] = permuted
    weighted = scattered.view(num_tokens, top_k, -1) * probs.unsqueeze(-1)
    return weighted.sum(dim=1)


def _reference_swiglu(x, dim=-1):
    """CPU reference for ``torch_npu.npu_swiglu`` (silu-gated split multiply)."""
    half = x.shape[dim] // 2
    gate, up = x.split(half, dim=dim)
    return torch.nn.functional.silu(gate) * up


def _reference_grouped_matmul(x, weights, bias=None, group_list=None, group_type=0,
                              group_list_type=0):
    """CPU reference for the grouped GEMM: one matmul per expert segment."""
    del bias, group_type, group_list_type
    segments = []
    start = 0
    for expert_index, end in enumerate(group_list.tolist()):
        end = int(end)
        segments.append(x[start:end] @ weights[expert_index])
        start = end
    return torch.cat(segments, dim=0)


def _patch_reference_kernels(monkeypatch, grouped_experts):
    """Bind the CPU reference kernels where the shared module looks them up."""
    monkeypatch.setattr(grouped_experts, "moe_token_permute", _reference_moe_token_permute)
    monkeypatch.setattr(grouped_experts, "moe_token_unpermute", _reference_moe_token_unpermute)
    monkeypatch.setattr(grouped_experts, "grouped_matmul", _reference_grouped_matmul)
    # GroupedExperts binds its activation at construction time; patch before
    # the factory runs so the reference swiglu is what gets captured.
    monkeypatch.setattr(grouped_experts, "npu_swiglu", _reference_swiglu)


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_default_path_full_network_forward_backward() -> None:
    """T1: the stock eager path builds, forwards and backprops end to end."""
    #lizard forgives
    pytest.importorskip("transformers")

    model = _build_model()
    input_ids = torch.randint(0, _VOCAB, (2, 5))
    output = model.thinker(input_ids=input_ids)
    assert tuple(output.logits.shape) == (2, 5, _VOCAB)
    assert torch.isfinite(output.logits).all()

    output.logits.float().sum().backward()
    grads = {name: parameter.grad for name, parameter in model.named_parameters()}
    assert any(grad is not None for grad in grads.values())
    assert all(
        torch.isfinite(grad).all() for grad in grads.values() if grad is not None
    )
    # A text-only batch must touch every non-expert decoder parameter and the
    # router gate; per-expert weights are touched sparsely by routing.
    for name, grad in grads.items():
        if name.startswith(("thinker.model.", "thinker.lm_head.")):
            if ".mlp.experts." in name:
                continue
            assert grad is not None, f"decoder parameter without gradient: {name}"
    gate_grads = [grad for name, grad in grads.items() if ".mlp.gate.weight" in name]
    assert len(gate_grads) == _NUM_LAYERS
    assert all(grad is not None for grad in gate_grads)
    expert_grads = [
        grad for name, grad in grads.items()
        if ".mlp.experts." in name and grad is not None
    ]
    assert expert_grads, "sparse routing must reach per-expert weights"
    assert any(grad.abs().sum() > 0 for grad in expert_grads)
    # The towers are outside the text-only graph.
    for name, grad in grads.items():
        if name.startswith(("thinker.audio_tower.", "thinker.visual.")):
            assert grad is None, f"tower parameter unexpectedly touched: {name}"


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_replacement_path_matches_default_and_packs_gradients(
    monkeypatch,
) -> None:
    """T2: the replacement path packs, reproduces and backprops the same logits."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch_npu")
    from transformers.models.qwen3_omni_moe import (  # pylint: disable=import-outside-toplevel
        modeling_qwen3_omni_moe as omni_modeling,
    )
    from hyper_parallel.components.modules.moe.grouped_experts import (  # pylint: disable=import-outside-toplevel
        grouped_experts,
    )
    from hyper_parallel.distributed.mesh import (  # pylint: disable=import-outside-toplevel
        DistributedSetup,
    )
    from hyper_parallel.models.replacement import (  # pylint: disable=import-outside-toplevel
        ModuleReplacementSpec,
    )
    from hyper_parallel.models.qwen3_omni.adapter.conversion import (  # pylint: disable=import-outside-toplevel
        module_replacement,
    )

    # Reference logits from the stock network on the same batch.
    stock = _build_model()
    input_ids = torch.randint(0, _VOCAB, (2, 5))
    reference = stock.thinker(input_ids=input_ids).logits.detach().clone()

    _patch_reference_kernels(monkeypatch, grouped_experts)
    setup = DistributedSetup()
    setup.module_replacements = (
        ModuleReplacementSpec(
            match=("*thinker.model.layers.*.mlp",),
            factory=module_replacement.replace_qwen3_omni_sparse_moe_block,
            module_type=omni_modeling.Qwen3OmniMoeThinkerTextSparseMoeBlock,
        ),
    )
    replaced = _build_model(distributed_setup=setup)

    # Topology: every matched block swapped, packed layout installed, the
    # per-expert ModuleList gone.
    for layer in replaced.thinker.model.layers:
        assert isinstance(layer.mlp, module_replacement.Qwen3OmniSparseMoeBlock)
        assert isinstance(layer.mlp.experts, grouped_experts.GroupedExpertsModule)
    names = {name for name, _ in replaced.named_parameters()}
    assert not any(".mlp.experts.0." in name for name in names)
    for layer_index in range(_NUM_LAYERS):
        assert f"thinker.model.layers.{layer_index}.mlp.experts.gate_up_proj" in names
        assert f"thinker.model.layers.{layer_index}.mlp.experts.down_proj" in names
    gate_up = replaced.thinker.model.layers[0].mlp.experts.gate_up_proj
    down = replaced.thinker.model.layers[0].mlp.experts.down_proj
    assert tuple(gate_up.shape) == (_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
    assert tuple(down.shape) == (_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE)

    # Checkpoint semantics: transfer every identically named parameter from
    # the stock network, and the packed expert weights through the declared
    # converters (the load-time path a real checkpoint takes).
    stock_params = dict(stock.named_parameters())
    with torch.no_grad():
        for name, parameter in replaced.named_parameters():
            if ".mlp.experts." in name:
                continue
            parameter.copy_(stock_params[name])
    _load_packed_experts_through_converters(replaced, stock_params)

    logits = replaced.thinker(input_ids=input_ids).logits
    torch.testing.assert_close(logits, reference, rtol=1e-5, atol=1e-5)

    # The packed parameters carry the gradients the per-expert weights used to.
    logits.float().sum().backward()
    packed = {
        name: parameter for name, parameter in replaced.named_parameters()
        if ".mlp.experts.gate_up_proj" in name or ".mlp.experts.down_proj" in name
    }
    assert len(packed) == 2 * _NUM_LAYERS
    for name, parameter in packed.items():
        assert parameter.grad is not None, f"packed parameter without gradient: {name}"
        assert parameter.grad.abs().sum() > 0, f"packed parameter with zero gradient: {name}"
    for layer_index in range(_NUM_LAYERS):
        gate = replaced.get_parameter(f"thinker.model.layers.{layer_index}.mlp.gate.weight")
        assert gate.grad is not None and gate.grad.abs().sum() > 0


def _load_packed_experts_through_converters(replaced, stock_params) -> None:
    """Feed the stock per-expert weights through the block converters."""
    for layer_index, layer in enumerate(replaced.thinker.model.layers):
        source = {
            (expert_index, projection): stock_params[
                f"thinker.model.layers.{layer_index}.mlp.experts."
                f"{expert_index}.{projection}.weight"
            ]
            for expert_index in range(_NUM_EXPERTS)
            for projection in ("gate_proj", "up_proj", "down_proj")
        }
        for transform in layer.mlp.make_transforms():
            collected = {
                pattern: [
                    source[(expert_index, pattern.split(".")[-2])]
                    for expert_index in range(_NUM_EXPERTS)
                ]
                for pattern in transform.source_patterns
            }
            for operation in transform.operations:
                collected = operation.convert(
                    collected,
                    source_patterns=transform.source_patterns,
                    target_patterns=transform.target_patterns,
                )
            target = transform.target_patterns[0]
            with torch.no_grad():
                dict(layer.mlp.named_parameters())[target].copy_(collected[target])


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_checkpoint_converters_round_trip_stock_expert_weights() -> None:
    """Packed converter output inverts to the stock weights and matches their math."""
    pytest.importorskip("transformers")
    pytest.importorskip("torch_npu")
    from transformers.models.qwen3_omni_moe import (  # pylint: disable=import-outside-toplevel
        modeling_qwen3_omni_moe as omni_modeling,
    )
    from hyper_parallel.models.qwen3_omni.adapter.conversion import (  # pylint: disable=import-outside-toplevel
        module_replacement,
    )

    torch.manual_seed(0)
    model = omni_modeling.Qwen3OmniMoeForConditionalGeneration(_tiny_omni_config())
    block = model.thinker.model.layers[0].mlp
    replacement = module_replacement.replace_qwen3_omni_sparse_moe_block(
        module=block,
        module_fqn="thinker.model.layers.0.mlp",
        context={"num_layers": _NUM_LAYERS},
    )
    transforms = replacement.make_transforms()
    assert len(transforms) == 2

    packed = {}
    for transform in transforms:
        collected = {
            pattern: [
                dict(block.experts[expert_index].named_parameters())[f"{pattern.split('.')[-2]}.weight"]
                for expert_index in range(_NUM_EXPERTS)
            ]
            for pattern in transform.source_patterns
        }
        for operation in transform.operations:
            collected = operation.convert(
                collected,
                source_patterns=transform.source_patterns,
                target_patterns=transform.target_patterns,
            )
        packed[transform.target_patterns[0]] = collected[transform.target_patterns[0]]

    gate_up = packed["experts.gate_up_proj"]
    down = packed["experts.down_proj"]
    assert tuple(gate_up.shape) == (_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
    assert tuple(down.shape) == (_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE)

    # Reverse leg of the round trip: unpacking the packed tensors recovers
    # the stock per-expert weights bit for bit.
    for expert_index in range(_NUM_EXPERTS):
        expert = block.experts[expert_index]
        assert torch.equal(gate_up[expert_index, :_INTERMEDIATE],
                           expert.gate_proj.weight)
        assert torch.equal(gate_up[expert_index, _INTERMEDIATE:],
                           expert.up_proj.weight)
        assert torch.equal(down[expert_index], expert.down_proj.weight)

    # Forward math parity: the packed checkpoint layout computes the same
    # expert MLP as the stock gate/up/down projections.
    tokens = torch.randn(7, _HIDDEN)
    for expert_index in range(_NUM_EXPERTS):
        expert = block.experts[expert_index]
        reference = (
            torch.nn.functional.silu(tokens @ expert.gate_proj.weight.t())
            * (tokens @ expert.up_proj.weight.t())
        ) @ expert.down_proj.weight.t()
        packed_out = (
            torch.nn.functional.silu(tokens @ gate_up[expert_index, :_INTERMEDIATE].t())
            * (tokens @ gate_up[expert_index, _INTERMEDIATE:].t())
        ) @ down[expert_index].t()
        torch.testing.assert_close(packed_out, reference, rtol=1e-5, atol=1e-6)
