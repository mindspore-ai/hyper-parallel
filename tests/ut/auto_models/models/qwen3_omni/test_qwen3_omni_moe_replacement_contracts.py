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
"""CPU contracts for the Qwen3-Omni sparse-MoE module replacement."""
# pylint: disable=protected-access

import torch
from torch import nn

from hyper_parallel.models.qwen3_omni.adapter.conversion.module_replacement import (
    PackExperts,
    Qwen3OmniSparseMoeBlock,
    _validate_sparse_moe_block_contract,
    replace_qwen3_omni_sparse_moe_block,
)
from hyper_parallel.models.replacement import ModuleReplacementSpec
from tests.common.mark_utils import arg_mark

_NUM_EXPERTS = 4
_HIDDEN = 8
_INTERMEDIATE = 6
_TOP_K = 2


class _ExpertConfig:
    """Minimal config object with the fields GroupedExperts reads."""

    initializer_range = 0.02
    hidden_act = "silu"
    num_exports = _NUM_EXPERTS
    hidden_size = _HIDDEN
    moe_intermediate_size = _INTERMEDIATE


class _ExpertMLP(nn.Module):
    """Stock-form per-expert MLP (gate/up/down Linear, config stored)."""

    def __init__(self, config) -> None:
        """Build the three projections of the stock 4.57 layout."""
        super().__init__()
        self.config = config
        self.hidden_size = _HIDDEN
        self.intermediate_size = _INTERMEDIATE
        self.gate_proj = nn.Linear(_HIDDEN, _INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(_HIDDEN, _INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(_INTERMEDIATE, _HIDDEN, bias=False)


class _SparseMoeBlock(nn.Module):
    """Stock-form sparse-MoE block (ModuleList experts + flat gate)."""

    def __init__(self) -> None:
        """Build the stock 4.57 structure the factory must accept."""
        super().__init__()
        self.num_experts = _NUM_EXPERTS
        self.top_k = _TOP_K
        self.norm_topk_prob = True
        self.gate = nn.Linear(_HIDDEN, _NUM_EXPERTS, bias=False)
        self.experts = nn.ModuleList([_ExpertMLP(_ExpertConfig()) for _ in range(_NUM_EXPERTS)])


def _build_replacement(block: _SparseMoeBlock) -> Qwen3OmniSparseMoeBlock:
    """Run the factory on a stock-form block."""
    replacement = replace_qwen3_omni_sparse_moe_block(
        module=block,
        module_fqn="thinker.model.layers.0.mlp",
        context={"num_layers": 1},
    )
    assert isinstance(replacement, Qwen3OmniSparseMoeBlock)
    return replacement


def test_factory_contract_rejects_non_stock_layouts() -> None:
    """The pure-Python contract fires on batched sources and missing fields."""
    batched = nn.Module()
    batched.experts = nn.Parameter(torch.empty(1))  # type: ignore[assignment]
    try:
        _validate_sparse_moe_block_contract(batched, "x.mlp")
    except TypeError:
        pass
    else:
        raise AssertionError("batched experts must be rejected as out of contract")

    empty = nn.Module()
    try:
        _validate_sparse_moe_block_contract(empty, "x.mlp")
    except TypeError:
        pass
    else:
        raise AssertionError("missing experts must be rejected")

    block = _SparseMoeBlock()
    del block.gate
    try:
        _validate_sparse_moe_block_contract(block, "x.mlp")
    except TypeError:
        pass
    else:
        raise AssertionError("missing router must be rejected")


def test_factory_builds_packed_grouped_experts() -> None:
    """The factory delegates to GroupedExperts holding the packed parameters."""
    block = _SparseMoeBlock()
    replacement = _build_replacement(block)

    # Router identity is preserved: the same gate instance, loads unchanged.
    assert replacement.gate is block.gate
    assert replacement.training == block.training

    experts = replacement.experts
    named = dict(experts.named_parameters())
    assert set(named) == {"gate_up_proj", "down_proj"}
    # NPU grouped-GEMM layout, not the transformers [out, in] orientation.
    assert tuple(named["gate_up_proj"].shape) == (_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
    assert tuple(named["down_proj"].shape) == (_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE)
    assert experts.is_transposed is True

    # The stock per-expert parameter names are gone from the block.
    block_params = dict(replacement.named_parameters())
    assert "experts.0.gate_proj.weight" not in block_params
    assert "experts.gate_up_proj" in block_params
    assert "experts.down_proj" in block_params
    assert "gate.weight" in block_params


def test_factory_random_initialization_contract() -> None:
    """reset_parameters works from config.initializer_range (meta build path)."""
    replacement = _build_replacement(_SparseMoeBlock())
    replacement.experts.reset_parameters()
    for parameter in replacement.experts.parameters():
        assert torch.isfinite(parameter).all()


def test_make_transforms_stack_and_transpose_checkpoint_tensors() -> None:
    """PackExperts produce the packed checkpoint layout from per-expert weights."""
    block = _SparseMoeBlock()
    with torch.no_grad():
        for index, expert in enumerate(block.experts):
            expert.gate_proj.weight.fill_(index + 1.0)
            expert.up_proj.weight.fill_(index + 11.0)
            expert.down_proj.weight.fill_(index + 21.0)
    replacement = _build_replacement(block)

    transforms = replacement.make_transforms()
    assert len(transforms) == 2
    gate_up_transform, down_transform = transforms

    def run(transform, source_tensors):
        collected = {
            f"experts.*.{name}.weight": tensors
            for name, tensors in source_tensors.items()
        }
        for operation in transform.operations:
            collected = operation.convert(
                collected,
                source_patterns=transform.source_patterns,
                target_patterns=transform.target_patterns,
            )
        return collected

    packed_gate_up = run(
        gate_up_transform,
        {
            "gate_proj": [block.experts[i].gate_proj.weight for i in range(_NUM_EXPERTS)],
            "up_proj": [block.experts[i].up_proj.weight for i in range(_NUM_EXPERTS)],
        },
    )["experts.gate_up_proj"]
    packed_down = run(
        down_transform,
        {"down_proj": [block.experts[i].down_proj.weight for i in range(_NUM_EXPERTS)]},
    )["experts.down_proj"]

    # Per-Linear [out, in] weights stack to [E, out, in] then transpose into
    # the NPU grouped-GEMM orientation the packed parameters hold.
    assert tuple(packed_gate_up.shape) == (_NUM_EXPERTS, 2 * _INTERMEDIATE, _HIDDEN)
    assert tuple(packed_down.shape) == (_NUM_EXPERTS, _HIDDEN, _INTERMEDIATE)
    for expert_index in range(_NUM_EXPERTS):
        gate_weight = block.experts[expert_index].gate_proj.weight
        up_weight = block.experts[expert_index].up_proj.weight
        down_weight = block.experts[expert_index].down_proj.weight
        # packed[e] is the transposed [in, out] form: columns 0:I are gate,
        # columns I:2I are up; down likewise transposed.
        assert torch.equal(packed_gate_up[expert_index, :_INTERMEDIATE], gate_weight)
        assert torch.equal(packed_gate_up[expert_index, _INTERMEDIATE:], up_weight)
        assert torch.equal(packed_down[expert_index], down_weight)


def test_pack_experts_rejects_missing_patterns() -> None:
    """The stacking operation refuses incomplete collections."""
    pack = PackExperts()
    try:
        pack.convert({}, source_patterns=["a.weight"], target_patterns=["packed"])
    except ValueError:
        pass
    else:
        raise AssertionError("missing patterns must raise")

    try:
        pack.convert(
            {"a.weight": []},
            source_patterns=["a.weight"],
            target_patterns=["packed"],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("empty collections must raise")


@arg_mark(
    plat_marks=["cpu_linux", "cpu_macos"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_factory_is_a_registered_module_replacement() -> None:
    """The factory carries the @module_replacement marker and builds a spec."""
    assert getattr(replace_qwen3_omni_sparse_moe_block, "_hp_module_replacement", False)
    spec = ModuleReplacementSpec(
        match=("*thinker.model.layers.*.mlp",),
        factory=replace_qwen3_omni_sparse_moe_block,
    )
    assert spec.factory is replace_qwen3_omni_sparse_moe_block
