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
"""replacements: Qwen3-Omni sparse-MoE block onto the generic grouped experts.

The stock Transformers 4.57 ``Qwen3OmniMoeThinkerTextSparseMoeBlock`` stores
its routed experts as a ``ModuleList`` of per-expert MLPs and dispatches them
in a per-expert Python loop. This replacement swaps the whole block for a
family block that keeps the stock router math verbatim (the ``gate`` Linear is
reused as the same instance) and routes the expert computation through the
generic :class:`~hyper_parallel.components.modules.GroupedExperts` — the packed
grouped-GEMM layout (``gate_up_proj`` / ``down_proj`` 3-D parameters) with the
NPU kernels in ``components.functional``. No second family kernel exists
here.

Checkpoint loading is routed through ``make_transforms()`` converters whose
``PackExperts`` operation stacks the per-expert Linear weights collected from
the HF checkpoint into the packed layout, so the original checkpoint loads
unchanged.

The factory stays importable on CPU-only checkouts: contract validation is
pure Python and runs before the lazy ``components`` import; constructing
``GroupedExperts`` only lays out parameters (its forward calls the NPU
kernels).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.checkpoint.weight_conversion import (
    ConversionOps,
    Transpose,
    WeightConverter,
)
from hyper_parallel.models.replacement import (
    module_replacement,
)

__all__ = ["replace_qwen3_omni_sparse_moe_block"]


class PackExperts(ConversionOps):
    """Stack collected per-expert tensors into one packed 3-D parameter.

    ``convert`` receives ``{source_pattern: [tensor_e0, ...]}`` from the
    routing layer (loaders appended in checkpoint-key order, so experts
    arrive as experts.0..experts.N-1). With two source patterns (gate_proj +
    up_proj) each expert's pair is concatenated along dim 0 first
    (``cat(gate, up)`` per expert), then the experts are stacked:
    ``[E, 2I, H_out-in]`` in the per-Linear ``[out, in]`` orientation. With
    one pattern (down_proj) it is a plain stack ``[E, H, I]``.
    """

    @torch.no_grad()
    def convert(
        self,
        input_dict: dict[str, Any],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Stack per-expert tensors into one packed 3-D tensor."""
        del kwargs  # model/config/... are unused by pure stacking
        expected = len(source_patterns)
        missing = [pattern for pattern in source_patterns if pattern not in input_dict]
        if missing:
            raise ValueError(f"PackExperts missing collected patterns: {missing}")
        stacks = []
        for pattern in source_patterns:
            values = input_dict[pattern]
            tensors = [value() if callable(value) else value for value in values]
            if len(tensors) == 0:
                raise ValueError(f"PackExperts collected no tensors for {pattern!r}")
            stacks.append(torch.stack(tensors, dim=0).contiguous())
        if expected == 1:
            packed = stacks[0]
        elif expected == 2:
            # gate stack [E, I, H] + up stack [E, I, H] -> [E, 2I, H]
            packed = torch.cat(stacks, dim=1).contiguous()
        else:
            raise ValueError(f"PackExperts supports 1-2 source patterns, got {expected}")
        return {target_patterns[0]: packed}

    @property
    def reverse_op(self) -> ConversionOps:
        """Reversal is unsupported: one packed parameter cannot emit N experts."""
        raise NotImplementedError(
            "PackExperts reversal requires emitting one tensor per expert "
            "from a single packed parameter, which the transform pattern "
            "machinery cannot express; original-format saving of packed-"
            "expert blocks is unsupported"
        )


class Qwen3OmniSparseMoeBlock(nn.Module):
    """Drop-in ``Qwen3OmniMoeThinkerTextSparseMoeBlock`` on ``GroupedExperts``.

    Keeps the router ``gate`` Linear as the same instance as the source block
    (``mlp.gate.weight`` loads through the untouched base mapping) and holds
    the routed experts as one generic ``GroupedExperts``. The forward keeps
    the stock block contract verbatim — router math (softmax fp32 / topk /
    norm_topk_prob / cast back), then the batched expert call, then the
    reshape — and returns ``(hidden_states, router_logits)``.
    """

    def __init__(
        self,
        *,
        gate: nn.Linear,
        num_experts: int,
        top_k: int,
        norm_topk_prob: bool,
        experts: nn.Module,
    ) -> None:
        """Assemble the block from the reused router and the packed experts."""
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = norm_topk_prob
        self.gate = gate  # same instance: base router weight loads unchanged
        self.experts = experts

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Router + batched grouped-experts forward; returns (hidden, router_logits)."""
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # Router math copied verbatim from the stock 4.57 block forward.
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:  # only diff with mixtral sparse moe block!
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)
        final_hidden_states = self.experts(hidden_states, selected_experts, routing_weights)
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits

    def make_transforms(self) -> list[WeightConverter]:
        """Per-block converters stacking the per-expert checkpoint tensors."""
        return [
            WeightConverter(
                source_patterns=["experts.*.gate_proj.weight", "experts.*.up_proj.weight"],
                target_patterns=["experts.gate_up_proj"],
                operations=[PackExperts(), Transpose(dim0=-2, dim1=-1)],
            ),
            WeightConverter(
                source_patterns=["experts.*.down_proj.weight"],
                target_patterns=["experts.down_proj"],
                operations=[PackExperts(), Transpose(dim0=-2, dim1=-1)],
            ),
        ]


class _BatchedExpertsSource(nn.Module):
    """One-shot ModuleList-to-batched source view for ``GroupedExperts``.

    The stock block stores ``experts`` as a ``ModuleList`` of per-expert MLPs,
    while the generic ``GroupedExperts`` constructor consumes a source module
    holding the packed 3-D ``gate_up_proj``/``down_proj`` parameters. This
    shim exposes the packed layout — in the NPU orientation
    (``is_transposed=True``, ``[E, H, 2I]`` / ``[E, I, H]``) so
    ``GroupedExperts`` adopts the parameters as-is, no second transposition —
    plus the geometry and config attributes it infers from. It is never
    installed in the model tree; it exists only for the one constructor call.
    """

    def __init__(
        self,
        *,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype,
        device: torch.device | str | None,
        config: Any,
    ) -> None:
        """Allocate the packed parameters in the NPU layout."""
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.config = config
        self.is_transposed = True
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_experts, hidden_size, 2 * intermediate_size,
                dtype=dtype, device=device,
            )
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                num_experts, intermediate_size, hidden_size,
                dtype=dtype, device=device,
            )
        )


def _validate_sparse_moe_block_contract(module: nn.Module, module_fqn: str) -> None:
    """Validate the stock 4.57 SparseMoeBlock shape (pure Python, CPU-safe).

    The replacement requires the stock Transformers 4.57 form: ``experts`` is
    a ``ModuleList`` of per-expert MLPs each holding gate/up/down ``nn.Linear``
    projections of uniform geometry, plus the flat router ``gate`` Linear. A
    batched-experts release whose ``experts`` already exposes packed
    parameters is out of contract for this factory — it matches a different
    source type.
    """
    if not isinstance(module, nn.Module):
        raise TypeError(f"{module_fqn}: replacement source must be an nn.Module")
    experts = getattr(module, "experts", None)
    if not isinstance(experts, nn.ModuleList):
        raise TypeError(
            f"{module_fqn}: the Qwen3-Omni sparse-MoE replacement requires the "
            "stock Transformers 4.57 layout (``experts`` as a ModuleList of "
            f"per-expert MLPs); got {type(experts).__name__}"
        )
    for name in ("gate", "num_experts", "top_k", "norm_topk_prob"):
        if not hasattr(module, name):
            raise TypeError(f"{module_fqn}: source block is missing {name!r}")
    if not isinstance(module.gate, nn.Linear):
        raise TypeError(f"{module_fqn}: source block ``gate`` must be an nn.Linear router")
    for expert in experts:
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(expert, name, None)
            if not isinstance(projection, nn.Linear):
                raise TypeError(
                    f"{module_fqn}: per-expert MLPs must hold gate/up/down "
                    f"nn.Linear projections; expert {type(expert).__name__} "
                    f"is missing a Linear {name!r}"
                )


@module_replacement
def replace_qwen3_omni_sparse_moe_block(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> nn.Module:
    """Replace the stock sparse-MoE block with the family ``GroupedExperts`` block.

    Validates the stock 4.57 contract, builds the packed batched source view
    from the source block's expert geometry (device following the source
    Linear parameters — meta on the training build path), and delegates the
    expert module construction to the generic
    :class:`~hyper_parallel.components.modules.GroupedExperts`. Checkpoint
    loading is routed through the block's ``make_transforms()`` stacking
    converters, so the original HF checkpoint loads unchanged.
    """
    # geometry comes from the source module itself; the context is passed
    # through to GroupedExperts, which only reads the parallel axes from it.
    _validate_sparse_moe_block_contract(module, module_fqn)
    # _validate_replacement requires training-state parity with the source.
    was_training = module.training
    first_expert = module.experts[0]
    gate_proj = first_expert.gate_proj
    hidden_size = gate_proj.in_features
    moe_intermediate_size = gate_proj.out_features
    dtype = gate_proj.weight.dtype
    # The replacement runs under init_empty_weights on the training build
    # path (meta parameters); keep the packed view on the meta device there so
    # the shared meta -> to_empty materialization handles the packed
    # parameters exactly like the stock ones. On an eager source the packed
    # view allocates real storage and the checkpoint converters fill it.
    device = gate_proj.weight.device if gate_proj.weight.device.type == "meta" else None
    # Lazy: the modules package wraps NPU-only functional backends, and the
    # contract validation above must stay runnable on CPU-only checkouts.
    from hyper_parallel.components.modules import GroupedExperts  # pylint: disable=C0415

    source = _BatchedExpertsSource(
        num_experts=module.num_experts,
        hidden_size=hidden_size,
        intermediate_size=moe_intermediate_size,
        dtype=dtype,
        device=device,
        config=first_expert.config,
    )
    experts = GroupedExperts(module=source, module_fqn=module_fqn, context=context)
    replacement = Qwen3OmniSparseMoeBlock(
        gate=module.gate,
        num_experts=module.num_experts,
        top_k=module.top_k,
        norm_topk_prob=module.norm_topk_prob,
        experts=experts,
    )
    replacement.train(was_training)
    return replacement
