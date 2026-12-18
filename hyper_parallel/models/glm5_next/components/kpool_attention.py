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
"""GLM's expanded HF reference layout, with shared KPool routing and CP transport."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.csa_layout import CSATNDPlan, causal_prefix_plan
from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule, _TPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention_family import (
    kpool_parallel_spec, kpool_sharding, validate_kpool_family,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.ops.impl.block_sparse_attention import block_token_mask
from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.models.replacement import module_replacement

from .packed import document_scales


class _ExpandedKVMixin:
    """Match HF rounding by projecting per-head KV after any CP exchange."""

    def project_query(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep Q in head space and expose the latent for indexer queries.

        Args:
            hidden_states: Local decoder states.
        """
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).reshape(*hidden_states.shape[:2], -1, self.qk_head_dim)
        return query, latent

    def run_attention(self, inputs: tuple, sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
        """Use the HF score, probability and value projection order.

        Args:
            inputs: Query, latent KV bank and full or shared routes.
            sequence_layout: Query and key boundaries for packed or CP execution.
        """
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        if not self.skip_topk and sequence_layout is None and index.sequence_lengths is not None:
            sequence_layout = causal_prefix_plan(*index.sequence_lengths)
        kv = self.kv_b_proj(bank.squeeze(2)).view(*bank.shape[:2], -1, self.qk_head_dim + self.v_head_dim)
        key, value = kv.split((self.qk_head_dim, self.v_head_dim), dim=-1)
        scores = query.transpose(1, 2) @ key.permute(0, 2, 3, 1) * self.scaling
        valid = block_token_mask(indices, self.pool_size, 0, query.shape[1], sequence_layout)
        # An empty imported route must contribute zero without differentiating softmax(-inf).
        active = valid.any(-1)[:, None, :, None]
        scores = torch.where(active, scores.masked_fill(~valid[:, None], float("-inf")), 0.0)
        probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        output = ((probs * active) @ value.transpose(1, 2)).transpose(1, 2).contiguous()
        if not self.skip_topk and self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled():
            lse = scores.detach().float().logsumexp(-1).transpose(1, 2)
            loss = self.compute_indexer_loss(query, key, lse, index)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss)
        return output

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Project the already expanded value heads.

        Args:
            output: Attention output with per-head values.
        """
        return self.o_proj(output.flatten(-2))


_KL_CONTEXT = ContextVar("glm_kl_context", default=None)


class _RowGradient(torch.autograd.Function):
    """Weight the student gradients without changing the teacher or the fused KL kernel."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Keep the exact operand, including its projection dtype."""
        ctx.save_for_backward(scale)
        return tensor

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        """CP packs equal-length row prefixes along the token dimension."""
        (scale,) = ctx.saved_tensors
        rows = gradient.reshape(scale.numel(), -1)
        weighted = rows * scale[:, None]
        return weighted.to(gradient.dtype).reshape_as(gradient), None


class _GlmKLMixin:
    """Preserve each row's KL weight when Trainer combines microbatches by LM token count."""

    @wraps(CPKPoolSparseAttentionModule.forward)
    def forward(self, *args: Any, **kwargs: Any) -> tuple:
        """Pass row metadata through checkpoint recomputation without mutable layer state."""
        if not isinstance(kwargs.get("attention_mask"), tuple):
            return super().forward(*args, **kwargs)
        token = _KL_CONTEXT.set(kwargs.pop("attention_mask"))
        try:
            return super().forward(*args, **kwargs)
        finally:
            _KL_CONTEXT.reset(token)

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Scale only KL gradients. Main attention and discrete routing stay unchanged."""
        metadata = _KL_CONTEXT.get()
        if metadata is None:
            return super().compute_indexer_loss(query, key, lse, index)
        if len(metadata) == 2:
            offsets, counts = metadata
            if index.key.shape[1]:
                rank = getattr(getattr(self, "cp_context", None), "rank", 0)
                query_scale, key_scale = document_scales(offsets, counts, rank, index.query.shape[1], self.pool_size)
                index = replace(index, query=_RowGradient.apply(index.query, query_scale),
                                key=_RowGradient.apply(index.key, key_scale),
                                weights=_RowGradient.apply(index.weights, query_scale))
            return super().compute_indexer_loss(query, key, lse, index)
        mask, valid_count, row_counts = metadata
        cp_size = getattr(getattr(self, "cp_context", None), "size", 1)
        if mask is not None:
            indices = index.indices.masked_fill(~mask.reshape(*index.indices.shape[:2], 1), -1)
            index = replace(index, indices=indices)
        if row_counts is not None:
            # The kernel averages queries, whereas Trainer scales the microbatch by sum(row_counts).
            scale = row_counts.float() * row_counts.numel() / row_counts.sum().clamp_min(1)
            if mask is not None:
                scale = scale * (mask.size(1) * cp_size) / valid_count.clamp_min(1)
            index = replace(index, query=_RowGradient.apply(index.query, scale),
                            key=_RowGradient.apply(index.key, scale), weights=_RowGradient.apply(index.weights, scale))
        mean = super().compute_indexer_loss(query, key, lse, index)
        if mask is not None and row_counts is None:
            mean = mean * (mask.numel() * cp_size) / valid_count
        return mean


class GlmKPool(_GlmKLMixin, _TPKPoolSparseAttentionModule):
    """Absorbed attention with row-aware KL gradients."""


class GlmExpandedKPool(_ExpandedKVMixin, GlmKPool):
    """Expanded reference attention with optional teacher head reduction."""


class CPGlmKPool(_GlmKLMixin, CPKPoolSparseAttentionModule):
    """Align indexer gradients across equally sized query shards for GLM training."""

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Combine the backward multipliers of all CP shards for each row."""
        local_mean = super().compute_indexer_loss(query, key, lse, index)
        return differentiable_all_reduce(local_mean, "sum", self.cp_context.mesh.get_group()) / self.cp_context.size


class CPGlmExpandedKPool(_ExpandedKVMixin, CPGlmKPool):
    """Expanded reference attention with the standard CP query partition and KL scaling."""


@module_replacement
def glm_expanded_attention(
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, indexer_loss_coeff: float = 0.0,
) -> nn.Module:
    """Preserve the expanded layout when the planner binds CP members.

    Args:
        module: Source attention whose projections are reused.
        module_fqn: Path in the enclosing model.
        context: Logical parallel settings.
        mesh: Optional runtime mesh.
        indexer_loss_coeff: Auxiliary KL weight.
    """
    return build_family(glm_expanded_attention, module=module, module_fqn=module_fqn, context=context,
                        mesh=mesh, indexer_loss_coeff=indexer_loss_coeff)


register_module_family(ModuleFamily(
    name="glm_expanded_kpool", baseline=glm_expanded_attention,
    variants={"local": f"{__name__}.GlmExpandedKPool", "cp": f"{__name__}.CPGlmExpandedKPool"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))


@module_replacement
def glm_absorbed_attention(
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, indexer_loss_coeff: float = 0.0,
) -> nn.Module:
    """Preserve the absorbed layout when the planner binds CP members.

    Args:
        module: Source attention whose projections are reused.
        module_fqn: Path in the enclosing model.
        context: Logical parallel settings.
        mesh: Optional runtime mesh.
        indexer_loss_coeff: Auxiliary KL weight.
    """
    return build_family(glm_absorbed_attention, module=module, module_fqn=module_fqn, context=context,
                        mesh=mesh, indexer_loss_coeff=indexer_loss_coeff)


register_module_family(ModuleFamily(
    name="glm5_next_absorbed_kpool", baseline=glm_absorbed_attention,
    variants={"local": f"{__name__}.GlmKPool",
              "cp": f"{__name__}.CPGlmKPool"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))


def build_kpool_attention(module: nn.Module) -> nn.Module:
    """Select the same layout for the main decoder and MTP layers.

    Args:
        module: HF attention with initialized projections and indexer.
    """
    layout = getattr(module.config, "kpool_layout", "expanded")
    if layout not in ("expanded", "absorbed"):
        raise ValueError("kpool_layout must be expanded or absorbed")
    factory = glm_absorbed_attention if layout == "absorbed" else glm_expanded_attention
    return factory(module=module, indexer_loss_coeff=getattr(module.config, "indexer_loss_coeff", 0.0))
