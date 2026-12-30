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
"""GLM decoder with fused manifold-constrained hyper-connections."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextDecoderLayer, Glm5NextTextHyperConnection

from hyper_parallel.components.functional.mhc_pre import mhc_pre
from hyper_parallel.components.ops import mhc_post


class _Glm5NextHyperConnection(Glm5NextTextHyperConnection):
    """Share the HF coefficient owners and normalization settings across mHC kernels."""

    def __init__(self, source: Glm5NextTextHyperConnection) -> None:
        """Adopt initialized HF parameters without allocating a second copy."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.input_norm = source.input_norm
        self.fn, self.base, self.scale = source.fn, source.base, source.scale
        self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps = source.hc_mult, source.hc_sinkhorn_iters, source.hc_eps
        self.norm_eps = getattr(self.input_norm, "eps", None)
        if self.norm_eps is None:
            self.norm_eps = self.input_norm.variance_epsilon


class Glm5NextFusedHyperConnection(_Glm5NextHyperConnection):
    """Use Ascend C pre/Sinkhorn backward."""

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the HF order: post gates, residual matrix, collapsed input.

        Args:
            hidden_streams: Residual streams in batch, sequence, stream and hidden order.
        """
        collapsed, post, comb, _ = mhc_pre(
            hidden_streams.flatten(2), self.fn, self.scale, self.base, self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters, norm_eps=self.norm_eps,
            hc_eps=self.hc_eps, backend="cann")
        return post, comb, collapsed


class Glm5NextMegaHyperConnection(_Glm5NextHyperConnection):
    """Fuse the attention residual update with prediction of the FFN coefficients."""

    def __init__(self, source: Glm5NextTextHyperConnection) -> None:
        """Bind the source coefficients and check the fixed MegaMHC geometry."""
        super().__init__(source)
        if self.hc_mult != 4 or self.hc_sinkhorn_iters != 20:
            raise ValueError("GLM MegaMHC requires four streams and 20 Sinkhorn iterations")

    def forward(self, output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
                comb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Use the current FFN pre-mix, leaving the learned RMSNorm in the decoder."""
        # Load the optional training kernel only when the user selects MegaMHC.
        from hyper_multicore.modules.mega_mhc.function import hyper_mega_mhc  # pylint: disable=C0415

        # The shifted kernel also normalizes a previous mix. GLM uses the current mix below,
        # so give that unused branch a uniform input without adding a learned parameter.
        previous_pre = torch.full_like(post, 1.0 / self.hc_mult)
        updated, pre, next_post, next_comb, _ = hyper_mega_mhc(
            output, residual, previous_pre, post, comb, self.fn, self.scale, self.base,
            output.new_ones(output.size(-1)), hc_eps=self.hc_eps, norm_eps=self.norm_eps,
            num_iters=self.hc_sinkhorn_iters,
        )
        collapsed = (updated.float() * pre.unsqueeze(-1)).sum(dim=-2).to(updated.dtype)
        return updated, next_post, next_comb, collapsed


class Glm5NextFusedDecoderLayer(Glm5NextTextDecoderLayer):
    """Use the source decoder equations with fused mHC before and after each block."""

    def __init__(self, source: Glm5NextTextDecoderLayer, *, megakernel: bool = False) -> None:
        """Reuse source blocks and replace only the mHC execution boundary."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.block_type, self.hidden_size = source.block_type, source.hidden_size
        self.megakernel = megakernel
        for name, child in source.named_children():
            if megakernel and name == "ffn_hc":
                child = Glm5NextMegaHyperConnection(child)
            elif not megakernel and isinstance(child, Glm5NextTextHyperConnection):
                child = Glm5NextFusedHyperConnection(child)
            self.add_module(name, child)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None, cache: Any = None, use_cache: bool = False,
                position_embeddings: Any = None, prev_topk_indices: torch.Tensor | None = None,
                **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Keep the original recurrent/sparse branch and shared discrete route handoff.

        Args:
            hidden_states: Decoder residual streams.
            attention_mask: Optional attention mask.
            position_ids: Token positions.
            cache: HF cache argument, disabled in training.
            use_cache: Whether to request a cache.
            position_embeddings: Optional HF position features.
            prev_topk_indices: Shared routes from the previous layer.
            **kwargs: Extra HF decoder inputs.
        """
        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None
        if self.block_type == "linear_attention":
            hidden_states = self.self_attn(hidden_states=hidden_states, cache=cache,
                                           attention_mask=attention_mask, **kwargs)
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                cache=cache, use_cache=use_cache, position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices, **kwargs)
        streams = self.attn_hc.hc_mult
        if self.megakernel:
            residual, post, comb, hidden_states = self.ffn_hc(hidden_states, residual, post, comb)
        else:
            residual = mhc_post(hidden_states, residual.flatten(2), post, comb, streams).unflatten(
                -1, (streams, self.hidden_size))
            post, comb, hidden_states = self.ffn_hc(residual)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = mhc_post(hidden_states, residual.flatten(2), post, comb, streams).unflatten(
            -1, (streams, self.hidden_size))
        return hidden_states, topk_indices
