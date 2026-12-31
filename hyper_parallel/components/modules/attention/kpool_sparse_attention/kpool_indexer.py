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
"""Model-specific differentiable index projections and causal pooled routing."""
from __future__ import annotations

from typing import Any


import torch
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.module_family import get_family_construction_context
from hyper_parallel.components.quantization.functional.base_linear_func import _LinearFunction
from hyper_parallel.components.quantization.functional.linear_strategy_factory import build_linear_strategy
from hyper_parallel.components.csa_layout import CSATNDPlan

from hyper_parallel.components.ops import pooled_indexer, select_block_routes
from hyper_parallel.core.activation_memory.api import checkpoint_exclude_wrapper
from hyper_parallel.components.modules.common.pooled_teacher import PooledBlockTeacher

from ..compressed_sparse_attention2.document_layout import document_ranges, document_pool_indices


class KPoolGateProjection:
    """Apply the pooling gate while its raw parameter remains registered on the indexer."""

    def __init__(self, weight: torch.Tensor) -> None:
        parent, context = get_family_construction_context()
        resolver = getattr(context.get("low_precision"), "resolve_linear_scheme", None)
        path = ".".join(filter(None, (parent, "indexer.index_kpool_compress_gate")))
        self.scheme = resolver(path) if resolver else None
        self.strategy = None
        if self.scheme is not None:
            if context.get("pp"):
                raise NotImplementedError("Low-precision KPool gate does not support pipeline parallelism")
            self.strategy = build_linear_strategy(
                self.scheme, in_features=weight.shape[1], out_features=weight.shape[0],
            )

    def __call__(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Read the current parameter after the indexer's materialization hooks."""
        if self.strategy is None:
            return F.linear(hidden, weight)  # pylint: disable=not-callable
        return _LinearFunction.apply(hidden, weight, self.strategy)


class KPoolIndexer(nn.Module):
    """GLM-5.3 indexer: LayerNorm token K, gated pooling with APE, weighted heads."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None) -> None:
        """Construct an independent indexer or preserve HF parameter objects."""
        super().__init__()
        self._selection_region = None
        self.teacher = PooledBlockTeacher()
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        config = module.config if module is not None else config
        self.config = config
        self.pool_size, self.topk = config.index_kpool, config.index_topk
        self.n_heads, self.head_dim = config.index_n_heads, config.index_head_dim
        validate_budget(self.pool_size, self.topk)
        if config.qk_rope_head_dim != 0 or not config.index_kpool_always_select_tail:
            raise ValueError("this GLM KPool reference requires NoPE and always-select-tail")
        if module is None:
            self.wq_b = Linear.from_shape(
                config.q_lora_rank,
                self.n_heads * self.head_dim,
                bias=False,
                name='indexer.wq_b',
            )
            self.wk = Linear.from_shape(config.hidden_size, self.head_dim, bias=False, name="indexer.wk")
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
            self.weights_proj = Linear.from_shape(
                config.hidden_size,
                self.n_heads,
                bias=False,
                name='indexer.weights_proj',
            )
            self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.pool_size, self.head_dim))
            self.index_kpool_compress_gate = nn.Parameter(torch.zeros(self.head_dim, config.hidden_size))
        else:
            for name in ("wq_b", "wk", "k_norm", "weights_proj", "index_kpool_compress_ape",
                         "index_kpool_compress_gate"):
                setattr(self, name, getattr(module, name))
            self.train(module.training)

        self.gate_projection = KPoolGateProjection(self.index_kpool_compress_gate)
        if self.gate_projection.scheme is not None:
            self._hp_linear_rule = self.gate_projection.scheme

    def quantized_parameter_specs(self) -> tuple:
        """Prepare the raw gate without adding a checkpoint prefix."""
        strategy = self.gate_projection.strategy
        if strategy is None:
            return ()
        quantizer = getattr(strategy, "weight_quantizer", None) or strategy.quantizer
        return (("index_kpool_compress_gate", quantizer, "row"),)

    def enable_selection_exclude(self) -> None:
        """Cache discrete routes in each checkpoint invocation, preserving KL recomputation."""
        if self._selection_region is None:
            # This parameter-free callable caches IDs only, never the indexer projections.
            object.__setattr__(self, "_selection_region", checkpoint_exclude_wrapper(select_block_routes))

    def select_blocks(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Select normally, or reuse this checkpoint invocation's block IDs during replay."""
        select = select_block_routes if self._selection_region is None else self._selection_region
        return select(*args, **kwargs)

    def project(
        self, hidden_states: torch.Tensor, q_resid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detach backbone activations; retain gradients for all indexer parameters."""
        if hidden_states.ndim != 3 or q_resid.ndim != 3 or hidden_states.shape[:2] != q_resid.shape[:2]:
            raise ValueError("KPool hidden states and Q latent must have matching [B,S,...] dimensions")
        query, weights = self.project_query(hidden_states, q_resid)
        key, gates = self.project_key(hidden_states)
        return query, key, gates, weights

    def project_query(self, hidden_states: torch.Tensor, q_resid: torch.Tensor) -> tuple:
        """Compute query scores independently of indexer K and its pooling gates."""
        query = self.wq_b(q_resid.detach()).unflatten(-1, (self.n_heads, self.head_dim))
        weights = self.weights_proj(hidden_states.detach()).float() * self.n_heads ** -0.5
        return query, weights

    def project_key(self, hidden_states: torch.Tensor) -> tuple:
        """Prepare source-owned index keys and learned pooling gates."""
        hidden = hidden_states.detach()
        key = self.wk(hidden)
        key = self.k_norm(key).to(key.dtype)
        gates = self.gate_projection(hidden, self.index_kpool_compress_gate)
        return key, gates

    def pool(self, key: torch.Tensor, gates: torch.Tensor,
        sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
        """Pool one document's complete blocks, preserving HF's BF16 rounding."""
        if sequence_layout is None:
            blocks = torch.arange(key.shape[0] // self.pool_size * self.pool_size,
                                  device=key.device).reshape(-1, self.pool_size)
        else:
            blocks = document_pool_indices(sequence_layout.k_lengths, self.pool_size, key.device)
        grouped, gates = key[blocks], gates[blocks]
        probabilities = (gates.float() + self.index_kpool_compress_ape.float()).softmax(1).to(key.dtype)
        return (probabilities * grouped).sum(1).to(key.dtype)

    @torch.no_grad()
    def forward(
        self, hidden_states: torch.Tensor, q_resid: torch.Tensor, *,
        actual_seq_len: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Return document-local original-token routes [B,S,budget+p-1], no S*S mask."""
        query, key, gates, weights = self.project(hidden_states, q_resid)
        batch, length = hidden_states.shape[:2]
        result = torch.full((batch, length, self.topk + self.pool_size - 1), -1,
                            device=hidden_states.device, dtype=torch.int32)
        for b, start, end in document_ranges(batch, length, actual_seq_len):
            pooled = self.pool(key[b, start:end], gates[b, start:end])
            route = pooled_indexer(query[b, start:end], pooled, weights[b, start:end],
                                  pool_size=self.pool_size, topk=self.topk)
            result[b, start:end] = torch.where(route >= 0, route + start, route)
        return result


def export_token_routes(indices: torch.Tensor, pool_size: int,
    sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
    """Expose HF-compatible original-token routes, including each query's forced tail."""
    offsets = torch.arange(pool_size, device=indices.device)
    tokens = indices.unsqueeze(-1) * pool_size + offsets
    tokens = tokens.masked_fill(indices.unsqueeze(-1) < 0, -1).flatten(-2)
    rows = (torch.arange(indices.shape[1], device=indices.device) if sequence_layout is None
            else sequence_layout.query_positions(indices.device)) + 1
    tail = rows[:, None] // pool_size * pool_size + offsets[:-1]
    tail = torch.where(tail < rows[:, None], tail, -1)
    return torch.cat((tokens, tail[None].expand(indices.shape[0], -1, -1)), -1).to(torch.int32)


def import_block_routes(routes: torch.Tensor, pool_size: int, topk: int,
    sequence_layout: CSATNDPlan | None = None) -> torch.Tensor:
    """Recover complete blocks from a previous full layer; the tail is generated by attention."""
    starts = routes[..., :topk:pool_size]
    positions = (torch.arange(routes.shape[1], device=routes.device) if sequence_layout is None
                 else sequence_layout.query_positions(routes.device))
    complete = (positions + 1) // pool_size
    blocks = starts // pool_size
    valid = (starts >= 0) & (starts % pool_size == 0) & (blocks < complete[None, :, None])
    return torch.where(valid, blocks, -1).to(torch.int32).contiguous()


def validate_budget(pool_size: int, topk: int) -> None:
    """Require whole positive pools within the token budget."""
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (pool_size, topk)):
        raise ValueError("pool size and token budget must be positive integers")
    if topk % pool_size:
        raise ValueError("token budget must be divisible by pool size")
