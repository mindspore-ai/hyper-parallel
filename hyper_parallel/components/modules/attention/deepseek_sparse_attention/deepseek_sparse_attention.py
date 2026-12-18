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
"""DeepSeek sparse-attention implementations and shared projection mathematics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from functools import lru_cache
import math
from typing import Any

import torch
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.nn import functional as F

from hyper_parallel.components import ops
from hyper_parallel.components.checkpoint import ConcatenateWithSections
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.functional.dsa_indexer import dsa_indexer
from hyper_parallel.components.functional.dsa_kl_loss import dsa_kl_loss
from hyper_parallel.components.functional.dsa_sparse_attention import dsa_sparse_attention
from hyper_parallel.components.functional.npu_fusion_attention import resolve_packed_sequence_lengths
from hyper_parallel.components.functional.rotary_embedding import apply_rotary_pos_emb_bsnd
from hyper_parallel.components.ops import block_sparse_mla, pooled_attention_kl, select_block_routes
from hyper_parallel.components.ops.impl.pooled_indexer import PooledIndexerInputs
from hyper_parallel.core.activation_memory.api import checkpoint_exclude_wrapper
from hyper_parallel.distributed.context_parallel.batch_plan import CPBatchPlanConfig
from hyper_parallel.distributed.module_binding import ParallelBinding
from ..compressed_sparse_attention2.document_layout import document_pool_indices
from .index_share import IndexSharePlan, IndexShareRole, IndexShareState


def cumulative_length_tensors(query_ends: tuple[int, ...], key_ends: tuple[int, ...],
                              device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse immutable TND endpoints on their creating stream.

    Args:
        query_ends: Cumulative query endpoints without a leading zero.
        key_ends: Matching cumulative key endpoints without a leading zero.
        device: Consumer device; tensors are never copied back to CPU.
    """
    stream = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
    return _cumulative_length_tensors(query_ends, key_ends, device, stream)


@lru_cache(maxsize=128)
@torch.inference_mode(False)
def _cumulative_length_tensors(query_ends, key_ends, device, stream):
    """Keep lengths independent of activations and safe for checkpoint replay."""
    # The stream is part of the cache key so a hit cannot race another stream initializing these tensors.
    del stream
    return (torch.tensor(query_ends, device=device, dtype=torch.int32),
            torch.tensor(key_ends, device=device, dtype=torch.int32))


@dataclass(frozen=True)
class SparseAttentionSequenceMetadata:
    """Kernel endpoints and the consumed KV prefix for one invocation."""

    kv_prefix_length: int
    query_ends: torch.Tensor
    key_ends: torch.Tensor
    _: KW_ONLY = KW_ONLY
    host_lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    @property
    def sequence_lengths(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cumulative int32 Q/K endpoints for the existing CANN kernels."""
        return self.query_ends, self.key_ends

    @property
    def pool_lengths(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Convert host TND endpoints to per-document lengths without synchronizing the device."""
        return tuple(tuple(end - start for start, end in zip((0, *ends), ends)) for ends in self.host_lengths)

    @classmethod
    def build(
        cls, *, batch_size: int, local_seq_len: int, device: torch.device,
        actual_seq_len: torch.Tensor | Sequence[int] | None = None,
        kwargs: Mapping[str, Any] | None = None,
    ) -> SparseAttentionSequenceMetadata:
        """Resolve local cumulative endpoints through the shared packed parser.

        Args:
            batch_size: Number of batch-major rows.
            local_seq_len: Token count per row.
            device: Kernel metadata device.
            actual_seq_len: Cumulative packed endpoints without leading zero.
            kwargs: Supported packed aliases, including packed_seq_params.
        """
        total = batch_size * local_seq_len
        packed = dict(kwargs or {})
        if actual_seq_len is not None:
            packed["actual_seq_len"] = actual_seq_len
        queries, keys = resolve_packed_sequence_lengths(packed, total, total)
        if queries is None:
            queries = keys = [(row + 1) * local_seq_len for row in range(batch_size)]
        if len(queries) != len(keys):
            raise ValueError("Sparse attention requires the same number of packed Q and KV documents")
        return cls(
            local_seq_len,
            *cumulative_length_tensors(tuple(queries), tuple(keys), device),
            host_lengths=(tuple(queries), tuple(keys)),
        )


class _LatentProjection(nn.Linear):
    """Keep fused checkpoint weights while supporting query-only MTP projection."""

    def forward(self, input: torch.Tensor, *, query_size: int | None = None) -> torch.Tensor:
        """Project the full latent or only the leading Query rows.

        Args:
            input: Decoder activations before latent projection.
            query_size: Project only this many leading rows when reusing the KV bank.
        """
        if query_size is None:
            return super().forward(input)
        bias = None if self.bias is None else self.bias[:query_size]
        # Pylint cannot infer the native Torch linear binding.
        return F.linear(input, self.weight[:query_size], bias)  # pylint: disable=not-callable


def _apply_attention_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the configured RoPE convention to an attention query/key pair."""
    if position_embeddings is None:
        return query, key
    # The rotary backend imports torch_npu; defer it until positional math is requested.
    from hyper_parallel.components.functional import (  # pylint: disable=import-outside-toplevel
        apply_rotary_pos_emb, apply_rotary_pos_emb_interleave,
    )

    cos, sin = position_embeddings
    rotary_op = apply_rotary_pos_emb_interleave if interleaved else apply_rotary_pos_emb
    return rotary_op(query, key, cos, sin, unsqueeze_dim=2)


def _apply_index_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    rope_head_dim: int,
    index_head_dim: int,
    interleaved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to the rotary portion of an indexer query/key pair."""
    if position_embeddings is None:
        return query, key
    # The rotary backend is optional for construction and CPU metadata/projection tests.
    from hyper_parallel.components.functional import (  # pylint: disable=import-outside-toplevel
        apply_rotary_pos_emb, apply_rotary_pos_emb_interleave,
    )

    cos, sin = position_embeddings
    split_sizes = (rope_head_dim, index_head_dim - rope_head_dim)
    query_rot, query_pass = torch.split(query, split_sizes, dim=-1)
    key_rot, key_pass = torch.split(key, split_sizes, dim=-1)
    rotary_op = apply_rotary_pos_emb_interleave if interleaved else apply_rotary_pos_emb
    query_rot, key_rot = rotary_op(query_rot, key_rot, cos, sin, unsqueeze_dim=2)
    return torch.cat((query_rot, query_pass), dim=-1), torch.cat((key_rot, key_pass), dim=-1)


def _apply_index_query_rope(query: torch.Tensor, embeddings: tuple | None,
                            rotary_dim: int, interleaved: bool) -> torch.Tensor:
    """Rotate one Indexer operand with the same partial-RoPE arithmetic as a Q/K pair."""
    if embeddings is None:
        return query
    cos, sin = embeddings
    if cos.shape[-1] != rotary_dim:
        raise ValueError("Indexer RoPE frequency width must match the rotary head dimension")
    if interleaved:
        return ops.rope_interleaved_single(query, cos, sin, unsqueeze_dim=2)
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    return ops.rope(query, cos.unsqueeze(2), sin.unsqueeze(2))


def _absorb_query_projection(
    query: torch.Tensor,
    key_up_weight: torch.Tensor,
    *,
    num_heads: int,
    batch_size: int,
    seq_length: int,
    input_dim: int,
    output_dim: int,
) -> torch.Tensor:
    """Absorb the key up-projection weight into query states."""
    query = query.permute(2, 0, 1, 3).reshape(num_heads, batch_size * seq_length, input_dim)
    query = torch.bmm(query, key_up_weight).view(num_heads, batch_size, seq_length, output_dim)
    return query.permute(1, 2, 0, 3)


def _restore_attention_projection(
    output: torch.Tensor,
    value_up_weight: torch.Tensor,
    *,
    num_heads: int,
    batch_size: int,
    seq_length: int,
    kv_lora_rank: int,
    value_head_dim: int,
) -> torch.Tensor:
    """Apply the absorbed value up-projection and restore the hidden layout."""
    output = output[..., :kv_lora_rank]
    output = output.permute(2, 0, 1, 3).reshape(num_heads, batch_size * seq_length, kv_lora_rank)
    output = torch.bmm(output, value_up_weight)
    return output.view(num_heads, batch_size, seq_length, value_head_dim).permute(1, 2, 0, 3).reshape(
        batch_size, seq_length, -1
    )


def prepare_indexer_teacher(
    query: torch.Tensor, key: torch.Tensor,
    query_rope: torch.Tensor, key_rope: torch.Tensor,
    maximum: torch.Tensor, total: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Detach the supplied teacher tensors without changing their local layout.

    Args:
        query: Main-attention TND query.
        key: Dense per-head key or sparse shared latent key in TND.
        query_rope: TND query positional band.
        key_rope: TND key positional band.
        maximum: Dense N,T,1 or sparse 1,T,N softmax maximum.
        total: Corresponding softmax exponential sum.

    Returns:
        Detached Q, K, Q-rope, K-rope, maximum and sum for the existing KL kernel.
    """
    return tuple(tensor.detach() for tensor in (query, key, query_rope, key_rope, maximum, total))


@dataclass(frozen=True)
class SparseAttentionInputs:
    """Invocation-local operands and the resolved dense/sparse training stage."""

    index_states: tuple[torch.Tensor | None, ...]
    attention_states: tuple[torch.Tensor, ...]
    metadata: SparseAttentionSequenceMetadata
    use_dense: bool
    query_residual: torch.Tensor | None = None
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    selected: torch.Tensor | None = None


def _dense_flash_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sequence_lengths: tuple[torch.Tensor, torch.Tensor],
    *,
    need_stats: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run one TND FA and return dense-indexer statistics."""
    query_ends, key_ends = (lengths.tolist() if isinstance(lengths, torch.Tensor) else lengths
                            for lengths in sequence_lengths)
    q_flat, k_flat, v_flat = (tensor.flatten(0, 1) for tensor in (query, key, value))
    num_heads = q_flat.shape[1]
    causal_mask = torch.ones((2048, 2048), dtype=torch.bool, device=query.device).triu(diagonal=1)
    import torch_npu  # pylint: disable=import-outside-toplevel

    result = torch_npu.npu_fusion_attention(
        q_flat.contiguous(), k_flat.contiguous(), v_flat.contiguous(), num_heads, "TND",
        pse=None, padding_mask=None, atten_mask=causal_mask, scale=module.scaling,
        pre_tockens=getattr(module, "pre_tockens", 1048576),
        next_tockens=getattr(module, "next_tockens", 0), keep_prob=1.0, inner_precise=0,
        actual_seq_qlen=query_ends, actual_seq_kvlen=key_ends, sparse_mode=3,
    )
    output = result[0].reshape(*query.shape[:3], value.shape[-1])
    if not need_stats:
        return output, None, None

    # TND FA stores each packed segment as [head, token, 8], while exposing a
    # physical [token, head, 8] shape. Dense KL consumes [head, token, 1].
    statistics = []
    starts = [0, *query_ends[:-1]]
    for statistic in result[1:3]:
        rows = statistic.reshape(-1, statistic.shape[-1])
        segments = [
            rows[start * num_heads : end * num_heads].reshape(
                num_heads, end - start, statistic.shape[-1]
            )[..., :1]
            for start, end in zip(starts, query_ends)
        ]
        statistics.append(torch.cat(segments, dim=1).detach())
    return output, statistics[0], statistics[1]


def _deepseek_v32_dense_attention(
    module: nn.Module,
    index_states: tuple[torch.Tensor, ...],
    attention_states: tuple[torch.Tensor, ...],
    sequence_lengths: tuple[torch.Tensor, torch.Tensor],
    *, aux_loss_coefficient: float,
) -> torch.Tensor:
    """Run MLA FA and dense Indexer KL with the pre-resolved loss coefficient."""
    query, compressed_kv, query_rope, key_rope = attention_states
    projected_kv = module.kv_b_proj(compressed_kv.squeeze(2)).view(
        *compressed_kv.shape[:2], query.shape[2], module.qk_nope_head_dim + module.v_head_dim,
    )
    key, value = projected_kv.split((module.qk_nope_head_dim, module.v_head_dim), dim=-1)
    key_rope = key_rope.expand(-1, -1, query.shape[2], -1)
    compute_aux_loss = aux_loss_coefficient != 0.0
    output, maximum, total = _dense_flash_attention(
        module, torch.cat((query, query_rope), dim=-1), torch.cat((key, key_rope), dim=-1),
        value, sequence_lengths, need_stats=compute_aux_loss,
    )
    if compute_aux_loss:
        # Dense CANN operators are optional for sparse and Omni execution.
        from hyper_parallel.components.functional.dsa_dense import dsa_dense_indexer_kl_loss  # pylint: disable=C0415

        query_lengths, key_lengths = sequence_lengths
        index_query, index_key, weights = (tensor.flatten(0, 1) for tensor in index_states)
        indexer_stats = module.compute_student_lse(
            index_query, index_key, weights, query_lengths, key_lengths,
        )
        teacher_query, teacher_key, teacher_qrope, teacher_krope, maximum, total = module.prepare_teacher(
            query.flatten(0, 1), key.flatten(0, 1),
            query_rope.flatten(0, 1), key_rope.flatten(0, 1), maximum, total,
            dense=True,
        )
        loss = dsa_dense_indexer_kl_loss(
            index_query, index_key, weights, teacher_query, teacher_key,
            maximum, total, indexer_stats, scale=module.scaling,
            query_rope=teacher_qrope, key_rope=teacher_krope,
            query_lengths=query_lengths, key_lengths=key_lengths, loss_coefficient=aux_loss_coefficient,
        )
        output = aux_loss_auto_scale(output, loss)
    return output


class DeepseekSparseAttentionModule(nn.Module):
    """DeepSeek-V3.2 sparse attention with native configuration and source-module construction.

    It supports causal training and packed sequences. Packed boundaries must
    be supplied through ``actual_seq_len``. ``attention_mask`` is a compatibility
    argument whose values are not consumed; causal masking comes from DSA kernels
    and sequence metadata. Padding/custom masks, dropout, and KV cache are unsupported.
    """

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the model's existing TP group for teacher assembly."""
        mesh = binding.mesh_binding.mesh_context.device_mesh
        names = getattr(mesh, "mesh_dim_names", None)
        if self._tp_size > 1 or (isinstance(names, (list, tuple)) and "tp" in names):
            tp = binding.mesh_binding.axis_mesh("tp")
            bound_size = tp.size()
            if self._tp_size not in (1, bound_size):
                raise ValueError(
                    f"Sparse-attention TP size {self._tp_size} does not match bound mesh size {bound_size}"
                )
            self._tp_size = bound_size
            self._tp_group = tp.get_group() if bound_size > 1 else None

    def _gather_tp(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Concatenate one head shard across the borrowed TP group."""
        if self._tp_size == 1:
            return tensor
        if self._tp_group is None:
            raise RuntimeError("parallel DeepSeek sparse attention must be bound before forward")
        gathered = funcol.all_gather_tensor(tensor.contiguous(), dim, self._tp_group)
        return funcol.wait_tensor(gathered)

    def gather_teacher_heads(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        query_rope: torch.Tensor,
        key_rope: torch.Tensor,
        maximum: torch.Tensor,
        total: torch.Tensor,
        *,
        dense: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Assemble the global-head detached teacher expected by the fused KL op."""
        query = self._gather_tp(query, 1)
        query_rope = self._gather_tp(query_rope, 1)
        if dense:
            key = self._gather_tp(key, 1)
            key_rope = self._gather_tp(key_rope, 1)
        stats_dim = 0 if dense else 2
        maximum = self._gather_tp(maximum, stats_dim)
        total = self._gather_tp(total, stats_dim)
        return query, key, query_rope, key_rope, maximum, total

    def prepare_teacher(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        query_rope: torch.Tensor,
        key_rope: torch.Tensor,
        maximum: torch.Tensor,
        total: torch.Tensor,
        *,
        dense: bool,
    ) -> tuple[torch.Tensor, ...]:
        """Prepare full-head detached operands for the indexer KL."""
        teacher = prepare_indexer_teacher(query, key, query_rope, key_rope, maximum, total)
        return self.gather_teacher_heads(*teacher, dense=dense)

    def _align_tokens(self, tensor: torch.Tensor, dim: int, tokens: int) -> torch.Tensor:
        """Gather sequence-sharded metadata when attention inputs are TP-gathered."""
        local = tensor.shape[dim]
        if local == tokens:
            return tensor
        if local * self._tp_size != tokens:
            raise ValueError("Position length must match local or TP-gathered tokens")
        return self._gather_tp(tensor, dim % tensor.ndim)

    def prepare_positions(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Align position tables with the tokens consumed by attention."""
        if position_embeddings is None:
            return None
        cosine, sine = position_embeddings
        return tuple(self._align_tokens(table, -2, hidden_states.shape[1]) for table in (cosine, sine))

    def prepare_position_ids(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Align optional position IDs with TP-gathered attention tokens."""
        if position_ids is None:
            return None
        if position_ids.ndim != 2:
            raise ValueError("position_ids must have BS layout")
        return self._align_tokens(position_ids, -1, hidden_states.shape[1])

    def _initialize_dimensions(self, module: nn.Module | None) -> None:
        """Read main-attention and indexer dimensions from a source or config."""
        config = self.config
        indexer = getattr(module, "indexer", None)
        self.layer_idx = getattr(
            module, "layer_idx", getattr(module, "layer_number", getattr(config, "layer_idx", None)),
        )
        self.num_heads = getattr(module, "num_heads", config.num_attention_heads)
        self.q_lora_rank = getattr(module, "q_lora_rank", config.q_lora_rank)
        self.kv_lora_rank = getattr(module, "kv_lora_rank", config.kv_lora_rank)
        self.qk_rope_head_dim = getattr(module, "qk_rope_head_dim", config.qk_rope_head_dim)
        self.qk_nope_head_dim = getattr(module, "qk_nope_head_dim", config.qk_nope_head_dim)
        self.v_head_dim = getattr(module, "v_head_dim", config.v_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if self.q_lora_rank is None:
            raise ValueError("DeepseekSparseAttention requires the Q-LoRA projection path")
        self.index_head_dim = getattr(indexer, "head_dim", config.index_head_dim)
        self.num_index_heads = getattr(
            indexer,
            "n_heads",
            getattr(config, "index_n_heads", getattr(config, "index_num_attention_heads", None)),
        )
        if self.num_index_heads is None:
            raise ValueError("DeepseekSparseAttention requires the number of indexer heads")
        self.index_topk = getattr(indexer, "index_topk", config.index_topk)

    def _initialize_options(self, module: nn.Module | None) -> None:
        """Read sparse attention options while preserving source scaling and RoPE conventions."""
        config = self.config
        self.scaling = getattr(module, "scaling", None)
        if self.scaling is None:
            self.scaling = self._config_scaling(config)
        attention_dropout = getattr(module, "attention_dropout", getattr(config, "attention_dropout", 0.0))
        if isinstance(attention_dropout, nn.Dropout):
            attention_dropout = attention_dropout.p
        if attention_dropout != 0.0:
            raise ValueError(
                "DeepseekSparseAttention requires attention_dropout=0 because "
                "the sparse-attention operator does not apply dropout"
            )
        source_rotary_interleaved = getattr(module, "rotary_interleaved", getattr(config, "rotary_interleaved", None))
        if source_rotary_interleaved is None:
            source_rotary_interleaved = getattr(config, "rope_interleave", None)
        if source_rotary_interleaved is None:
            source_rotary_interleaved = getattr(config, "rope_interleaved", None)
        self.rotary_interleaved = bool(True if source_rotary_interleaved is None else source_rotary_interleaved)
        self.index_rotary_interleaved = bool(
            getattr(
                getattr(module, "indexer", None), "rotary_interleaved",
                getattr(config, "index_rope_interleaved", False),
            )
        )
        self.dsa_loss_coeff = getattr(config, "dsa_loss_coeff", getattr(module, "indexer_loss_coeff", 0.0))
        self.freeze_dsa = bool(getattr(config, "freeze_DSA", getattr(config, "freeze_dsa", False)))
        self.dsa_dense_warm_up = bool(
            getattr(module, "dsa_dense_warm_up", getattr(config, "dsa_dense_warm_up", False))
        )
        if getattr(module, "param_sink_number", getattr(config, "param_sink_number", 0)) > 0:
            raise ValueError("DeepseekSparseAttention does not support the parameter-sink path")

    def _config_scaling(self, config: Any) -> float:
        """Apply the source-compatible YaRN factor for native construction."""
        scaling = self.qk_head_dim**-0.5
        rope = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default" and rope.get("mscale_all_dim", 0):
            factor = rope["factor"]
            mscale = 1.0 if factor <= 1 else 1.0 + 0.1 * rope["mscale_all_dim"] * math.log(factor)
            scaling *= mscale * mscale
        return getattr(config, "scaling", scaling)

    def _initialize_config_layers(self, config: Any) -> None:
        """Allocate the native parameter tree without constructing a Transformers model."""
        dtype = getattr(config, "dtype", None)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.removeprefix("torch."))
        factory_kwargs = {"device": getattr(config, "device", None), "dtype": dtype}
        bias = getattr(config, "attention_bias", False)
        self._q_latent_output_size = self.q_lora_rank
        self._kv_latent_output_size = self.kv_lora_rank + self.qk_rope_head_dim
        self.linear_qkv = self._new_latent_projection(
            config.hidden_size, self._q_latent_output_size + self._kv_latent_output_size,
            bias=bias, **factory_kwargs,
        )
        eps = getattr(config, "rms_norm_eps", 1e-6)
        self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=eps, **factory_kwargs)
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=eps, **factory_kwargs)
        self.q_b_proj = nn.Linear(
            self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False, **factory_kwargs,
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False, **factory_kwargs,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, config.hidden_size, bias=bias, **factory_kwargs,
        )
        self.indexer = None
        if not self._share_plan.initial.owns_indexer:
            return
        self.indexer = nn.Module()
        self.indexer.n_heads, self.indexer.head_dim = self.num_index_heads, self.index_head_dim
        self.indexer.index_topk = self.index_topk
        self.indexer.wq_b = nn.Linear(
            self.q_lora_rank, self.num_index_heads * self.index_head_dim, bias=False, **factory_kwargs,
        )
        self.indexer.wk = nn.Linear(config.hidden_size, self.index_head_dim, bias=False, **factory_kwargs)
        self.indexer.k_norm = nn.LayerNorm(self.index_head_dim, eps=1e-6, **factory_kwargs)
        self.indexer.weights_proj = nn.Linear(config.hidden_size, self.num_index_heads, bias=False, **factory_kwargs)
        if self.index_kpool is not None:
            self.indexer.index_kpool_compress_gate = nn.Parameter(
                torch.ones(self.index_head_dim, config.hidden_size, **factory_kwargs)
            )
            self.indexer.index_kpool_compress_ape = nn.Parameter(
                torch.zeros(self.index_kpool, self.index_head_dim, **factory_kwargs)
            )

    def _initialize_source_layers(self, module: nn.Module) -> None:
        """Fuse loaded down-projection values and retain the remaining Parameters."""
        q_a, kv_a = module.q_a_proj, module.kv_a_proj_with_mqa
        self._q_latent_output_size, self._kv_latent_output_size = q_a.out_features, kv_a.out_features
        can_fuse = (
            q_a.in_features == kv_a.in_features
            and q_a.weight.requires_grad == kv_a.weight.requires_grad
            and q_a.weight.device == kv_a.weight.device
            and q_a.weight.dtype == kv_a.weight.dtype
            and (q_a.bias is None) == (kv_a.bias is None)
            and (q_a.bias is None or q_a.bias.requires_grad == kv_a.bias.requires_grad)
        )
        if not can_fuse:
            raise ValueError("Q and KV latent projections cannot be represented by one fused projection")
        self.linear_qkv = self._new_latent_projection(
            q_a.in_features, q_a.out_features + kv_a.out_features, bias=q_a.bias is not None,
            device=q_a.weight.device, dtype=q_a.weight.dtype,
        )
        self.linear_qkv.weight.requires_grad_(q_a.weight.requires_grad)
        if self.linear_qkv.bias is not None:
            self.linear_qkv.bias.requires_grad_(q_a.bias.requires_grad)
        if not q_a.weight.is_meta:
            with torch.no_grad():
                self.linear_qkv.weight.copy_(torch.cat((q_a.weight, kv_a.weight), dim=0))
                if self.linear_qkv.bias is not None:
                    self.linear_qkv.bias.copy_(torch.cat((q_a.bias, kv_a.bias), dim=0))
        self.linear_qkv._is_hf_initialized = True  # pylint: disable=protected-access
        for name in ("q_a_layernorm", "kv_a_layernorm", "q_b_proj"):
            setattr(self, name, getattr(module, name))
        if module.kv_b_proj.bias is not None:
            raise ValueError("Absorbed KV projection requires a bias-free Linear")
        self.kv_b_proj = module.kv_b_proj
        self.o_proj = module.o_proj
        self.indexer = module.indexer if self._share_plan.initial.owns_indexer else None
        self._validate_pool_parameters()

    def _validate_pool_parameters(self) -> None:
        """Check converted Full layers before checkpoint transforms and sharding."""
        if self.index_kpool is None or not self._share_plan.initial.owns_indexer:
            return
        for name, shape in (
            ("index_kpool_compress_gate", (self.index_head_dim, self.config.hidden_size)),
            ("index_kpool_compress_ape", (self.index_kpool, self.index_head_dim)),
        ):
            if getattr(getattr(self.indexer, name, None), "shape", None) != shape:
                raise ValueError(f"DSA KPool source requires indexer.{name} with shape {shape}")

    def _new_latent_projection(self, in_features: int, out_features: int, **kwargs: Any) -> nn.Linear:
        """Give MTP consumers a query-only path with the same parameter layout."""
        projection = _LatentProjection if any(role.share_kv for role in self._share_plan.steps) else nn.Linear
        return projection(in_features, out_features, **kwargs)

    def _reuse_local_member(self, module: DeepseekSparseAttentionModule) -> None:
        """Promote a loaded unbound member without re-fusing or reinitializing values."""
        if getattr(module, "_hp_parallel_binding", None) is not None:
            raise ValueError("DeepSeek-V3.2 promotion must precede parallel binding and FSDP")
        fields = (
            "config", "layer_idx", "num_heads", "q_lora_rank", "kv_lora_rank",
            "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "qk_head_dim", "index_head_dim",
            "num_index_heads", "index_topk", "scaling", "rotary_interleaved", "index_rotary_interleaved",
            "dsa_loss_coeff", "aux_loss_coefficient", "freeze_dsa", "dsa_dense_warm_up",
            "_index_share_leader", "_share_plan", "index_kpool",
            "_q_latent_output_size", "_kv_latent_output_size", "_tp_size", "_tp_group",
        )
        for name in fields:
            setattr(self, name, getattr(module, name))
        for name in ("linear_qkv", "q_a_layernorm", "kv_a_layernorm", "q_b_proj", "kv_b_proj", "o_proj"):
            setattr(self, name, getattr(module, name))
        self.indexer = module.indexer

    def _configure_indexer(self) -> None:
        """Resolve this layer's Indexer role and KL coefficient before allocating parameters."""
        self.index_kpool = getattr(self.config, "index_kpool", None)
        if self.index_kpool is not None:
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (self.index_kpool, self.index_topk)):
                raise ValueError("DSA index_kpool and index_topk must be positive integers")
            if self.index_topk % self.index_kpool:
                raise ValueError("DSA index_topk must be divisible by index_kpool")
            if not getattr(self.config, "index_kpool_always_select_tail", True):
                raise ValueError("DSA KPool requires index_kpool_always_select_tail")
            if self.qk_rope_head_dim > self.index_head_dim:
                raise ValueError("KPool Indexer head must fit the configured rotary dimensions")
            if self.use_dense_attention():
                raise ValueError("KPool supports only sparse attention")
        self._share_plan = IndexSharePlan.build(self.config, self.layer_idx)
        self._index_share_leader = self._share_plan.initial.leader
        self.aux_loss_coefficient = self._share_plan.initial.coefficient(self.dsa_loss_coeff)

    def _initialize_layers(self, config: Any, module: nn.Module | None, layer_idx: int | None) -> None:
        """Initialize a native layer or adopt its Transformer source parameters."""
        self.config = config if module is None else module.config
        if module is not None and getattr(self.config, "model_type", None) == "glm_moe_dsa":
            raise TypeError("DeepSeek-V3.2 sparse attention does not support GLM's three-value output contract")
        self._initialize_dimensions(module)
        if module is None and layer_idx is not None:
            self.layer_idx = layer_idx
        self._initialize_options(module)
        self._configure_indexer()
        if module is None:
            self._initialize_config_layers(config)
        else:
            self._initialize_source_layers(module)

    def __init__(
        self, *, config: Any = None, module: nn.Module | None = None,
        layer_idx: int | None = None,
        module_fqn: str = "", context: Mapping[str, Any] | None = None,
        kv_cp_size: int = 1, kv_cp_strategy: str = "allgather",
        cp_comm_overlap: bool = False, dense_warmup: bool | None = None,
        main_kv_comm: str = "all_gather", index_k_comm: str = "all_gather",
        indexer_load_balance: str = "none", indexer_balance_block_size: int | None = None,
        indexer_zigzag_min_length: int | None = None, exclude_indexer_recompute: bool = False,
    ) -> None:
        """Construct native sparse attention parameters, convert a source, or promote a local member.

        Args:
            config: Native dimensions/options, exclusive with module; optional dtype/device
                select parameter placement. Otherwise the active Torch defaults apply.
            module: Source attention or an unbound concrete family member.
            layer_idx: Zero-based global layer index for direct construction; defaults to config.layer_idx if omitted.
                Conversion and promotion retain the source module's layer index.
            module_fqn: Source path supplied by replacement.
            context: Logical construction context, without execution resources.
            kv_cp_size: KV domain size retained for deferred family promotion.
            kv_cp_strategy: KV transport, currently allgather.
            cp_comm_overlap: Submit key-bank gathers asynchronously when enabled.
            dense_warmup: None follows the mutable training stage; bool pins it.
            main_kv_comm: all_gather or document-prefix all_to_all_v for main banks.
            index_k_comm: Independent all_gather or all_to_all_v for Index K.
            indexer_load_balance: Sparse selection allocation: none, zigzag, greedy or hybrid.
            indexer_balance_block_size: Greedy/hybrid block length, default 2048.
            indexer_zigzag_min_length: Hybrid long-document threshold.
            exclude_indexer_recompute: Reuse sparse TopK IDs or dense student statistics during HP checkpoint replay.
        """
        super().__init__()
        del module_fqn
        if (config is None) == (module is None):
            raise ValueError("DeepSeek-V3.2 sparse attention requires exactly one of config or module")
        if not isinstance(kv_cp_size, int) or isinstance(kv_cp_size, bool) or kv_cp_size < 1:
            raise ValueError("kv_cp_size must be a positive integer")
        if kv_cp_strategy != "allgather":
            raise ValueError("DeepSeek sparse attention supports only kv_cp_strategy='allgather'")
        self._config_initialization = module is None or getattr(module, "_config_initialization", False)
        self._tp_size = (context or {}).get("tp_size", 1)
        self._tp_group = None
        self.kv_cp_size, self.kv_cp_strategy = kv_cp_size, kv_cp_strategy
        self.cp_comm_overlap = cp_comm_overlap
        if not isinstance(exclude_indexer_recompute, bool):
            raise ValueError("exclude_indexer_recompute must be a bool")
        self.exclude_indexer_recompute = exclude_indexer_recompute
        if exclude_indexer_recompute:
            self._enable_indexer_exclusion()
        self._dense_warmup_override = dense_warmup
        plan_config = CPBatchPlanConfig(
            kv_cp_size, 0, ratios=(1,), windows=(), mode=indexer_load_balance,
            block_size=indexer_balance_block_size, zigzag_min_length=indexer_zigzag_min_length,
            main_kv_comm=main_kv_comm, index_k_comm=index_k_comm,
        )
        self.main_kv_comm, self.index_k_comm = main_kv_comm, index_k_comm
        self.indexer_load_balance = indexer_load_balance
        self.indexer_balance_block_size = plan_config.block_size
        self.indexer_zigzag_min_length = indexer_zigzag_min_length
        if isinstance(module, DeepseekSparseAttentionModule):
            self._reuse_local_member(module)
        else:
            self._initialize_layers(config, module, layer_idx)
        if module is not None:
            self.train(module.training)

    def reset_parameters(self) -> None:
        """Initialize native/meta parameters without resetting converted source weights."""
        if not self._config_initialization:
            return
        for child in (
            self.linear_qkv, self.q_a_layernorm, self.kv_a_layernorm, self.q_b_proj,
            self.kv_b_proj, self.o_proj,
        ):
            child.reset_parameters()
        if self.indexer is not None:
            for child in self.indexer.children():
                child.reset_parameters()
            if self.index_kpool is not None:
                nn.init.ones_(self.indexer.index_kpool_compress_gate)
                nn.init.zeros_(self.indexer.index_kpool_compress_ape)

    def make_transforms(self) -> list[WeightConverter]:
        """Describe reversible source-checkpoint to high-performance conversion."""
        if self._config_initialization:
            return []
        transforms: list[WeightConverter] = [
            WeightConverter(
                source_patterns=[
                    "q_a_proj.weight",
                    "kv_a_proj_with_mqa.weight",
                ],
                target_patterns="linear_qkv.weight",
                operations=[
                    ConcatenateWithSections(
                        sections=(
                            self._q_latent_output_size,
                            self._kv_latent_output_size,
                        ),
                        dim=0,
                    )
                ],
            ),
        ]
        if self.linear_qkv.bias is not None:
            transforms.insert(
                1,
                WeightConverter(
                    source_patterns=["q_a_proj.bias", "kv_a_proj_with_mqa.bias"],
                    target_patterns="linear_qkv.bias",
                    operations=[
                        ConcatenateWithSections(
                            sections=(
                                self._q_latent_output_size,
                                self._kv_latent_output_size,
                            ),
                            dim=0,
                        )
                    ],
                ),
            )
        return transforms

    @staticmethod
    def _invalid_position_ids(
        position_ids: torch.Tensor | None,
        batch_size: int,
        seq_length: int,
    ) -> bool:
        """Return whether position IDs violate the supported dense layout."""
        if position_ids is None:
            return False
        if position_ids.ndim != 2:
            return True
        return position_ids.shape[0] not in (1, batch_size) or position_ids.shape[1] != seq_length

    def _validate_forward_inputs(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None,
        position_ids: torch.Tensor | None,
        kwargs: dict[str, Any],
    ) -> None:
        """Validate inputs supported by the DeepSeek sparse-attention path."""
        del attention_mask
        if hidden_states.ndim != 3:
            raise ValueError("DeepSeek-V3.2 hidden_states must have shape [batch, sequence, hidden]")
        batch_size, seq_length = hidden_states.shape[:-1]
        if past_key_values is not None:
            raise NotImplementedError("DeepseekSparseAttention does not support KV cache")
        if DeepseekSparseAttentionModule._invalid_position_ids(position_ids, batch_size, seq_length):
            raise ValueError("position_ids must have shape [1 or batch_size, sequence_length]")
        if kwargs.pop("output_attentions", False):
            raise NotImplementedError("DeepseekSparseAttention does not expose attention weights")

    def _project_attention_states(
        self, hidden_states: torch.Tensor, *, use_dense: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Project local states inside the attention/block FSDP boundary."""
        batch_size, seq_length = hidden_states.shape[:-1]
        q_latent, latent_kv, key_rope = torch.split(
            self.linear_qkv(hidden_states),
            (self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim), dim=-1,
        )
        # Pooled CP can overlap the remaining Q absorption with the joint bank gather.
        q_resid, query, query_rope = self._project_query(q_latent, absorb=not use_dense and self.index_kpool is None)
        latent_kv = self.kv_a_layernorm(latent_kv).view(batch_size, seq_length, 1, self.kv_lora_rank)
        key_rope = key_rope.view(batch_size, seq_length, 1, self.qk_rope_head_dim)
        return q_resid, (query, latent_kv, query_rope, key_rope)

    def _project_query(
        self, q_latent: torch.Tensor, *, absorb: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project the local query and absorb the per-layer key up-projection."""
        batch_size, seq_length = q_latent.shape[:-1]
        q_resid = self.q_a_layernorm(q_latent)
        projected = self.q_b_proj(q_resid)
        heads = projected.shape[-1] // self.qk_head_dim
        query, query_rope = projected.view(
            batch_size, seq_length, heads, self.qk_head_dim,
        ).split((self.qk_nope_head_dim, self.qk_rope_head_dim), dim=-1)
        return q_resid, self._absorb_query(query) if absorb else query, query_rope

    def _absorb_query(self, query: torch.Tensor) -> torch.Tensor:
        """Fold this TP shard's key up-projection into the main query."""
        batch_size, seq_length, heads = query.shape[:3]
        weight = self.kv_b_proj.weight.view(
            heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank,
        )
        return _absorb_query_projection(
            query, weight[:, :self.qk_nope_head_dim], num_heads=heads,
            batch_size=batch_size, seq_length=seq_length,
            input_dim=self.qk_nope_head_dim, output_dim=self.kv_lora_rank,
        )

    def _project_index_states(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        *, defer_query: bool = False,
    ) -> tuple[torch.Tensor | None, ...]:
        """Build Indexer operands, optionally retaining owner Q for the CP return window."""
        batch_size, seq_length = hidden_states.shape[:-1]
        index_query = None
        if not defer_query:
            index_query = self.indexer.wq_b(q_resid.detach()).view(
                batch_size, seq_length, self.num_index_heads, self.index_head_dim
            )
        index_key = self.indexer.k_norm(self.indexer.wk(hidden_states.detach())).unsqueeze(2)
        merge_weight = self.indexer.weights_proj(hidden_states.detach())
        if defer_query:
            index_key = _apply_index_query_rope(
                index_key, position_embeddings, self.qk_rope_head_dim, self.index_rotary_interleaved,
            )
        else:
            index_query, index_key = _apply_index_rope(
                index_query,
                index_key,
                position_embeddings,
                rope_head_dim=self.qk_rope_head_dim,
                index_head_dim=self.index_head_dim,
                interleaved=self.index_rotary_interleaved,
            )
        if self.index_kpool is not None:
            # The pooled operator applies the head-dimension scale to each score.
            weights = merge_weight.float() * self.num_index_heads**-0.5
            gates = F.linear(  # pylint: disable=not-callable
                hidden_states.detach(), self.indexer.index_kpool_compress_gate,
            )
            return index_query, index_key.squeeze(2).to(gates.dtype), weights, gates
        # Avoid intermediate low-precision rounding at the TopK boundary.
        weight_scale = (self.num_index_heads * self.index_head_dim)**-0.5
        merge_weight = (merge_weight.float() * weight_scale).to(merge_weight.dtype)
        return index_query, index_key, merge_weight

    def _pool_index_keys(self, keys: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        """Reduce complete document-local blocks, rounding probabilities before the weighted sum."""
        keys = keys.reshape(-1, self.index_kpool, self.index_head_dim)
        logits = gates.reshape_as(keys).float() + self.indexer.index_kpool_compress_ape.float()
        return (logits.softmax(1).to(keys.dtype) * keys).sum(1)

    def _apply_auxiliary_loss(
        self,
        attn_output: torch.Tensor,
        index_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        attention_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        topk_indices: torch.Tensor,
        softmax_stats: tuple[torch.Tensor, torch.Tensor],
        actual_q_len: torch.Tensor,
        actual_kv_len: torch.Tensor,
        *, aux_loss_coefficient: float,
    ) -> torch.Tensor:
        """Attach Indexer KL when the caller resolved a nonzero coefficient."""
        if not aux_loss_coefficient:
            return attn_output
        query_tnd, key_tnd, q_rot_tnd, k_rot_tnd = (
            tensor.reshape(-1, tensor.shape[2], tensor.shape[3])
            for tensor in attention_states
        )
        query_tnd, key_tnd, q_rot_tnd, k_rot_tnd, maximum, total = self.prepare_teacher(
            query_tnd, key_tnd, q_rot_tnd, k_rot_tnd, *softmax_stats,
            dense=False,
        )
        aux_loss = dsa_kl_loss(
            *index_states, query_tnd, key_tnd,
            topk_indices, maximum, total, q_rot_tnd, k_rot_tnd,
            actual_q_len, actual_kv_len, self.scaling, aux_loss_coefficient,
            backend="cann",
        )
        return aux_loss_auto_scale(attn_output, aux_loss)

    def use_dense_attention(self) -> bool:
        """Read the current training stage unless an explicit override pins it."""
        return self.dsa_dense_warm_up if self._dense_warmup_override is None else self._dense_warmup_override

    def preflight_attention(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None,
        past_key_values: Any | None, position_ids: torch.Tensor | None,
        actual_seq_len: torch.Tensor | Sequence[int] | None,
        kwargs: dict[str, Any], *, use_dense: bool,
    ) -> SparseAttentionSequenceMetadata:
        """Validate local inputs and construct packed geometry before projection.

        Args:
            hidden_states: Local decoder activations.
            attention_mask: Optional model mask, with visibility defined by document lengths.
            past_key_values: Unsupported inference cache.
            position_ids: Optional positions aligned to the local tokens.
            actual_seq_len: Cumulative packed document ends.
            kwargs: Additional packed metadata.
            use_dense: Whether the invocation is in dense warm-up.
        """
        del use_dense
        self._validate_forward_inputs(hidden_states, attention_mask, past_key_values, position_ids, kwargs)
        metadata = SparseAttentionSequenceMetadata.build(
            batch_size=hidden_states.shape[0], local_seq_len=hidden_states.shape[1],
            device=hidden_states.device, actual_seq_len=actual_seq_len, kwargs=kwargs,
        )
        if self.index_kpool is not None and metadata.host_lengths[0] != metadata.host_lengths[1]:
            raise ValueError("DSA KPool requires matching packed Q and KV document boundaries")
        return metadata

    def _project_local_inputs(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        *, use_dense: bool, defer_index_query: bool = False, project_index: bool = True,
    ) -> tuple:
        """Retain qr for optional selection transport without re-running its projection."""
        q_resid, states = self._project_attention_states(hidden_states, use_dense=use_dense)
        query, latent_kv, query_rope, key_rope = states
        query_rope, key_rope = _apply_attention_rope(
            query_rope, key_rope, position_embeddings, interleaved=self.rotary_interleaved,
        )
        index_states = self._project_index_states(
            hidden_states, q_resid, position_embeddings, defer_query=defer_index_query,
        ) if project_index and self.indexer is not None else ()
        return q_resid, index_states, (query, latent_kv, query_rope, key_rope)

    def prepare_attention(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        *, use_dense: bool,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Run projections and both independent RoPE conventions on local tokens.

        Args:
            hidden_states: Local hidden states in batch-sequence-hidden layout.
            position_embeddings: Cosine/sine tensors for local original-position RoPE.
            use_dense: Whether this invocation uses dense warm-up instead of sparse attention.
        """
        _, index_states, states = self._project_local_inputs(hidden_states, position_embeddings, use_dense=use_dense)
        return index_states, states

    def prepare_attention_inputs(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        metadata: SparseAttentionSequenceMetadata, *, use_dense: bool,
    ) -> SparseAttentionInputs:
        """Prepare invocation-owned operands, including qr for no-grad selection.

        Args:
            hidden_states: Local hidden states in batch-sequence-hidden layout.
            position_embeddings: Cosine/sine tensors for local original-position RoPE.
            metadata: Prepared document and communication metadata for this invocation.
            use_dense: Whether this invocation uses dense warm-up instead of sparse attention.
        """
        qr, index_states, states = self._project_local_inputs(hidden_states, position_embeddings, use_dense=use_dense)
        return SparseAttentionInputs(index_states, states, metadata, use_dense, qr, position_embeddings)

    @torch.no_grad()
    def project_worker_index_query(
        self, query_residual: torch.Tensor, embeddings: tuple | None, owner_rows: int,
    ) -> torch.Tensor:
        """Keep the owner's GEMM row shape and rotary convention at the TopK boundary.

        Args:
            query_residual: Received detached low-rank Q rows in worker task order.
            embeddings: Matching original-position cosine/sine rows, or None.
            owner_rows: Original local Q length used by the owner's BF16 projection.
        """
        if query_residual.shape[1] != owner_rows:
            raise ValueError("Indexer worker must receive exactly the owner's local query count")
        query = self.indexer.wq_b(query_residual).view(1, owner_rows, self.num_index_heads, self.index_head_dim)
        return _apply_index_query_rope(query, embeddings, self.qk_rope_head_dim, self.index_rotary_interleaved)

    def exchange_attention(self, inputs: SparseAttentionInputs) -> SparseAttentionInputs:
        """Complete local routing operands before the common Full/Shared selection stage.

        Args:
            inputs: Projected queries and keys in batch-major layout.
        """
        if self.index_kpool is None:
            return inputs
        query, latent_kv, query_rope, key_rope = inputs.attention_states
        attention = (self._absorb_query(query), latent_kv, query_rope, key_rope)
        index = ()
        if inputs.index_states:
            iq, ik, weights, gates = inputs.index_states
            rows = document_pool_indices(inputs.metadata.pool_lengths[1], self.index_kpool, ik.device)
            pooled = self._pool_index_keys(ik.flatten(0, 1)[rows], gates.flatten(0, 1)[rows])
            index = (iq.flatten(0, 1)[None], pooled[None], weights.flatten(0, 1)[None])
        return SparseAttentionInputs(index, attention, inputs.metadata, inputs.use_dense)

    def _enable_indexer_exclusion(self) -> None:
        """Keep only detached results within each HyperParallel checkpoint invocation."""
        # Exclusion wrappers are stateless callables outside the model's module tree.
        object.__setattr__(self, "_owner_topk", checkpoint_exclude_wrapper(self._owner_topk))
        object.__setattr__(self, "compute_student_lse", checkpoint_exclude_wrapper(self.compute_student_lse))

    @torch.no_grad()
    def _owner_topk(self, query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
                    metadata: SparseAttentionSequenceMetadata, topk: int) -> torch.Tensor:
        """Keep the ID tensor alone. KL consumes the differentiable projections separately."""
        if self.index_kpool is not None:
            return select_block_routes(query, key, weights, self.index_kpool, topk, metadata.pool_lengths)
        return dsa_indexer(
            query, key, weights, *metadata.sequence_lengths, topk, host_lengths=metadata.host_lengths,
        )[0]

    @staticmethod
    def compute_student_lse(
        query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor,
        query_lengths: torch.Tensor | tuple[int, ...], key_lengths: torch.Tensor | tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the two detached student statistics used by dense KL.

        Args:
            query: Indexer queries for the local tokens.
            key: Indexer keys for the visible document prefixes.
            weights: Per-query Indexer head weights.
            query_lengths: Cumulative query endpoints.
            key_lengths: Cumulative key endpoints.
        """
        # Dense operators are optional for sparse execution.
        from hyper_parallel.components.functional.dsa_dense import dsa_dense_indexer_lse  # pylint: disable=C0415

        return dsa_dense_indexer_lse(
            query, key, weights, query_lengths=query_lengths, key_lengths=key_lengths,
        )

    def _select_indices(
        self, inputs: SparseAttentionInputs, role: IndexShareRole, previous: IndexShareState | None,
        hidden: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None, IndexShareState | None]:
        """Reuse the active group or publish a fresh selection from this logical Full layer."""
        if role.shared:
            projections = inputs.index_states if role.legacy and inputs.use_dense else previous.projections
            return projections, previous.topk, previous
        topk = inputs.selected
        if not inputs.use_dense and topk is None:
            topk = self._owner_topk(*inputs.index_states, inputs.metadata, self.index_topk)
        _, latent_kv, _, key_rope = inputs.attention_states
        state = role.publish(hidden, topk, self.index_topk, inputs.index_states, (latent_kv, key_rope),
                             pool_size=self.index_kpool, lengths=inputs.metadata.host_lengths)
        return inputs.index_states, topk if state is None else state.topk, state

    def _prepare_shared_inputs(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        metadata: SparseAttentionSequenceMetadata, state: IndexShareState, *, use_dense: bool, share_kv: bool,
    ) -> SparseAttentionInputs:
        """Skip the Indexer even when sharing a physical layer with the producer."""
        if not share_kv:
            _, _, states = self._project_local_inputs(
                hidden_states, position_embeddings, use_dense=use_dense, project_index=False,
            )
            return self.exchange_attention(SparseAttentionInputs((), states, metadata, use_dense))
        q_latent = self.linear_qkv(hidden_states, query_size=self.q_lora_rank)
        _, query, query_rope = self._project_query(q_latent, absorb=not use_dense)
        query_rope = apply_rotary_pos_emb_bsnd(query_rope, position_embeddings, interleaved=self.rotary_interleaved)
        latent_kv, key_rope = state.kv_bank
        return SparseAttentionInputs((), (query, latent_kv, query_rope, key_rope), metadata, use_dense)

    def _sum_teacher_heads(self, mass: torch.Tensor) -> torch.Tensor:
        """Sum detached block mass across heads before normalizing the teacher."""
        if self._tp_group is None:
            raise RuntimeError("Bind DSA to the TP group before computing pooled KL")
        return funcol.wait_tensor(funcol.all_reduce(mass.contiguous(), "sum", self._tp_group))

    def _run_pooled_attention(
        self, index_states: tuple[torch.Tensor, ...], attention_states: tuple[torch.Tensor, ...],
        lengths: tuple[tuple[int, ...], tuple[int, ...]], topk: torch.Tensor, coefficient: float,
    ) -> torch.Tensor:
        """Use block IDs for routing and the original raw KV for both attention and its KL teacher."""
        query, bank, query_rope, key_rope = attention_states
        batch, tokens = query.shape[:2]
        if self.qk_rope_head_dim:
            # The rotary channels contribute to QK only. Value restoration slices the latent prefix.
            query = torch.cat((query, query_rope), dim=-1)
            bank = torch.cat((bank, key_rope), dim=-1)
        query, bank = query.flatten(0, 1)[None], bank.flatten(0, 1)[None]
        output, lse = block_sparse_mla(
            query, bank, topk, block_size=self.index_kpool, scale=self.scaling, sequence_lengths=lengths,
        )
        if coefficient and torch.is_grad_enabled():
            student = PooledIndexerInputs(*index_states, topk, lengths)
            loss = pooled_attention_kl(
                query, bank, lse, student, pool_size=self.index_kpool, scale=self.scaling,
                head_reduce=self._sum_teacher_heads if self._tp_size > 1 else None,
            )
            output = aux_loss_auto_scale(output, coefficient * loss)
        return output.reshape(batch, tokens, *output.shape[2:])

    def run_attention(
        self, index_states: tuple[torch.Tensor, ...], attention_states: tuple[torch.Tensor, ...],
        sequence_lengths: tuple[torch.Tensor, torch.Tensor] | tuple[tuple[int, ...], tuple[int, ...]],
        *, use_dense: bool,
        topk: torch.Tensor | None, aux_loss_coefficient: float, host_lengths: tuple | None = None,
    ) -> torch.Tensor:
        """Execute the shared dense/sparse kernel and restore local-head output.

        Args:
            index_states: Owner Index Q, Index K and head weights.
            attention_states: Main query, latent KV and rotary query/key states.
            sequence_lengths: Device cumulative ends for tokens or per-document lengths for KPool.
            use_dense: Whether this invocation uses dense warm-up instead of sparse attention.
            topk: Precomputed document-local TopK returned to the owner or shared by its leader.
            aux_loss_coefficient: Coefficient for this layer's owner-side Indexer objective.
            host_lengths: Matching host cumulative ends, avoiding device synchronization.
        """
        if use_dense:
            return _deepseek_v32_dense_attention(
                self, index_states, attention_states, host_lengths or sequence_lengths,
                aux_loss_coefficient=aux_loss_coefficient,
            ).flatten(2)
        if self.index_kpool is not None:
            output = self._run_pooled_attention(
                index_states, attention_states, sequence_lengths, topk, aux_loss_coefficient,
            )
        else:
            # SFA forward, detached KL teacher and SFA backward share one layout.
            # Saving the original strided views would repeat these large copies.
            query, key, query_rope, key_rope = attention_states
            attention_states = (query.contiguous(), key, query_rope.contiguous(), key_rope)
            flattened = tuple(tensor.flatten(0, 1) for tensor in index_states)
            output, maximum, total = dsa_sparse_attention(
                *attention_states, topk, self.scaling, *sequence_lengths, backend="cann", pad_output=False,
            )
            output = self._apply_auxiliary_loss(
                output, flattened, attention_states, topk, (maximum, total), *(host_lengths or sequence_lengths),
                aux_loss_coefficient=aux_loss_coefficient,
            )
        heads = output.shape[2]
        weight = self.kv_b_proj.weight.view(
            heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank,
        )
        return _restore_attention_projection(
            output, weight[:, self.qk_nope_head_dim:].transpose(1, 2), num_heads=heads,
            batch_size=output.shape[0], seq_length=output.shape[1],
            kv_lora_rank=self.kv_lora_rank, value_head_dim=self.v_head_dim,
        )

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Run the output Linear before the shared TP boundary."""
        return self.o_proj(output)

    def forward(
        self, hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None, past_key_values: Any | None = None,
        position_ids: torch.Tensor | None = None,
        actual_seq_len: torch.Tensor | Sequence[int] | None = None,
        index_state: IndexShareState | None = None, mtp_step: int | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None] | tuple[torch.Tensor, None, IndexShareState]:
        """Run attention, returning state as a third value for configured sharing layers.

        Args:
            hidden_states: Local decoder activations in [batch, tokens, hidden] layout.
            position_embeddings: Optional cosine and sine tables aligned with the input tokens.
            attention_mask: Must be absent. Packed lengths define attention visibility.
            past_key_values: Must be absent for training.
            position_ids: Optional per-token positions, aligned across TP shards.
            actual_seq_len: Cumulative packed document ends without the leading zero.
            index_state: Current Full selection, student projections and optional KV bank.
            mtp_step: Logical prediction index when a physical decoder is reused.
            **kwargs: Additional packed sequence metadata and model call options.
        """
        use_dense = self.use_dense_attention()
        if self.index_kpool is not None and use_dense:
            raise ValueError("KPool supports only sparse attention")
        position_ids = self.prepare_position_ids(hidden_states, position_ids)
        metadata = self.preflight_attention(
            hidden_states, attention_mask, past_key_values, position_ids, actual_seq_len, kwargs,
            use_dense=use_dense,
        )
        position_embeddings = self.prepare_positions(
            hidden_states, position_embeddings,
        ) if self.qk_rope_head_dim else None
        role = self._share_plan.at(mtp_step)
        previous = role.consume(index_state, hidden_states, dense=use_dense, topk=self.index_topk,
                                pool_size=self.index_kpool, lengths=metadata.host_lengths)
        if role.shared and not (role.legacy and use_dense):
            inputs = self._prepare_shared_inputs(
                hidden_states, position_embeddings, metadata, previous, use_dense=use_dense, share_kv=role.share_kv,
            )
        else:
            inputs = self.exchange_attention(self.prepare_attention_inputs(
                hidden_states, position_embeddings, metadata, use_dense=use_dense,
            ))
        index_states, topk, state = self._select_indices(inputs, role, previous, hidden_states)
        coefficient = self.aux_loss_coefficient
        if mtp_step is not None or (role.legacy and use_dense):
            coefficient = role.coefficient(self.dsa_loss_coeff, dense=use_dense)
        if not self.training or self.freeze_dsa:
            coefficient = 0.0
        output = self.run_attention(
            index_states, inputs.attention_states,
            metadata.pool_lengths if self.index_kpool is not None else metadata.sequence_lengths,
            use_dense=inputs.use_dense, topk=topk, aux_loss_coefficient=coefficient,
            host_lengths=inputs.metadata.host_lengths,
        )
        output = self.project_output(output)
        if state is not None:
            return output, None, state
        return output, None
