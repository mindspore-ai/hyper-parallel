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
"""DeepSeek V4.1 draft model and its sliding-window attention family."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from hyper_parallel.components.functional import apply_rotary_pos_emb_single
from hyper_parallel.components.modules import PipelinedMhc
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.common.causal_lm_head import frozen_projection_weight
from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.mhc import pipelined_mhc_post
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext, ModuleFamily, VariantRule, build_family, collect_family_modules, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat, differentiable_all_reduce
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    SequenceDispatchRoute, async_sequence_dispatch, interval_route, launch_differentiable_sequence_dispatch,
    sliding_window_route,
)
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


@dataclass(frozen=True)
class _DraftWindow:
    """Local queries over a compact KV bank, shared by all draft stages."""

    indices: torch.Tensor
    valid: torch.Tensor
    route: SequenceDispatchRoute | None
    group: Any


def _draft_window(
        positions: torch.Tensor, width: int, starts: torch.Tensor | None,
        route: SequenceDispatchRoute | None, group: Any,
) -> _DraftWindow:
    """Index the causal window without crossing a packed document boundary."""
    offsets = torch.arange(width - 1, -1, -1, device=positions.device)
    indices = positions[:, None] - offsets
    valid = indices >= (starts.reshape(-1, 1) if starts is not None else 0)
    if route is not None:
        indices = indices - route.global_start
    return _DraftWindow(indices.clamp(min=0), valid, route, group)


def _draft_targets(
        input_ids: torch.Tensor, labels: torch.Tensor | None, block: int, noise_token_id: int,
        positions: torch.Tensor, ends: torch.Tensor | None, route: SequenceDispatchRoute | None, group: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build local Markov inputs and future targets, including the next shard's prefix."""
    length = input_ids.shape[1]
    if route is not None and route.needs_exchange:
        # Shifted labels only supply the mask. Exchange that mask alongside token IDs.
        fields = input_ids if labels is None else torch.stack((input_ids, labels.to(input_ids.dtype)), dim=-1)
        extended = async_sequence_dispatch(fields, 1, route, group).wait()
        if labels is None:
            input_ids = extended
        else:
            input_ids, labels = extended.unbind(-1)
    # An anchor at t conditions on t+j and predicts t+j+1. The shifted label
    # at t+j masks this prediction. Never use that label as a second shift.
    index = torch.arange(length, device=input_ids.device)[:, None] + torch.arange(block, device=input_ids.device)
    padded = functional.pad(input_ids, (0, block), value=IGNORE_INDEX)
    markov = padded[:, index]
    markov = markov.masked_fill(markov == IGNORE_INDEX, noise_token_id)
    targets = padded[:, index + 1]
    if labels is not None:
        ignored = functional.pad(labels, (0, block), value=IGNORE_INDEX)[:, index] == IGNORE_INDEX
        targets = targets.masked_fill(ignored, IGNORE_INDEX)
    if ends is not None:
        future = positions[0] + index
        markov = markov.masked_fill(future >= ends, noise_token_id)
        targets = targets.masked_fill(future + 1 >= ends, IGNORE_INDEX)
    return markov, targets


class DSparkSequence(nn.Module):
    """Prepare one set of draft positions, windows and future labels for all stages."""

    _binding_kind = "mesh"

    def __init__(self, config: Any) -> None:
        """Use the configured attention span and draft length."""
        super().__init__()
        self.window = int(config.v41_dspark_window)
        self.block_size = int(config.v41_dspark_block_size)
        self.noise_token_id = int(config.v41_dspark_noise_token_id)
        if self.window <= 0:
            raise ValueError("DSpark attention window must be positive")
        self.tp_mesh = None
        self.sequence_mesh = None
        self.cp_group = None
        self.sp_size = 1
        self.sp_rank = 0

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Bind the sequence topology even when only TP is enabled."""
        return ParallelModuleSpec(
            "deepseek_v41.dspark.sequence", self._binding_kind,
            {"forward": ("input_ids", "labels", "packed_seq_params")}, validate=_validate_draft_sequence,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the TP mesh for the head and, with SP, for token exchange.

        Args:
            binding: Job-owned communication resources.
        """
        mesh = binding.mesh_binding.mesh_context
        if getattr(mesh, "tp_size", 1) <= 1:
            return
        self.tp_mesh = binding.mesh_binding.axis_mesh("tp")
        if mesh.sequence_parallel:
            self.sp_size = self.tp_mesh.size()
            self.sp_rank = self.tp_mesh.get_local_rank()
            self.sequence_mesh = self.tp_mesh

    def local_tokens(self, tokens: torch.Tensor, length: int) -> torch.Tensor:
        """Select the SP interval of a CP-local tensor.

        Args:
            tokens: Token IDs, labels or document metadata in CP-local order.
            length: Sequence length of this rank's hidden states.
        """
        if tokens.shape[1] != length * self.sp_size:
            raise ValueError(
                f"DSpark expects {length * self.sp_size} CP-local tokens for a hidden shard of length {length}, "
                f"got {tokens.shape[1]}"
            )
        return tokens.narrow(1, self.sp_rank * length, length) if self.sp_size > 1 else tokens

    def reduce_totals(self, totals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum draft statistics, retaining the CP-local count for Trainer metrics.

        Args:
            totals: Local CE, confidence BCE, hits and supervised token count.
        """
        if self.sp_size > 1:
            # TP ranks receive the same backbone token weight. Sum the forward
            # values once and keep each rank's own gradient for the TP reducer.
            summed = differentiable_all_reduce(totals.detach(), "sum", self.tp_mesh.get_group())
            totals = summed + (totals - totals.detach())
        supervised = totals[-1].detach()
        if self.cp_group is not None:
            # CP ranks carry distinct token weights, including empty shards.
            totals = differentiable_all_reduce(totals, "sum", self.cp_group)
        return totals, supervised

    def _topology(self) -> tuple[int, int, Any]:
        """Return the logical rank in global token order, CP first and then SP."""
        if self.sequence_mesh is None:
            if self._binding_kind == "cp":
                raise RuntimeError("DSpark CP requires a bound context-parallel mesh")
            return 0, 1, None
        return self.sequence_mesh.get_local_rank(), self.sequence_mesh.size(), self.sequence_mesh.get_group()

    def forward(
            self, input_ids: torch.Tensor, labels: torch.Tensor | None,
            packed_seq_params: SharedCompressedPackedSequence | None,
    ) -> tuple[_DraftWindow, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the layout shared by all draft stages in one forward pass.

        Args:
            input_ids: Local sequence of anchor tokens.
            labels: Optional shifted labels carrying the loss mask.
            packed_seq_params: Document boundaries across all CP ranks.
        """
        seq, block, device = input_ids.shape[1], self.block_size, input_ids.device
        rank, size, group = self._topology()
        positions = torch.arange(rank * seq, (rank + 1) * seq, device=device)
        starts = ends = None
        boundaries = (0, size * seq)
        if packed_seq_params is not None:
            packed = packed_seq_params.prepare(device, ())
            cp_seq = seq * self.sp_size
            if (packed.local_query_start, packed.local_query_length, packed.global_sequence_length) != (
                    (rank // self.sp_size) * cp_seq, cp_seq, size * seq):
                raise ValueError("DSpark packed sequence must match the local CP interval")
            starts = self.local_tokens(packed.local_segment_starts(device), seq)
            segment_ids, _ = packed.router_metadata(device)
            segment_ids = self.local_tokens(segment_ids, seq)
            ends = packed.cu_seq_lens.to(device)[1:].index_select(0, segment_ids.reshape(-1)).view(-1, 1)
            if size > 1:
                boundaries = packed.document_boundaries()
        kv_route = target_route = None
        key_positions = positions
        if size > 1:
            kv_route = sliding_window_route(boundaries, seq, size, rank, self.window)
            key_positions = torch.arange(kv_route.global_start, kv_route.global_end, device=device)
            intervals = tuple(
                (end - seq, min(end + block, boundaries[bisect_left(boundaries, end)]))
                for end in range(seq, size * seq + 1, seq)
            )
            target_route = interval_route(seq, rank, intervals)
        window = _draft_window(positions, self.window, starts, kv_route, group)
        markov_inputs, targets = _draft_targets(
            input_ids, labels, block, self.noise_token_id, positions, ends, target_route, group,
        )
        return window, key_positions, markov_inputs, targets


def _validate_draft_sequence(
        *, module: nn.Module, sharding: ModuleShardingSpec, context: FamilyShardingContext,
) -> None:
    """Require the sequence variant to match the actual CP topology."""
    if sharding.is_boundary or isinstance(module, CPDSparkSequence) != (context.axis_sizes.get("cp", 1) > 1):
        raise ValueError("DSpark requires contiguous local inputs matching the CP mesh")


class CPDSparkSequence(DSparkSequence):
    """Exchange boundary rows across all contiguous sequence shards."""

    _binding_kind = "cp"

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Flatten CP and TP in sequence order only when both partition the sequence.

        Args:
            binding: Job-owned mesh and CP context.
        """
        super().bind_parallel(binding)
        if binding.cp_context is None:
            raise RuntimeError("DSpark CP requires a bound context-parallel mesh")
        self.sequence_mesh = binding.cp_context.mesh
        self.cp_group = self.sequence_mesh.get_group()
        if self.sp_size > 1:
            mesh = binding.mesh_binding.mesh_context.device_mesh
            self.sequence_mesh = mesh[("cp", "tp")].flatten("dspark_sequence")


def _sequence_sharding(**kwargs: Any) -> ModuleShardingSpec:
    """The sequence module has no weights and exchanges its own boundary rows."""
    del kwargs
    return ModuleShardingSpec(params={}, in_src={}, in_dst={}, is_boundary=False)


def dspark_sequence(*, config: Any, context: Mapping[str, Any] | None = None,
                    module_fqn: str = "") -> nn.Module:
    """Select sequence handling from the job topology.

    Args:
        config: Draft window and block dimensions.
        context: Family selection and parallel topology.
    """
    return build_family(dspark_sequence, config=config, module_fqn=module_fqn, context=context)


register_module_family(ModuleFamily(
    name="deepseek_v41_dspark_sequence", baseline=dspark_sequence,
    variants={"local": f"{__name__}.DSparkSequence", "cp": f"{__name__}.CPDSparkSequence"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=_sequence_sharding,
))


class DSparkDraftAttention(nn.Module):
    """Sliding-window MQA over backbone-projected KV for draft positions.

    Queries come from the draft stream ``[batch, seq, block, dim]``; keys and
    values come from one shared low-rank projection of the stage input stream
    ``main_x`` (multi-query, matching the single ``wkv`` projection of the
    ``mtp.K.attn`` checkpoint layout), windowed causally over the last
    ``window`` backbone positions.  A learned per-head scalar sink joins the
    softmax normalization, matching V4.1 scalar-sink attention.
    """

    def __init__(self, config: Any) -> None:
        """Create the checkpoint-shaped projection set."""
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.window = int(config.v41_dspark_window)
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_groups = int(config.o_groups)
        self.o_lora_rank = int(config.o_lora_rank)
        if self.num_heads % self.o_groups:
            raise ValueError("num_attention_heads must divide into o_groups")
        self.scaling = self.head_dim ** -0.5
        self.wq_a = Linear.from_shape(
            self.hidden_size, self.q_lora_rank, bias=False, name="wq_a",
        )
        self.q_norm = nn.RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.wq_b = Linear.from_shape(
            self.q_lora_rank, self.num_heads * self.head_dim, bias=False, name="wq_b",
        )
        self.wkv = Linear.from_shape(
            self.hidden_size, self.head_dim, bias=False, name="wkv",
        )
        self.kv_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        heads_per_group = self.num_heads // self.o_groups
        self.wo_a = Linear.from_shape(
            heads_per_group * self.head_dim, self.o_lora_rank * self.o_groups, bias=False,
            name="wo_a", num_groups=self.o_groups,
        )
        self.wo_b = Linear.from_shape(
            self.o_lora_rank * self.o_groups, self.hidden_size, bias=False, name="wo_b",
        )
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads))

    def forward(
            self,
            draft_states: torch.Tensor,
            main_states: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
            window: _DraftWindow | None = None,
    ) -> torch.Tensor:
        """Attend draft queries over the windowed backbone KV stream.

        Args:
            draft_states: ``[batch, seq, block, hidden]`` collapsed draft input.
            main_states: ``[batch, seq, hidden]`` stage KV source stream.
            rope_cos: Cosines for the full window bank including preceding CP keys.
            rope_sin: Sines for the same positions.
            window: Indices, document mask and optional CP route for this batch.

        Returns:
            ``[batch, seq, block, hidden]`` attention output.
        """
        batch, seq, block, _ = draft_states.shape
        query = self.wq_b(self.q_norm(self.wq_a(draft_states)))
        # Keep the rotary operator in [B, S, heads, D] layout. All draft slots share the backbone position.
        query = query.view(batch, seq, block * self.num_heads, self.head_dim)
        key_value = self.kv_norm(self.wkv(main_states))
        if window is None:
            window = _draft_window(torch.arange(seq, device=query.device), self.window, None, None, None)
        if window.route is not None:
            key_value = launch_differentiable_sequence_dispatch(key_value, 1, window.route, window.group).wait()
        rope = rope_cos.shape[-1]
        query_rot = apply_rotary_pos_emb_single(query[..., -rope:], rope_cos[:, -seq:], rope_sin[:, -seq:])
        query = torch.cat((query[..., :-rope], query_rot), dim=-1)
        query = query.view(batch, seq, block, self.num_heads, self.head_dim)
        key_rot = apply_rotary_pos_emb_single(key_value[..., -rope:].unsqueeze(2), rope_cos, rope_sin)
        key = torch.cat((key_value[..., :-rope], key_rot.squeeze(2)), dim=-1)
        gathered_key = key[:, window.indices]
        gathered_value = key_value[:, window.indices]
        scores = torch.einsum("bsjhd,bswd->bshjw", query, gathered_key.to(query.dtype)) * self.scaling
        scores = scores.masked_fill(~window.valid[None, :, None, None, :], torch.finfo(scores.dtype).min)
        sink = self.attn_sink.view(1, 1, self.num_heads, 1, 1).to(scores.dtype)
        joined = torch.cat([scores, sink.expand(batch, seq, -1, block, 1)], dim=-1)
        weights = joined.float().softmax(dim=-1).to(query.dtype)[..., :-1]
        context = torch.einsum("bshjw,bswd->bsjhd", weights, gathered_value.to(query.dtype))
        grouped = context.reshape(batch, seq, block, self.o_groups, -1)
        reduced = self.wo_a(grouped)
        return self.wo_b(reduced.flatten(3))


def _draft_attention_sharding(
    *, module: nn.Module, module_fqn: str, member: Any, context: FamilyShardingContext,
) -> ModuleShardingSpec:
    """Keep full projection weights and preserve the local sequence of both draft Q and backbone KV."""
    del module_fqn, member
    tokens = {}
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    if context.sequence_parallel and context.axis_sizes.get("tp", 1) > 1:
        tokens["tp"] = Shard(1)
    inputs = {"draft_states": dict(tokens), "main_states": dict(tokens)}
    return ModuleShardingSpec(
        params={name: {} for name, _ in module.named_parameters()},
        in_src=inputs, in_dst=dict(inputs), out_src={"output": tokens}, out_dst={"output": dict(tokens)},
        out_names=("output",), is_boundary=True,
    )


def dspark_attention(*, config: Any, context: Mapping[str, Any] | None = None, mesh: Any = None,
                     module_fqn: str = "") -> nn.Module:
    """Build the draft attention family without changing its checkpoint paths."""
    return build_family(dspark_attention, config=config, module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="deepseek_v41_dspark_attention", baseline=dspark_attention,
    variants={"local": f"{__name__}.DSparkDraftAttention"}, default_variant="local",
    sharding=_draft_attention_sharding,
))


class DSparkMarkovHead(nn.Module):
    """Low-rank 2-gram head biasing draft logits with the previous token."""

    def __init__(self, vocab_size: int, markov_rank: int, *, module_fqn: str = "",
                 context: Mapping[str, Any] | None = None) -> None:
        """Create the tied-rank embedding and output projections."""
        super().__init__()
        self.embed = nn.Embedding(vocab_size, markov_rank)
        self.head = Linear.from_shape(markov_rank, vocab_size, bias=False, module_fqn=module_fqn, context=context)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the vocabulary bias and the rank-space embedding.

        Args:
            token_ids: Teacher-forced tokens preceding each draft position.
        """
        embedded = self.embed(token_ids)
        return self.head(embedded), embedded


class DSparkConfidenceHead(nn.Module):
    """FP32 acceptance-probability head over hidden and Markov features."""

    def __init__(self, input_dim: int) -> None:
        """Create the FP32 scalar projection."""
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Return per-position confidence logits in FP32.

        Args:
            hidden: Draft hidden states.
            markov_embed: Embeddings of the preceding tokens.
        """
        joined = torch.cat([hidden, markov_embed], dim=-1)
        return self.proj(joined.float()).squeeze(-1)


class DSparkChunkLoss(nn.Module):
    """Compute one draft loss chunk with heads owned by the drafter."""

    def forward(
            self,
            hidden: torch.Tensor,
            markov_ids: torch.Tensor,
            targets: torch.Tensor,
            head_weight: torch.Tensor,
            markov_head: nn.Module,
            confidence_head: nn.Module,
            project: Callable = functional.linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sum token loss, confidence loss and correct predictions for one sequence chunk.

        Args:
            hidden: Draft hidden states for this chunk.
            markov_ids: Preceding tokens for the Markov bias.
            targets: Future token IDs or IGNORE_INDEX.
            head_weight: Detached backbone output projection.
            markov_head: Drafter's vocabulary bias and embedding projection.
            project: Vocabulary projection using frozen backbone weights.
            confidence_head: Drafter's acceptance predictor.
        """
        markov_bias, markov_embed = markov_head(markov_ids)
        logits = project(hidden, head_weight) + markov_bias
        mask = targets != IGNORE_INDEX
        ce_sum = functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), targets.reshape(-1),
            ignore_index=IGNORE_INDEX, reduction="sum",
        )
        hits = (logits.argmax(dim=-1) == targets) & mask
        confidence = confidence_head(hidden, markov_embed)
        if bool(mask.any()):
            bce_sum = functional.binary_cross_entropy_with_logits(
                confidence[mask], hits[mask].float(), reduction="sum"
            )
        else:
            bce_sum = confidence.sum() * 0.0
        return ce_sum, bce_sum, hits.sum().float()


class DSparkStage(nn.Module):
    """One trainable DSpark Transformer stage with pipelined-mHC semantics."""

    def __init__(self, config: Any, mlp_factory: Any, context: Mapping[str, Any] | None = None,
                 *, module_fqn: str = "") -> None:
        """Create the stage from the shared crop configuration.

        Args:
            config: Crop configuration carrying ``v41_dspark_*`` fields.
            mlp_factory: Callable receiving the stage FFN's complete ``module_fqn``.
            module_fqn: Complete stage path used by nested Family construction.
            context: Logical parallel topology for family selection.
        """
        super().__init__()
        prefix = f"{module_fqn}." if module_fqn else ""
        self.hc_mult = int(config.hc_mult)
        mhc_config = SimpleNamespace(
            num_stream=self.hc_mult, hidden_size=config.hidden_size, sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps, norm_eps=config.rms_norm_eps, use_gamma=True,
            init_scale=1.0, init_method_std=config.initializer_range,
        )
        self.attn_hc = PipelinedMhc(config=mhc_config, module_fqn=f"{prefix}attn_hc", context=context)
        self.ffn_hc = PipelinedMhc(config=mhc_config, module_fqn=f"{prefix}ffn_hc", context=context)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = dspark_attention(config=config, module_fqn=f"{prefix}self_attn", context=context)
        self.mlp = mlp_factory(module_fqn=f"{prefix}mlp")

    def forward(
            self,
            hidden_streams: torch.Tensor,
            pre_mix: torch.Tensor,
            main_states: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
            input_ids: torch.Tensor,
            window: _DraftWindow,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one DSpark stage over the flattened draft stream.

        Args:
            hidden_streams: ``[batch, seq, block, streams, hidden]`` input.
            pre_mix: Previous-stage mHC pre-mix coefficients.
            main_states: Stage KV source stream.
            rope_cos: Rotary cosine table.
            rope_sin: Rotary sine table.
            input_ids: Flattened draft token ids for the MoE router.
            window: Shared KV window for this batch.

        Returns:
            Updated hidden streams and the FFN-half pre-mix coefficients.
        """
        batch, seq, block, streams, hidden = hidden_streams.shape
        flat = hidden_streams.reshape(batch, seq * block, streams, hidden)
        attn_pre, attn_post, attn_comb = self.attn_hc(flat)
        collapsed = (pre_mix.unsqueeze(-1) * flat.float()).sum(dim=2).to(flat.dtype)
        attn_input = self.input_layernorm(collapsed).view(batch, seq, block, hidden)
        attn_output = self.self_attn(attn_input, main_states, rope_cos, rope_sin, window)
        flat = pipelined_mhc_post(attn_output.reshape(batch, seq * block, hidden), flat, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(flat)
        collapsed = (attn_pre.unsqueeze(-1) * flat.float()).sum(dim=2).to(flat.dtype)
        ffn_input = self.post_attention_layernorm(collapsed)
        ffn_output = self.mlp(ffn_input, input_ids=input_ids)
        flat = pipelined_mhc_post(ffn_output, flat, ffn_post, ffn_comb)
        return flat.view(batch, seq, block, streams, hidden), ffn_pre


class DeepseekV41DSpark(nn.Module):
    """Draft future tokens from detached backbone states with Markov and confidence heads.

    Each draft attends to a sliding window of backbone keys. The Markov head
    models dependencies within a draft block under teacher forcing. Training
    uses token-weighted cross-entropy and confidence BCE with configurable
    coefficients, without materializing FP4/FP8 scale companions.
    """

    def __init__(
            self, config: Any, mlp_factory: Any, rotary_emb: nn.Module, context: Mapping[str, Any] | None = None,
            *, module_fqn: str = "",
    ) -> None:
        """Create ``num_stages`` DSpark stages plus entry/exit components."""
        super().__init__()
        self.block_size = int(config.v41_dspark_block_size)
        self.num_targets = len(tuple(config.v41_dspark_target_layer_ids))
        self.hc_mult = int(config.hc_mult)
        self.rotary_emb = rotary_emb
        self.confidence_coeff = float(config.v41_dspark_confidence_coeff)
        self.loss_chunk_size = int(getattr(config, "v41_dspark_loss_chunk_size", 64) or 64)
        if self.block_size <= 0 or self.num_targets == 0:
            raise ValueError("DSpark requires a positive block size and target layers")
        hidden = int(config.hidden_size)
        prefix = f"{module_fqn}." if module_fqn else ""
        self.main_proj = Linear.from_shape(
            hidden * self.num_targets, hidden, bias=False, module_fqn=f"{prefix}main_proj", context=context,
        )
        self.main_norm = nn.RMSNorm(hidden, eps=config.rms_norm_eps)
        depth = int(config.v41_dspark_depth)
        self.stages = nn.ModuleList(
            DSparkStage(config, mlp_factory, context, module_fqn=f"{prefix}stages.{index}")
            for index in range(depth)
        )
        # v1 deviation (recorded): the released checkpoint feeds the noise
        # placeholder through the tied backbone embedding row; a drafter-owned
        # vector is training-equivalent and avoids sharded-embedding lookups
        # from the frozen tied table.
        # An all-zero noise vector puts zero vectors through the stage
        # RMSNorms, whose backward scales like 1/sqrt(eps) and compounds
        # across stages into overflow-level gradients.
        self.noise_embedding = nn.Parameter(
            torch.randn(hidden) * float(config.initializer_range))
        self.norm = nn.RMSNorm(hidden, eps=config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(
            int(config.vocab_size), int(config.v41_dspark_markov_rank),
            module_fqn=f"{prefix}markov_head.head", context=context,
        )
        self.confidence_head = DSparkConfidenceHead(hidden + int(config.v41_dspark_markov_rank))
        self.chunk_loss = DSparkChunkLoss()
        self.sequence = dspark_sequence(config=config, module_fqn=f"{prefix}sequence", context=context)

    def _head_weight(self, lm_head: nn.Module) -> torch.Tensor:
        """Recover the frozen vocabulary projection from a DTensor or a local TP shard."""
        weight = frozen_projection_weight(lm_head.weight)
        vocab = self.markov_head.head.out_features
        if weight.shape[0] == vocab:
            return weight
        tp_mesh = self.sequence.tp_mesh
        if tp_mesh is None or weight.shape[0] * tp_mesh.size() != vocab:
            raise ValueError(f"DSpark cannot restore {vocab} vocabulary rows from {weight.shape[0]} head rows")
        return differentiable_all_gather_concat(weight, tp_mesh.get_group(), tp_mesh.size(), 0)

    def forward(
            self,
            target_hiddens: list[torch.Tensor],
            input_ids: torch.Tensor,
            labels: torch.Tensor | None,
            inputs_embeds: torch.Tensor,
            lm_head: nn.Linear,
            packed_seq_params: SharedCompressedPackedSequence | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the DSpark draft objective for one batch.

        Args:
            target_hiddens: Detached collapsed backbone hiddens, one per
                configured target layer, each ``[batch, seq, hidden]``.
            input_ids: ``[batch, seq]`` backbone input tokens.
            labels: Optional ``[batch, seq]`` supervised labels with
                ``IGNORE_INDEX`` holes; ``None`` supervises every position
                from ``input_ids`` (full LM-draft objective).
            inputs_embeds: Detached token embeddings from the backbone.
            lm_head: Backbone output head tied into the drafter.
            packed_seq_params: Global packed document boundaries and local query interval.

        Returns:
            The scalar DSpark loss and a metrics dictionary.
        """
        if any(hidden.requires_grad for hidden in target_hiddens):
            raise ValueError("DSpark target hiddens must be detached from the backbone")
        batch, seq = inputs_embeds.shape[:2]
        input_ids = self.sequence.local_tokens(input_ids, seq)
        if labels is not None:
            labels = self.sequence.local_tokens(labels, seq)
        block = self.block_size
        device = input_ids.device
        main_states = self.main_norm(self.main_proj(torch.cat(target_hiddens, dim=-1)))

        # Tied-but-frozen backbone surfaces: the drafter reuses the backbone
        # token embeddings (already computed by the backbone forward, handed
        # over detached) and the frozen output head; the report forbids DSpark
        # gradients from reaching the backbone.
        if inputs_embeds.requires_grad:
            raise ValueError("DSpark inputs_embeds must be detached from the backbone")
        token_embeddings = inputs_embeds
        noise = self.noise_embedding.to(token_embeddings.dtype)
        draft = torch.empty(batch, seq, block, token_embeddings.shape[-1],
                            dtype=token_embeddings.dtype, device=device)
        draft[:, :, 0] = token_embeddings
        draft[:, :, 1:] = noise
        streams = draft.unsqueeze(3).expand(-1, -1, -1, self.hc_mult, -1).contiguous()
        pre_mix = streams.new_zeros(batch, seq * block, self.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        window, key_positions, markov_inputs, targets = self.sequence(input_ids, labels, packed_seq_params)
        rope_cos, rope_sin = self.rotary_emb(token_embeddings, key_positions.unsqueeze(0))
        draft_ids = input_ids.unsqueeze(-1).expand(-1, -1, block).reshape(batch, seq * block)
        for stage in self.stages:
            streams, pre_mix = stage(streams, pre_mix, main_states, rope_cos, rope_sin, draft_ids, window)

        merged = (pre_mix.unsqueeze(-1) * streams.flatten(1, 2).float()).sum(dim=2).to(streams.dtype)
        hidden_out = self.norm(merged.view(batch, seq, block, -1))

        head_weight = self._head_weight(lm_head)
        chunk = self.loss_chunk_size

        ce_total = hidden_out.new_zeros((), dtype=torch.float32)
        bce_total = hidden_out.new_zeros((), dtype=torch.float32)
        hit_total = hidden_out.new_zeros((), dtype=torch.float32)
        for start in range(0, seq, chunk):
            stop = min(start + chunk, seq)
            ce_sum, bce_sum, hit_sum = self.chunk_loss(
                hidden_out[:, start:stop],
                markov_inputs[:, start:stop],
                targets[:, start:stop],
                head_weight, self.markov_head, self.confidence_head, getattr(lm_head, "project", functional.linear),
            )
            ce_total = ce_total + ce_sum
            bce_total = bce_total + bce_sum
            hit_total = hit_total + hit_sum
        count = (targets != IGNORE_INDEX).sum().float()
        totals, supervised = self.sequence.reduce_totals(torch.stack((ce_total, bce_total, hit_total, count)))
        ce_total, bce_total, hit_total, count = totals.unbind()
        denominator = count.clamp(min=1)
        draft_ce = ce_total / denominator
        confidence_bce = bce_total / denominator
        loss = draft_ce + self.confidence_coeff * confidence_bce
        accuracy = (hit_total / denominator).detach()
        metrics = {
            "dspark_ce": draft_ce.detach(),
            "dspark_confidence_bce": confidence_bce.detach(),
            "dspark_draft_accuracy": accuracy,
            "dspark_supervised_tokens": supervised.long(),
        }
        return loss, metrics


def _dspark_sharding(
    *, module: nn.Module, module_fqn: str, member: Any, context: FamilyShardingContext,
) -> ModuleShardingSpec:
    """Replicate only parameters without a nested layout owner, including the shared expert."""
    del module_fqn, member
    owned = {
        id(parameter)
        for child in collect_family_modules(module)
        if child.module is not module and child.info.resolved.sharding is not None
        for parameter in child.module.parameters()
    }
    replicas = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    params = {name: dict(replicas) for name, param in module.named_parameters() if id(param) not in owned}
    return ModuleShardingSpec(params=params, in_src={}, in_dst={}, is_boundary=False)


def _build_drafter(
    *, config: Any, moe: type[nn.Module], rotary_factory: Callable[..., nn.Module], context: Mapping[str, Any],
    module_fqn: str = "",
) -> DeepseekV41DSpark:
    """Bind the model's factories to the selected job without capturing a mesh in the request."""
    return DeepseekV41DSpark(
        config, mlp_factory=partial(moe, config, context=context),
        rotary_emb=rotary_factory(config=config, context=context,
                                  module_fqn=f"{module_fqn}.rotary_emb" if module_fqn else "rotary_emb"),
        module_fqn=module_fqn, context=context,
    )


def deepseek_v41_dspark(
    *, config: Any, moe: type[nn.Module], rotary_factory: Callable[..., nn.Module],
    context: Mapping[str, Any] | None = None, mesh: Any = None, module_fqn: str = "",
) -> DeepseekV41DSpark:
    """Build the complete drafter with model-provided MoE and rotary embedding factories."""
    return build_family(
        deepseek_v41_dspark, config=config, moe=moe, rotary_factory=rotary_factory,
        module_fqn=module_fqn, context=context, mesh=mesh,
    )


register_module_family(ModuleFamily(
    name="deepseek_v41_dspark", baseline=deepseek_v41_dspark,
    variants={"local": f"{__name__}._build_drafter"}, default_variant="local", sharding=_dspark_sharding,
))
