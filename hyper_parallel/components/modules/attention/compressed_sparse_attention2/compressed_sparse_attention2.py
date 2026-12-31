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
"""Complete local CSA2 math and shared forward stages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.ops import (
    DsaQueryLayout, deepseek_sparse_attention_compressed_banks, dsa_indexer_kl,
)
from hyper_parallel.components.modules.common.rms_norm import RMSNorm
from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from .compressor import CSA2Compressor
from .document_layout import KLQueryPartition, SharedCompressedPackedSequence
from .indexer import CSA2Indexer


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent real/imaginary pairs for V4 interleaved RoPE."""
    first, second = tensor.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


def _apply_v41_rope(
        tensor: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Apply V4 interleaved RoPE to the trailing rotary channels."""
    cos = cos.repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    sin = sin.repeat_interleave(2, dim=-1).unsqueeze(unsqueeze_dim)
    rope_dim = cos.shape[-1]
    pass_through, rotary = tensor.split((tensor.shape[-1] - rope_dim, rope_dim), dim=-1)
    rotary = ((rotary.float() * cos) + (_rotate_half(rotary).float() * sin)).to(tensor.dtype)
    return torch.cat((pass_through, rotary), dim=-1) if pass_through.shape[-1] else rotary


@dataclass
class SharedCompressedAttentionState:
    """Autograd-bearing CSA2 state scoped to one training forward.

    State is addressed by the layer that produced it instead of using one
    mutable "latest value" slot. This matters for the released V4.1 topology,
    which has several Full/Reindex groups, and makes a consumer's dependency
    explicit when activation recomputation revisits modules out of forward
    order.

    Publication returns False during replay without replacing an entry.
    Validation observes actual publications through that result.

    Nothing drops an entry early. The state travels into every layer as one of
    the checkpoint region's inputs, so the graph keeps it alive from the forward
    pass to the end of backward, and a layer whose forward is recomputed reads
    its entries a second time there. A published entry therefore has to stay
    readable until backward is done with every consumer, which is also why the
    publishers skip their write while recomputing.
    """

    compressed_kv_by_source: dict[int, torch.Tensor] = field(default_factory=dict)
    index_key_by_source: dict[int, torch.Tensor] = field(default_factory=dict)
    topk_indices_by_source: dict[int, torch.Tensor] = field(default_factory=dict)
    candidate_blocks_by_source: dict[int, torch.Tensor] = field(default_factory=dict)
    compressed_kv_offsets: dict[int, int] = field(default_factory=dict)
    index_key_plans: dict[int, Any] = field(default_factory=dict)
    owner_index_keys: dict[int, torch.Tensor] = field(default_factory=dict)
    kl_partition: KLQueryPartition | None = None

    @staticmethod
    def _require(
            values: dict[int, torch.Tensor],
            source_layer: int | None,
            value_name: str,
            consumer_layer: int,
    ) -> torch.Tensor:
        """Return one published tensor or report the broken layer dependency."""
        if source_layer is None or source_layer not in values:
            raise RuntimeError(
                f"layer {consumer_layer} requires {value_name} from source "
                f"layer {source_layer}, but that source has not run in this forward"
            )
        return values[source_layer]

    def publish_compressed_kv(self, source_layer: int, value: torch.Tensor, key_offset: int = 0) -> bool:
        """Publish compressed K=V and its global origin, preserving the autograd graph."""
        if is_recomputing():
            return False
        self.compressed_kv_by_source[source_layer] = value
        self.compressed_kv_offsets[source_layer] = key_offset
        return True

    def require_compressed_kv(self, source_layer: int | None, consumer_layer: int) -> torch.Tensor:
        """Read compressed K=V from the consumer's configured Full layer."""
        return self._require(
            self.compressed_kv_by_source,
            source_layer,
            "compressed K=V",
            consumer_layer,
        )

    def publish_index_key(self, source_layer: int, value: torch.Tensor, plan: Any = None,
                          owner_key: torch.Tensor | None = None) -> bool:
        """Publish the Full Indexer's shared key tensor."""
        if is_recomputing():
            return False
        self.index_key_by_source[source_layer] = value
        if plan is None:
            self.index_key_plans.pop(source_layer, None)
        else:
            self.index_key_plans[source_layer] = plan
        if owner_key is None:
            self.owner_index_keys.pop(source_layer, None)
        else:
            self.owner_index_keys[source_layer] = owner_key
        return True

    def require_index_key(self, source_layer: int | None, consumer_layer: int) -> torch.Tensor:
        """Read the Indexer key associated with a compressed-KV source."""
        return self._require(
            self.index_key_by_source,
            source_layer,
            "Indexer key",
            consumer_layer,
        )

    def publish_topk_indices(self, source_layer: int, value: torch.Tensor) -> bool:
        """Publish one Full/Reindex layer's token selection."""
        if is_recomputing():
            return False
        self.topk_indices_by_source[source_layer] = value
        return True

    def require_topk_indices(self, source_layer: int | None, consumer_layer: int) -> torch.Tensor:
        """Read the latest configured Full/Reindex selection."""
        return self._require(
            self.topk_indices_by_source,
            source_layer,
            "Top-K indices",
            consumer_layer,
        )

    def publish_candidate_blocks(self, source_layer: int, value: torch.Tensor) -> bool:
        """Publish hierarchical candidate blocks from the configured source."""
        if is_recomputing():
            return False
        self.candidate_blocks_by_source[source_layer] = value
        return True

    def require_candidate_blocks(
            self,
            source_layer: int | None,
            consumer_layer: int,
    ) -> torch.Tensor:
        """Read hierarchical candidates for a later Reindex layer."""
        return self._require(
            self.candidate_blocks_by_source,
            source_layer,
            "candidate blocks",
            consumer_layer,
        )


@dataclass(frozen=True)
class CSA2DocumentInputs:
    """Ready document coordinates shared by reference and fused execution."""

    packed: SharedCompressedPackedSequence | None
    query_offset: int
    global_length: int
    segment_starts: torch.Tensor | None
    minimum_key_indices: torch.Tensor | None
    query_segments: tuple | None
    causal_upper: torch.Tensor | None
    global_key_length: int
    batch_plan: Any = None


@dataclass
class CSA2AttentionInputs:
    """Ready operands at the shared attention consumer boundary."""

    query: torch.Tensor
    key_value: torch.Tensor
    indexer_output: Any = None
    raw_key_offset: int = 0


def _build_parameters(config: Any, layer_idx: int, *, module_fqn: str = "", context: Any = None) -> nn.Module:
    """Create the canonical V4.1 parameter tree without importing the model."""
    prefix = f"{module_fqn}." if module_fqn else ""
    module = nn.Module()
    module.config = config
    module.layer_idx = layer_idx
    module.layer_type = config.layer_types[layer_idx]
    module.rope_layer_type = "main" if module.layer_type == "sliding_attention" else "compress"
    module.num_heads = config.num_attention_heads
    module.num_key_value_groups = config.num_attention_heads
    module.head_dim = config.head_dim
    module.sliding_window = config.sliding_window
    module.attention_dropout = config.attention_dropout
    module.is_causal = True
    module.scaling = config.head_dim ** -0.5
    module.q_a_proj = Linear.from_shape(config.hidden_size, config.q_lora_rank, bias=False, name="q_a_proj")
    module.q_a_norm = RMSNorm(
        hidden_size=config.q_lora_rank, eps=config.rms_norm_eps, module_fqn=f"{prefix}q_a_norm", context=context,
    )
    module.q_b_proj = Linear.from_shape(
        config.q_lora_rank, module.num_heads * module.head_dim, bias=False, name="q_b_proj")
    module.kv_proj = Linear.from_shape(config.hidden_size, module.head_dim, bias=False, name="kv_proj")
    module.kv_norm = RMSNorm(
        hidden_size=module.head_dim, eps=config.rms_norm_eps, module_fqn=f"{prefix}kv_norm", context=context,
    )
    module.o_a_proj = Linear.from_shape(
        module.num_heads * module.head_dim // config.o_groups, config.o_groups * config.o_lora_rank,
        bias=False, name="o_a_proj", num_groups=config.o_groups,
    )
    module.o_b_proj = Linear.from_shape(
        config.o_groups * config.o_lora_rank, config.hidden_size, bias=False, name="o_b_proj")
    module.sinks = nn.Parameter(torch.empty(module.num_heads))
    module.compressor = None
    module.compress_ratio = int(config.v41_compress_ratios[layer_idx])
    module.is_kv_source = layer_idx in config.v41_kv_source_layer_ids
    module.is_index_source = layer_idx in config.v41_index_source_layer_ids
    kv_sources = [source for source in config.v41_kv_source_layer_ids if source <= layer_idx]
    index_sources = [source for source in config.v41_index_source_layer_ids if source <= layer_idx]
    module.kv_source_layer_idx = max(kv_sources, default=None)
    module.index_source_layer_idx = max(index_sources, default=None)
    candidate_source = int(getattr(config, "v41_candidate_source_layer_id", -1))
    module.candidate_source_layer_idx = (
        candidate_source if 0 <= candidate_source <= layer_idx else None
    )
    if module.is_kv_source:
        module.compressor = CSA2Compressor(config, module.compress_ratio, apply_rope=_apply_v41_rope)
    if module.is_index_source:
        module.indexer = CSA2Indexer(
            config=config, compress_ratio=module.compress_ratio, layer_idx=layer_idx, apply_rope=_apply_v41_rope,
        )

    return module


def _validate_source(module: nn.Module) -> None:
    """Reject obsolete or incomplete V4.1 trees before adopting their children."""
    if hasattr(module, "q_b_norm"):
        raise ValueError("CSA2 V4.1 source must not contain the obsolete q_b_norm module")
    required = ("config", "layer_idx", "num_heads", "num_key_value_groups", "compress_ratio",
                "is_kv_source", "is_index_source", "kv_source_layer_idx", "index_source_layer_idx",
                "candidate_source_layer_idx", "head_dim", "sliding_window", "scaling")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ValueError(f"CSA2 source is missing V4.1 attributes: {missing}")


class CompressedSparseAttention2Module(nn.Module):
    """Complete CSA2 algorithm with local preparation and identity exchange stages."""

    def __init__(
            self,
            module: nn.Module | None = None,
            *,
            config: Any = None,
            layer_idx: int = 0,
            replace_indexer: bool = True,
            module_fqn: str = "", context: Any = None,
    ) -> None:
        """Create from config or adopt a source module without replacing its parameters."""
        if (module is None) == (config is None):
            raise ValueError("CSA2 requires exactly one of config or module")
        if module is None:
            module = _build_parameters(config, layer_idx, module_fqn=module_fqn, context=context)
        else:
            _validate_source(module)
        super().__init__()
        for name, child in module._modules.items():  # pylint: disable=protected-access
            self.add_module(name, child)
        for name, parameter in module._parameters.items():  # pylint: disable=protected-access
            self.register_parameter(name, parameter)
        for name, buffer in module._buffers.items():  # pylint: disable=protected-access
            self.register_buffer(name, buffer, persistent=name not in module._non_persistent_buffers_set)
        if config is None and getattr(self, "o_a_proj", None) is not None:
            self.o_a_proj = Linear.from_linear(self.o_a_proj, num_groups=module.config.o_groups, name="o_a_proj")
        indexer = getattr(self, "indexer", None)
        if (
                replace_indexer
                and indexer is not None
                and not isinstance(indexer, CSA2Indexer)
        ):
            self.indexer = CSA2Indexer(indexer, apply_rope=_apply_v41_rope)
        self.config = module.config
        self.layer_idx = module.layer_idx
        self.num_heads = module.num_heads
        self.num_key_value_groups = module.num_key_value_groups
        self.num_groups = module.config.o_groups
        self.compress_ratio = module.compress_ratio
        self.is_kv_source = module.is_kv_source
        self.is_index_source = module.is_index_source
        self.kv_source_layer_idx = module.kv_source_layer_idx
        self.index_source_layer_idx = module.index_source_layer_idx
        self.candidate_source_layer_idx = module.candidate_source_layer_idx
        self.head_dim = module.head_dim
        self.rope_head_dim = module.config.qk_rope_head_dim
        self.sliding_window = module.sliding_window
        self.scaling = module.scaling
        self.indexer_gradient_divisor = 1
        # Children are adopted by identity; preserve their individual training modes.
        self.training = module.training

    def head_reducer(self) -> Callable | None:
        """Provide a TP sum for the detached teacher mass when main heads are sharded."""
        return None

    def query_partition(self, sequence_length: int, position_ids: torch.Tensor) -> tuple[int, int]:
        """Return the complete local sequence coordinates."""
        del position_ids
        return 0, sequence_length

    def _apply_swa_kv_qat(self, key_value: torch.Tensor) -> torch.Tensor:
        """Return unquantized SWA KV for the base implementation."""
        return key_value

    def _apply_main_kv_qat(self, compressed: torch.Tensor) -> torch.Tensor:
        """Return unquantized Main KV for the base implementation."""
        return compressed

    def _project_raw_kv(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Project and rotate the local raw K=V rows."""
        key_value = self.kv_norm(self.kv_proj(hidden_states)).unsqueeze(1)
        return self._apply_swa_kv_qat(_apply_v41_rope(key_value, cos, sin))

    def _project_query(
            self,
            hidden_states: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project and normalize the local query heads."""
        query_residual = self.q_a_norm(self.q_a_proj(hidden_states))
        return query_residual, self._expand_query(query_residual, cos, sin)

    def _expand_query(self, query_residual: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Expand main heads after low-rank query inputs have been dispatched."""
        query = self.q_b_proj(query_residual).view(*query_residual.shape[:2], -1, self.head_dim)
        # Preserve sequence-major storage for sparse attention while keeping the head-major API.
        return _apply_v41_rope(query, cos, sin, unsqueeze_dim=2).transpose(1, 2)

    def _validate_forward_inputs(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None,
            past_key_values: Any | None,
            kwargs: dict[str, Any],
    ) -> tuple[SharedCompressedAttentionState, SharedCompressedPackedSequence | None, int, int]:
        """Pop and validate the shared-attention keyword arguments."""
        if past_key_values is not None:
            raise NotImplementedError("shared compressed DSA training does not support KV cache")
        shared_state = kwargs.pop("shared_attention_state", None)
        if not isinstance(shared_state, SharedCompressedAttentionState):
            raise ValueError("shared_attention_state is required for shared compressed DSA")
        if attention_mask is not None:
            raise NotImplementedError(
                "shared compressed DSA consumes compact packed_seq_params instead of a dense mask"
            )
        batch_size, sequence_length, _ = hidden_states.shape
        packed_sequence = kwargs.pop("packed_seq_params", None)
        if packed_sequence is not None and not isinstance(
                packed_sequence, SharedCompressedPackedSequence
        ):
            raise TypeError(
                "packed_seq_params must be SharedCompressedPackedSequence, "
                f"got {type(packed_sequence).__name__}"
            )
        if "shared_attention_cp_context" in kwargs or "shared_attention_tp_context" in kwargs:
            raise ValueError("CSA2 parallel resources must be bound through its family, not forward kwargs")
        return shared_state, packed_sequence, batch_size, sequence_length

    def _resolve_packed_segments(
            self,
            packed_sequence: "SharedCompressedPackedSequence | None",
            batch_size: int,
            sequence_length: int,
            query_offset: int,
            global_sequence_length: int,
            device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, tuple, torch.Tensor | None]:
        """Validate packed document boundaries and derive local Q/K geometry.

        Both execution modes consume the same per-token tensors: document
        starts, per-query compressed-key minima and the packed causal upper
        bound. Python ``query_segments`` stay available for the eager fused
        kernels only; graph packing inputs never carry them.
        """
        segment_starts = None
        minimum_key_indices = None
        causal_upper = None
        ratio = max(1, self.compress_ratio)
        raw_end = query_offset + sequence_length
        query_segments = ((0, sequence_length, 0, raw_end // ratio, raw_end % ratio),)
        if packed_sequence is not None:
            if batch_size != 1:
                raise ValueError("V4.1 compact packed attention currently requires micro_batch_size=1")
            if (
                    packed_sequence.local_query_start != query_offset
                    or packed_sequence.local_query_length != sequence_length
                    or packed_sequence.global_sequence_length != global_sequence_length
            ):
                packed_shard = (
                    packed_sequence.local_query_start,
                    packed_sequence.local_query_length,
                    packed_sequence.global_sequence_length,
                )
                raise ValueError(
                    "packed sequence geometry does not match the local CP shard: "
                    f"packed={packed_shard}, "
                    f"attention={(query_offset, sequence_length, global_sequence_length)}"
                )
            prepared = packed_sequence.prepare(device, (self.compress_ratio,))
            segment_starts = prepared.local_segment_starts(device)
            if self.compress_ratio:
                minimum_key_indices = prepared.minimum_key_indices(device, self.compress_ratio)
                causal_upper = prepared.causal_key_upper_bounds(device, self.compress_ratio)
            if (self.candidate_source_layer_idx is not None
                    and not prepared.is_compression_aligned(ratio)):
                raise ValueError("candidate-pool packed attention still requires compression-aligned documents")
            query_segments = (
                None if prepared._restored_from_packing_tensors  # pylint: disable=protected-access
                else prepared.indexer_segments(ratio)
            )
        return segment_starts, minimum_key_indices, query_segments, causal_upper

    def prepare_document_inputs(self, hidden_states: torch.Tensor, position_ids: torch.Tensor,
                                packed: SharedCompressedPackedSequence | None) -> CSA2DocumentInputs:
        """Prepare mathematical document bounds without launching communication."""
        batch, length = hidden_states.shape[:2]
        offset, global_length = self.query_partition(length, position_ids)
        if packed is not None:
            packed = packed.prepare(hidden_states.device, (self.compress_ratio,))
        starts, minima, segments, upper = self._resolve_packed_segments(
            packed, batch, length, offset, global_length, hidden_states.device,
        )
        keys = (packed.compressed_key_length(self.compress_ratio) if packed is not None
                else global_length // max(1, self.compress_ratio))
        return CSA2DocumentInputs(packed, offset, global_length, starts, minima, segments, upper, keys)

    def prepare_compression(self, document: CSA2DocumentInputs, embeddings: dict,
                            device: torch.device) -> tuple:
        """Select complete local compression blocks and their original RoPE positions."""
        if not self.is_kv_source or self.compress_ratio <= 1:
            return None, None
        packed = document.packed
        if packed is None:
            if document.global_length % self.compress_ratio == 0:
                return None, None
            packed = SharedCompressedPackedSequence(torch.tensor((0, document.global_length)),
                                                     0, document.global_length, document.global_length)
        packed = packed.prepare(device, (self.compress_ratio,))
        plan = packed.block_plan(self.compress_ratio)
        positions = None if plan is None else packed.compressed_positions(plan, embeddings["compress"])
        return plan, positions

    def compress_key_value(self, hidden_states: torch.Tensor, embeddings: dict,
                           block_plan: Any, key_positions: tuple | None) -> tuple:
        """Call the compressor through its managed module boundary."""
        if not self.is_kv_source:
            return None, None
        if block_plan is None:
            return self.compressor(hidden_states, embeddings["compress"])
        return self.compressor(hidden_states, key_positions, block_plan)

    def _publish_compressed_kv(
            self, shared_state: SharedCompressedAttentionState, compressed: torch.Tensor,
            main_offset: int = 0,
    ) -> None:
        """Publish Main KV once while retaining its first-pass autograd edge.

        With low precision, CP producers pack before communication. Received
        packed banks pass through the precision hook without another quantization.
        Checkpoint replay retains the original shared bank until backward finishes.
        """
        if is_recomputing():
            return
        compressed = self._apply_main_kv_qat(compressed)
        shared_state.publish_compressed_kv(self.layer_idx, compressed, main_offset)

    def prepare_attention_inputs(self, hidden_states: torch.Tensor, embeddings: dict,
                                 shared_state: SharedCompressedAttentionState,
                                 document: CSA2DocumentInputs) -> CSA2AttentionInputs:
        """Prepare ready local operands for the common attention forward."""
        plan, key_positions = self.prepare_compression(document, embeddings, hidden_states.device)
        cos, sin = embeddings["compress" if self.compress_ratio else "main"]
        key_value = self._project_raw_kv(hidden_states, cos, sin)
        qr, query = self._project_query(hidden_states, cos, sin)
        latent, compressed = self.compress_key_value(hidden_states, embeddings, plan, key_positions)
        if compressed is not None:
            self._publish_compressed_kv(shared_state, compressed)
        indexed = self._run_indexer(hidden_states, qr, latent, embeddings, shared_state, document,
                                    block_plan=plan, key_position_embeddings=key_positions)
        return CSA2AttentionInputs(query, key_value, indexed)

    def exchange_attention(self, prepared: Any, shared_state: SharedCompressedAttentionState) -> CSA2AttentionInputs:
        """Keep local ready operands; CP members wait at this consumer boundary."""
        del shared_state
        return prepared

    def attach_batch_plan(self, document: CSA2DocumentInputs, plan: Any) -> CSA2DocumentInputs:
        """Reject CP metadata on local members instead of silently ignoring it."""
        if plan is not None:
            raise ValueError("cp_batch_plan requires an active CP member")
        return document

    def indexer_runtime_options(self, document: CSA2DocumentInputs,
                                shared_state: SharedCompressedAttentionState) -> dict:
        """Local selection needs no communication plan or owner-bank override."""
        del document, shared_state
        return {}

    def _run_indexer(
            self,
            hidden_states: torch.Tensor,
            query_residual: torch.Tensor,
            latent: torch.Tensor | None,
            position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
            shared_state: "SharedCompressedAttentionState",
            document: CSA2DocumentInputs,
            document_lengths: tuple[int, ...] = (),
            block_plan: Any = None,
            key_position_embeddings: tuple | None = None,
            prepare_attention: Callable[[], None] | None = None,
    ) -> Any | None:
        """Run the indexer on index-source layers and publish its forward outputs."""
        if not self.is_index_source:
            return None
        index_key = (
            None
            if self.indexer.owns_key
            else shared_state.require_index_key(self.kv_source_layer_idx, self.layer_idx)
        )
        candidate_blocks = (
            shared_state.require_candidate_blocks(
                self.candidate_source_layer_idx,
                self.layer_idx,
            )
            if self.indexer.uses_candidates else None
        )
        indexer_output = self.indexer(
            hidden_states,
            query_residual,
            latent,
            position_embeddings["compress"],
            prepare_attention=prepare_attention,
            index_key=index_key,
            candidate_blocks=candidate_blocks,
            query_offset=document.query_offset,
            minimum_key_indices=document.minimum_key_indices,
            query_segments=document.query_segments,
            block_plan=block_plan,
            key_position_embeddings=key_position_embeddings,
            document_lengths=document_lengths,
            causal_upper=document.causal_upper,
            **self.indexer_runtime_options(document, shared_state),
        )
        if self.indexer.owns_key:
            shared_state.publish_index_key(
                self.layer_idx,
                indexer_output.index_key_cache if indexer_output.index_key_cache is not None
                else indexer_output.index_key,
                plan=indexer_output.key_plan, owner_key=indexer_output.owner_index_key,
            )
        shared_state.publish_topk_indices(self.layer_idx, indexer_output.topk_indices)
        if indexer_output.candidate_blocks is not None:
            shared_state.publish_candidate_blocks(
                self.layer_idx,
                indexer_output.candidate_blocks,
            )
        return indexer_output

    @staticmethod
    def _owner_kl_inputs(indexer_output, compressed_kv, query_segments, main_key_offset):
        """Align the original owner's student and teacher prefixes without copying either bank."""
        index_key = indexer_output.index_key
        if indexer_output.owner_index_key is not None:
            index_key = indexer_output.owner_index_key
            owner_start = indexer_output.owner_key_offset
            offset = owner_start - main_key_offset
            if offset < 0 or offset + index_key.shape[1] > compressed_kv.shape[1]:
                raise ValueError("Main KV bank does not cover the original owner's KL prefix")
            compressed_kv = compressed_kv.narrow(1, offset, index_key.shape[1])
            main_key_offset = owner_start
        elif main_key_offset or compressed_kv.shape[1] != index_key.shape[1]:
            index_key = index_key[:, main_key_offset:main_key_offset+compressed_kv.shape[1]]
        selected = indexer_output.topk_indices
        if main_key_offset:
            selected = torch.where(selected >= 0, selected - main_key_offset, -1)
            if query_segments is not None:
                query_segments = tuple(
                    (start, end, first - main_key_offset, last - main_key_offset, residual)
                    for start, end, first, last, residual in query_segments
                )
        return index_key, compressed_kv, selected, query_segments

    def kl_group(self) -> Any:
        """Local and TP-only Indexers see all queries in a pack."""
        return None

    def _apply_indexer_loss(
            self,
            indexer_output: Any | None,
            query: torch.Tensor,
            compressed_kv: torch.Tensor | None,
            query_segments: tuple,
            main_key_offset: int = 0,
            partition: KLQueryPartition | None = None,
    ) -> torch.Tensor:
        """Auto-scale the query by the indexer KL loss when configured."""
        if (
                indexer_output is not None
                and self.training
                and self.indexer.loss_coeff
                and compressed_kv is not None
        ):
            index_key, compressed_kv, selected, query_segments = self._owner_kl_inputs(
                indexer_output, compressed_kv, query_segments, main_key_offset,
            )
            student, weights, teacher = indexer_output.index_query, indexer_output.merge_weight, query
            if partition is not None:
                if partition.ranges == ():
                    # Keep all three gradients connected, including the reverse Index K collective.
                    zero = sum(t[..., :0].sum(dtype=torch.float32) for t in (student, index_key, weights))
                    return aux_loss_auto_scale(query, zero, scale_reduce_groups=partition.groups)
                student, weights, teacher, selected, query_segments = partition.select(
                    student, weights, teacher, selected, query_segments, self.compress_ratio,
                )
            indexer_loss = dsa_indexer_kl(
                student,
                index_key,
                weights,
                teacher,
                compressed_kv,
                selected,
                self.sinks,
                attention_scale=self.scaling,
                loss_coeff=self.indexer.loss_coeff,
                query_chunk_size=self.indexer.query_chunk_size,
                teacher_reduce_sum=self.head_reducer(),
                layout=DsaQueryLayout(
                    compress_ratio=self.compress_ratio, segments=query_segments,
                    candidate_pool=self.candidate_source_layer_idx is not None,
                ) if query_segments is not None else None,
            )
            if partition is not None:
                indexer_loss = indexer_loss * partition.fraction
            if self.indexer_gradient_divisor > 1:
                # Split the replicated seed across a TP SUM while retaining the original scalar value.
                value = indexer_loss.detach()
                indexer_loss = value + (indexer_loss - value) / self.indexer_gradient_divisor
            if partition is None:
                query = aux_loss_auto_scale(query, indexer_loss)
            else:
                query = aux_loss_auto_scale(query, indexer_loss, scale_reduce_groups=partition.groups)
        return query

    def _run_sparse_attention(
            self, query: torch.Tensor, key_value: torch.Tensor, compressed_kv: torch.Tensor | None,
            topk_indices: torch.Tensor | None, query_offset: int, global_sequence_length: int,
            segment_starts: torch.Tensor | None, query_segments: tuple, raw_key_offset: int = 0,
            main_key_offset: int = 0, global_key_length: int | None = None,
    ) -> torch.Tensor:
        """Decode the raw bank after CP communication and attend in document coordinates."""
        if isinstance(key_value, CSA2CacheTensor):
            key_value = CSA2CacheQuantizer.dequantize(key_value)
        if isinstance(compressed_kv, CSA2CacheTensor):
            compressed_kv = CSA2CacheQuantizer.dequantize(compressed_kv)
        layout = DsaQueryLayout(
            compress_ratio=self.compress_ratio, query_offset=query_offset, segments=query_segments,
            segment_starts=segment_starts, head_sharded=self.head_reducer() is not None,
            candidate_pool=self.candidate_source_layer_idx is not None,
        )
        return deepseek_sparse_attention_compressed_banks(
            query, key_value, compressed_kv, topk_indices, self.sinks, scale=self.scaling,
            window=self.sliding_window, layout=layout, global_sequence_length=global_sequence_length,
            raw_key_offset=raw_key_offset, main_key_offset=main_key_offset, global_key_length=global_key_length,
        )

    def _project_output(
            self,
            attention_output: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            batch_size: int,
            sequence_length: int,
    ) -> torch.Tensor:
        """Undo RoPE and apply the grouped low-rank output projection."""
        attention_output = _apply_v41_rope(attention_output, cos, -sin, unsqueeze_dim=2)
        num_groups = attention_output.shape[2] * self.head_dim // self.o_a_proj.weight.shape[1]
        grouped = attention_output.reshape(batch_size, sequence_length, num_groups, -1)
        projected = self.o_a_proj(grouped)
        projected = projected.reshape(batch_size, sequence_length, -1)
        return self.o_b_proj(projected)

    def forward(
            self, hidden_states: torch.Tensor,
            position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
            position_ids: torch.Tensor, attention_mask: torch.Tensor | None,
            past_key_values: Any | None = None, **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        """Run common math; the family/framework owns distributed port conversion."""
        shared, packed, batch, length = self._validate_forward_inputs(
            hidden_states, attention_mask, past_key_values, kwargs,
        )
        document = self.prepare_document_inputs(hidden_states, position_ids, packed)
        document = self.attach_batch_plan(document, kwargs.get("cp_batch_plan"))
        prepared = self.prepare_attention_inputs(hidden_states, position_embeddings, shared, document)
        inputs = self.exchange_attention(prepared, shared)
        del prepared
        compressed, selected, main_offset = None, None, 0
        if self.compress_ratio:
            compressed = shared.require_compressed_kv(self.kv_source_layer_idx, self.layer_idx)
            selected = shared.require_topk_indices(self.index_source_layer_idx, self.layer_idx)
            main_offset = shared.compressed_kv_offsets.get(self.kv_source_layer_idx, 0)
        if isinstance(compressed, CSA2CacheTensor):
            # Share this layer's decode; the KL teacher detaches its view.
            compressed = CSA2CacheQuantizer.dequantize(compressed)
        mask = kwargs.get("kl_token_valid_mask", kwargs.get("token_valid_mask"))
        if (mask is not None and self.training and inputs.indexer_output is not None
                and self.indexer.loss_coeff and shared.kl_partition is None):
            shared.kl_partition = KLQueryPartition.build(
                mask, self.kl_group(), compact=document.query_segments is not None,
                indices=kwargs.get("kl_query_indices"),
            )
        query = self._apply_indexer_loss(inputs.indexer_output, inputs.query, compressed,
                                        document.query_segments, main_offset, shared.kl_partition)
        output = self._run_sparse_attention(
            query, inputs.key_value, compressed, selected, document.query_offset, document.global_length,
            document.segment_starts, document.query_segments, inputs.raw_key_offset, main_offset,
            document.global_key_length,
        )
        del inputs
        cos, sin = position_embeddings["compress" if self.compress_ratio else "main"]
        return self._project_output(output, cos, sin, batch, length), None
