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
"""Encoder-CP attention replacement for the GLM training vision tower."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionAttention

from hyper_parallel.components.ops import rope, vision_attention
from hyper_parallel.distributed.context_parallel import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import current_encoder_attention_context
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec
from hyper_parallel.models.glm5_next.components.vision_parallel import bind_vision_tower
from hyper_parallel.models.replacement import module_replacement


class Glm5NextEncoderParallelAttention(Glm5NextVisionAttention):
    """Use HF attention by default and segmented Ulysses in an active encoder context."""

    def __init__(self, module: Glm5NextVisionAttention, *, module_fqn: str) -> None:
        """Retain the source projections and record the final module path.

        Args:
            module: Native visual attention module to replace.
            module_fqn: Final path used by execution diagnostics.
        """
        super().__init__(module.config)
        self.qkv = module.qkv
        self.proj = module.proj
        self.q_norm = module.q_norm
        self.k_norm = module.k_norm
        self.module_fqn = module_fqn
        self.train(module.training)

    @classmethod
    def from_source(cls, source: Glm5NextVisionAttention, *,
                    module_fqn: str) -> "Glm5NextEncoderParallelAttention":
        """Retain source projections, parameter names, dtype, and training state.

        Args:
            source: Native visual attention module to replace.
            module_fqn: Final path used by execution diagnostics.
        """
        return cls(source, module_fqn=module_fqn)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                max_seqlen: int | None = None, **kwargs: Any) -> torch.Tensor:
        """Use native packed attention outside an active encoder execution.

        Args:
            hidden_states: Local image patch states.
            cu_seqlens: Packed image boundaries of the local segment table.
            position_embeddings: Axial RoPE cosine and sine for the local rows.
            max_seqlen: Maximum packed sequence length, unused by the segmented path.
        """
        context = current_encoder_attention_context()
        if context is None:
            return super().forward(hidden_states, cu_seqlens, position_embeddings=position_embeddings,
                                   max_seqlen=max_seqlen, **kwargs)
        context.record(self.module_fqn)
        count = hidden_states.shape[0]
        query, key, value = (
            tensor.reshape(count, self.num_heads, self.head_dim)
            for tensor in self.qkv(hidden_states).chunk(3, dim=-1)
        )
        query = self.q_norm(query)
        key = self.k_norm(key)
        if position_embeddings is None:
            raise ValueError(
                "segmented vision attention requires position embeddings; "
                f"module_fqn={self.module_fqn}"
            )
        cosine, sine = position_embeddings
        cosine, sine = cosine.unsqueeze(-2), sine.unsqueeze(-2)
        query = rope(query.float(), cosine, sine).to(value.dtype)
        key = rope(key.float(), cosine, sine).to(value.dtype)
        context.validate_runtime_head_counts(
            module_fqn=self.module_fqn, query_heads=query.shape[1],
            key_heads=key.shape[1], value_heads=value.shape[1],
        )
        if context.packed_sequence_lengths is not None:
            return self._packed_forward(query, key, value, context, count)
        outputs = []
        for segment in context.segments:
            start = segment.packed_offset
            stop = start + segment.local_padded_length
            q = ulysses_seq_to_head(query[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            k = ulysses_seq_to_head(key[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            v = ulysses_seq_to_head(value[start:stop], seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
            global_length = segment.local_padded_length * context.cp_mesh.size()
            key_length = global_length if segment.is_dummy else segment.item.sequence_length
            attended = _segmented_attention(q, k, v, key_length=key_length)
            outputs.append(ulysses_head_to_seq(attended, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh))
        return self.proj(torch.cat(outputs, dim=0).reshape(count, -1))

    def _packed_forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                        context: Any, count: int) -> torch.Tensor:
        """Exchange the whole packed shard once and attend each image separately.

        Packed sharding cuts a concatenated bucket, so one rank's segment slots
        do not line up with the image identities on its peers. Exchanging per
        segment therefore gathers another image's rows into this rank's
        attention. Exchanging the complete shard keeps CP-rank order equal to
        bucket order, and the image boundaries then isolate attention exactly.

        Args:
            query: Local packed query rows in sequence/head/dimension order.
            key: Local packed key rows in the same order.
            value: Local packed value rows in the same order.
            context: Active attention context carrying the image lengths.
            count: Number of local packed rows, including the tail padding.
        """
        q = ulysses_seq_to_head(query, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
        k = ulysses_seq_to_head(key, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
        v = ulysses_seq_to_head(value, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
        lengths = context.packed_sequence_lengths
        # Planned lengths larger than the local shard used to be clamped away, which
        # silently shrank the last image's attention window and only showed up as a
        # precision loss. Padding rows are the shorter direction and stay zero-filled.
        planned = sum(lengths)
        if planned > q.shape[0]:
            raise ValueError(
                "packed attention plan exceeds the local shard; "
                f"planned_rows={planned}; local_rows={q.shape[0]}; "
                f"sequence_lengths={tuple(lengths)}"
            )
        attended = []
        start = 0
        for length in lengths:
            stop = start + length
            if stop <= start:
                break
            attended.append(_segmented_attention(q[start:stop], k[start:stop], v[start:stop]))
            start = stop
        rows = torch.cat(attended, dim=0)
        if rows.shape[0] != q.shape[0]:
            rows = functional.pad(rows, (0, 0, 0, 0, 0, q.shape[0] - rows.shape[0]))
        output = ulysses_head_to_seq(rows, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
        return self.proj(output.reshape(count, -1))


def _segmented_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                         key_length: int | None = None) -> torch.Tensor:
    """Attend one image with the registered HyperParallel vision kernel.

    Using ``vision_attention`` keeps the sharded tower on the same operator as
    the native tower, so ``ops.attention`` selection, device dispatch and
    FP32 accumulation stay identical whether or not Encoder-CP is active.

    Args:
        query: Query rows in sequence/head/dimension order, including padding.
        key: Key rows in the same order.
        value: Value rows in the same order.
        key_length: Valid key/value prefix length, or None for a complete image.

    Returns:
        Attended rows in sequence/head/dimension order.
    """
    if key_length is not None:
        key = key[:key_length]
        value = value[:key_length]
    heads, head_dim = query.shape[1:]
    batch = tuple(
        tensor.transpose(0, 1).contiguous().view(1, heads, tensor.shape[0], head_dim)
        for tensor in (query, key, value)
    )
    return vision_attention(*batch)[0]


@module_replacement
def replace_vision_attention(*, module: Glm5NextVisionAttention,
                             module_fqn: str, context: Any) -> Glm5NextEncoderParallelAttention:
    """Install the visual attention replacement independent of runtime mode."""
    del context
    return Glm5NextEncoderParallelAttention.from_source(module, module_fqn=module_fqn)


def get_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare model-owned visual boundaries and the runtime binding."""
    return EncoderParallelAdapterSpec(
        # GLM model_sharding already owns the replicated vision leaves. A second
        # subtree declaration conflicts with those layouts under hybrid TP.
        isolated_subtrees=(),
        attention_pattern="model.visual.blocks.*.attn",
        replacement_attention_type=Glm5NextEncoderParallelAttention,
        bind=bind_vision_tower,
    )


__all__ = [
    "Glm5NextEncoderParallelAttention",
    "get_encoder_parallel_spec",
    "replace_vision_attention",
]
