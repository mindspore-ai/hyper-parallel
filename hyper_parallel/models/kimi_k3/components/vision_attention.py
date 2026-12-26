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
"""Activation-only K3 vision attention with optional sequence-to-head exchange."""
from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.distributed.context_parallel import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import current_encoder_attention_context


class KimiK3VisionAttention(nn.Module):
    """Keep the projection weights on the original MoonViT block."""

    def __init__(self, *, module_fqn: str) -> None:
        """Remember the exact block path for the runtime execution audit."""
        super().__init__()
        self.module_fqn = module_fqn

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                boundaries: torch.Tensor, kernel: Callable) -> torch.Tensor:
        """Apply bidirectional attention after the block's local rotary projection.

        Args:
            q: Local queries in sequence, head and head-width order.
            k: Local keys with the same layout.
            v: Local values with the same layout.
            boundaries: CPU cumulative lengths for the ordinary complete input.
            kernel: Existing K3 attention function returning flattened head rows.
        """
        context = current_encoder_attention_context()
        if context is None:
            return kernel(q, k, v, boundaries)
        context.record(self.module_fqn)
        context.validate_runtime_head_counts(
            module_fqn=self.module_fqn, query_heads=q.size(1), key_heads=k.size(1), value_heads=v.size(1),
        )
        if context.overlap:
            raise NotImplementedError("K3 vision requires encoder_parallel.overlap=false")
        mesh = context.cp_mesh

        def attend(start: int, size: int, lengths: tuple[int, ...]) -> torch.Tensor:
            """Trim padding for attention and restore it before the inverse exchange."""
            parts = tuple(x.narrow(0, start, size) for x in (q, k, v))
            if mesh.size() > 1:
                packed = torch.stack(parts)
                parts = ulysses_seq_to_head(packed, seq_dim=1, head_dim=2, cp_mesh=mesh).unbind(0)
            valid = sum(lengths)
            offsets = torch.tensor((0, *lengths), dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
            result = kernel(*(x[:valid] for x in parts), offsets)
            result = result.reshape(valid, *parts[0].shape[1:])
            padding = parts[0].size(0) - valid
            if padding:
                result = torch.cat((result, result.new_zeros((padding, *result.shape[1:]))))
            if mesh.size() > 1:
                result = ulysses_head_to_seq(result.contiguous(), seq_dim=0, head_dim=1, cp_mesh=mesh)
            return result.reshape(size, -1)

        if context.packed_sequence_lengths is not None:
            return attend(0, q.size(0), context.packed_sequence_lengths)
        outputs = []
        for segment in context.segments:
            length = segment.local_padded_length
            valid = length * mesh.size() if segment.is_dummy else segment.item.sequence_length
            outputs.append(attend(segment.packed_offset, length, (valid,)))
        return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]


def kimi_k3_vision_attention(*, module_fqn: str) -> KimiK3VisionAttention:
    """Build a visual attention boundary without moving any checkpoint keys."""
    return build_family(kimi_k3_vision_attention, module_fqn=module_fqn)


register_module_family(ModuleFamily(
    name="kimi_k3_vision_attention", baseline=kimi_k3_vision_attention,
    variants={"encoder": f"{__name__}.KimiK3VisionAttention"}, default_variant="encoder",
))
