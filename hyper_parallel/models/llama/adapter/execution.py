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


"""Optional Llama fused execution preserving every source Parameter and optimizer matrix."""

from __future__ import annotations
from collections.abc import Callable
from typing import Any

import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as native_rope

from hyper_parallel.components.functional import apply_rotary_pos_emb, npu_fusion_attention_forward
from hyper_parallel.components.functional.swiglu import swiglu
from hyper_parallel.distributed.recipe_spec import forward_replacement


def _attention_forward(
    self: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    _rope_implementation: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Reuse native projections and generic GQA kernels without merging Muon matrices."""
    input_shape = hidden_states.shape[:-1]
    head_dim = self.head_dim
    query = self.q_proj(hidden_states).view(*input_shape, -1, head_dim).transpose(1, 2)
    key = self.k_proj(hidden_states).view(*input_shape, -1, head_dim).transpose(1, 2)
    value = self.v_proj(hidden_states).view(*input_shape, -1, head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    rope_function = apply_rotary_pos_emb if _rope_implementation is None else _rope_implementation
    query, key = rope_function(query, key, cos, sin, unsqueeze_dim=1)
    if past_key_values is not None:
        key, value = past_key_values.update(key, value, self.layer_idx)
    output, _ = npu_fusion_attention_forward(
        self,
        query,
        key,
        value,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        **kwargs,
    )
    output = output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(output), None


@forward_replacement
def make_attention_forward(mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any) -> Callable[..., Any]:
    """Select the generic fused kernel while preserving Q/K/V parameter ownership.

    Args:
        mesh: Declared device mesh.
        tp_mesh: Tp mesh supplied by the caller.
        cp_mesh: Cp mesh supplied by the caller.
        ep_mesh: Ep mesh supplied by the caller."""
    del mesh, ep_mesh
    if any(item is not None and item.size() > 1 for item in (tp_mesh, cp_mesh)):
        raise ValueError("This Llama fused execution recipe currently supports TP1/CP1 only")
    return _attention_forward


def _mlp_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fuse SiLU and multiplication without combining gate/up optimizer parameters."""
    if self.config.hidden_act != "silu":
        raise ValueError("The optional fused Llama MLP requires SiLU")
    gate, up = self.gate_proj(hidden_states), self.up_proj(hidden_states)
    return self.down_proj(swiglu(torch.cat((gate, up), dim=-1)))


@forward_replacement
def make_mlp_forward(mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any) -> Callable[..., Any]:
    """Select fused elementwise execution with unchanged projection matrices.

    Args:
        mesh: Declared device mesh.
        tp_mesh: Tp mesh supplied by the caller.
        cp_mesh: Cp mesh supplied by the caller.
        ep_mesh: Ep mesh supplied by the caller."""
    del mesh, ep_mesh
    if any(item is not None and item.size() > 1 for item in (tp_mesh, cp_mesh)):
        raise ValueError("This Llama fused execution recipe currently supports TP1/CP1 only")
    return _mlp_forward


def _attention_forward_native_rope(
    self: Any,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Isolate the GQA kernel change while retaining authoritative RoPE arithmetic."""
    return _attention_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values,
        _rope_implementation=native_rope,
        **kwargs,
    )


@forward_replacement
def make_attention_forward_native_rope(
    mesh: Any,
    tp_mesh: Any,
    cp_mesh: Any,
    ep_mesh: Any,
) -> Callable[..., Any]:
    """Select direct GQA with the source RoPE and unchanged optimizer matrices.

    Args:
        mesh: Declared device mesh.
        tp_mesh: Tp mesh supplied by the caller.
        cp_mesh: Cp mesh supplied by the caller.
        ep_mesh: Ep mesh supplied by the caller."""
    del mesh, ep_mesh
    if any(item is not None and item.size() > 1 for item in (tp_mesh, cp_mesh)):
        raise ValueError("This Llama fused execution recipe currently supports TP1/CP1 only")
    return _attention_forward_native_rope
