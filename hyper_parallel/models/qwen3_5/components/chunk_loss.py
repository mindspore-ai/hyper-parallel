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
"""Model-integrated chunked CE for Qwen3.5 text and image-text training."""

from __future__ import annotations

from functools import wraps
from typing import Any

# This adapter follows the native PyTorch Transformers model contract.
import torch
from torch import nn

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput, chunked_cross_entropy
from hyper_parallel.distributed._builder.forward_rewriter import (
    _ForwardRewriteRequest,
    _commit_forward_rewrite,
)


_VLM_TYPES = ("qwen3_5", "qwen3_5_moe")
_TEXT_TYPES = ("qwen3_5_text", "qwen3_5_moe_text")


def _vlm_outputs(model: nn.Module, output_router_logits: bool | None, kwargs: dict[str, Any]) -> Any:
    """Run the visual backbone without passing labels or requesting router losses."""
    if output_router_logits is None:
        output_router_logits = getattr(model.config.text_config, "output_router_logits", False)
    if output_router_logits:
        raise NotImplementedError("Qwen VLM Chunk Loss does not yet aggregate router auxiliary loss")
    kwargs.pop("labels", None)
    if model.config.model_type == "qwen3_5_moe":
        kwargs["output_router_logits"] = False
    return model.model(use_cache=False, **kwargs)


def _text_outputs(model: nn.Module, output_router_logits: bool | None, kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """Preserve optional text MoE router logits and load balancing loss."""
    is_moe = model.config.model_type == "qwen3_5_moe_text"
    if is_moe:
        output_router_logits = (
            output_router_logits if output_router_logits is not None else model.config.output_router_logits
        )
        kwargs["output_router_logits"] = output_router_logits
    outputs = model.model(past_key_values=None, use_cache=False, **kwargs)
    aux_loss = None
    if is_moe and output_router_logits:
        # Keep optional MoE model imports out of dense-only registry discovery.
        from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # pylint: disable=C0415
            load_balancing_aux_loss,
        )

        aux_loss = load_balancing_aux_loss(
            outputs.router_logits, model.num_experts, model.num_experts_per_tok,
            kwargs.get("attention_mask"), kwargs.get("token_valid_mask"), kwargs,
        )
    return outputs, aux_loss


def _chunk_loss_forward(
    model: nn.Module,
    *,
    chunk_loss_targets: torch.Tensor,
    chunk_loss_mask: torch.Tensor | None,
    chunk_loss_chunk_size: int,
    chunk_loss_ignore_index: int,
    chunk_loss_fp32_accum: bool = False,
    chunk_loss_skip_ignored_tokens: bool = True,
    past_key_values: Any = None,
    use_cache: bool | None = None,
    output_router_logits: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    **kwargs: Any,
) -> ChunkedCausalLMOutput:
    """Keep CP-local hidden states and pre-shifted targets in the same order."""
    if past_key_values is not None or use_cache:
        raise ValueError("Qwen3.5 Chunk Loss training does not support KV cache")
    if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
        raise ValueError("Qwen3.5 Chunk Loss requires logits_to_keep=0")
    if kwargs.get("return_dict") is False:
        raise ValueError("Qwen3.5 Chunk Loss requires return_dict=True")
    multimodal = model.config.model_type in _VLM_TYPES
    if multimodal:
        outputs = _vlm_outputs(model, output_router_logits, kwargs)
        aux_loss = None
    else:
        outputs, aux_loss = _text_outputs(model, output_router_logits, kwargs)
    targets = chunk_loss_targets
    if chunk_loss_mask is not None:
        if chunk_loss_mask.shape != targets.shape:
            raise ValueError("Qwen3.5 Chunk Loss mask must match targets")
        targets = targets.masked_fill(~chunk_loss_mask.bool(), chunk_loss_ignore_index)
    # Targets have already been shifted globally before CP slicing. Never shift
    # again at either a CP boundary or a loss-chunk boundary.
    loss_sum = chunked_cross_entropy(
        outputs.last_hidden_state,
        targets,
        model.lm_head.weight,
        chunk_size=chunk_loss_chunk_size,
        ignore_index=chunk_loss_ignore_index,
        fp32_accum=chunk_loss_fp32_accum,
        skip_ignored_tokens=chunk_loss_skip_ignored_tokens,
    )
    return ChunkedCausalLMOutput(
        loss_sum=loss_sum,
        valid_token_count=targets.ne(chunk_loss_ignore_index).sum(),
        aux_loss=aux_loss,
        aux_loss_coef=None if multimodal else float(getattr(model, "router_aux_loss_coef", 0.0)),
        logits=None,
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        router_logits=None if multimodal else getattr(outputs, "router_logits", None),
    )


def bind_chunk_loss(model: nn.Module) -> None:
    """Route chunked training through the appropriate text or image-text backbone."""
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    multimodal = model_type in _VLM_TYPES
    if not multimodal and model_type not in _TEXT_TYPES:
        raise TypeError("Qwen3.5 Chunk Loss requires a Qwen3.5 text or image-text model")
    bound = "_hp_qwen_vlm_chunk_loss_bound" if multimodal else "_hp_qwen3_5_chunk_loss_bound"
    if getattr(model, bound, False):
        return
    if not isinstance(getattr(model, "model", None), nn.Module):
        raise TypeError("Qwen3.5 Chunk Loss requires a backbone at model.model")
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise TypeError("Qwen3.5 Chunk Loss requires a bias-free nn.Linear lm_head")
    original_forward = model.forward

    @wraps(original_forward)
    def forward(*args: Any, **kwargs: Any) -> Any:
        """Let visual parallel wrappers insert image features before computing loss."""
        if "chunk_loss_targets" not in kwargs:
            return original_forward(*args, **kwargs)
        if multimodal and ("vlm_cp_inputs" in kwargs or "encoder_parallel_plan" in kwargs):
            return original_forward(*args, **kwargs)
        if args:
            raise TypeError("Qwen3.5 Chunk Loss requires keyword model inputs")
        return _chunk_loss_forward(model, **kwargs)

    _commit_forward_rewrite(_ForwardRewriteRequest(model, forward, companion_attrs={bound: True}))
