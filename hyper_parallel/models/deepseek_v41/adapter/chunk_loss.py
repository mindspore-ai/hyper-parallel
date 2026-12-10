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
"""DeepSeek-V4.1 adapter for model-integrated Chunk Loss training."""

from __future__ import annotations

import functools
from typing import Any

# This model-family adapter follows the PyTorch-native V4.1 facade.
import torch
from torch import nn

from hyper_parallel.components.losses.chunked_cross_entropy import (
    ChunkedCausalLMOutput,
    chunked_cross_entropy,
)
from hyper_parallel.core.activation_memory.wrapper import ActivationWrapper
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.distributed._builder.forward_rewriter import (  # pylint: disable=protected-access
    _ForwardRewriteRequest,
    _commit_forward_rewrite,
    _restore_attr,
)


def _chunk_loss_forward(
    model: nn.Module,
    *,
    chunk_loss_targets: torch.Tensor,
    chunk_loss_mask: torch.Tensor | None,
    chunk_loss_chunk_size: int,
    chunk_loss_ignore_index: int,
    **model_inputs: Any,
) -> ChunkedCausalLMOutput:
    """Run the V4.1 backbone and calculate CE without full-sequence logits."""
    if model_inputs.get("past_key_values") is not None or model_inputs.get("use_cache"):
        raise ValueError("DeepSeek-V4.1 Chunk Loss does not support KV cache")
    if model_inputs.pop("return_dict", True) is False:
        raise ValueError("DeepSeek-V4.1 Chunk Loss requires return_dict=True")
    logits_to_keep = model_inputs.pop("logits_to_keep", 0)
    if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
        raise ValueError("DeepSeek-V4.1 Chunk Loss requires logits_to_keep=0")

    model_inputs["use_cache"] = False
    outputs = model.model(**model_inputs)
    hidden_states = outputs.last_hidden_state
    if chunk_loss_targets.dim() != 2 or hidden_states.shape[:2] != chunk_loss_targets.shape:
        raise ValueError(
            "DeepSeek-V4.1 Chunk Loss targets must match final hidden batch/sequence "
            f"dimensions, got hidden={tuple(hidden_states.shape)} and "
            f"targets={tuple(chunk_loss_targets.shape)}"
        )
    if chunk_loss_mask is not None:
        if chunk_loss_mask.shape != chunk_loss_targets.shape:
            raise ValueError("DeepSeek-V4.1 Chunk Loss mask must match targets")
        chunk_loss_targets = chunk_loss_targets.masked_fill(
            ~chunk_loss_mask.to(torch.bool), chunk_loss_ignore_index,
        )

    loss_sum = model.lm_head(
        hidden_states,
        chunk_loss_targets=chunk_loss_targets,
        chunk_loss_chunk_size=chunk_loss_chunk_size,
        chunk_loss_ignore_index=chunk_loss_ignore_index,
    )
    return ChunkedCausalLMOutput(
        loss_sum=loss_sum,
        valid_token_count=chunk_loss_targets.ne(chunk_loss_ignore_index).sum(),
        logits=None,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )


def bind_chunk_loss(model: nn.Module) -> None:
    """Atomically install the V4.1 Chunk Loss training forward."""
    if getattr(model, "_hp_deepseek_v41_chunk_loss_bound", False):
        return
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    architectures = getattr(config, "architectures", None) or ()
    if model_type != "deepseek_v4" or "DeepseekV41ForCausalLM" not in architectures:
        raise TypeError(
            "DeepSeek-V4.1 Chunk Loss adapter requires a DeepseekV4Config "
            "with architecture='DeepseekV41ForCausalLM'"
        )
    if not isinstance(getattr(model, "model", None), nn.Module):
        raise TypeError("DeepSeek-V4.1 Chunk Loss adapter requires a backbone at model.model")
    if getattr(model, "dspark", None) is not None:
        raise ValueError("DeepSeek-V4.1 Chunk Loss does not implement DSpark objectives")
    lm_head = getattr(model, "lm_head", None)
    while isinstance(lm_head, ActivationWrapper):
        lm_head = lm_head._wrapped_module  # pylint: disable=protected-access
    if not isinstance(lm_head, nn.Linear) or lm_head.bias is not None:
        raise TypeError("DeepSeek-V4.1 Chunk Loss adapter requires a bias-free nn.Linear lm_head")

    regular_head_forward = lm_head.forward

    @functools.wraps(regular_head_forward)
    def _chunk_head_forward(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "chunk_loss_targets" not in kwargs:
            return regular_head_forward(hidden_states, *args, **kwargs)
        # Enter through the module call so FSDP materializes the weight.
        return chunked_cross_entropy(
            to_local_if_dtensor(hidden_states),
            kwargs["chunk_loss_targets"],
            to_local_if_dtensor(lm_head.weight),
            chunk_size=kwargs["chunk_loss_chunk_size"],
            ignore_index=kwargs["chunk_loss_ignore_index"],
        )

    original_forward = model.forward

    @functools.wraps(original_forward)
    def _chunk_loss_aware_forward(*args: Any, **kwargs: Any) -> Any:
        if "chunk_loss_targets" not in kwargs:
            return original_forward(*args, **kwargs)
        if args:
            raise TypeError("DeepSeek-V4.1 Chunk Loss requires keyword model inputs")
        return _chunk_loss_forward(model, **kwargs)

    previous_head = _commit_forward_rewrite(_ForwardRewriteRequest(lm_head, _chunk_head_forward))
    try:
        _commit_forward_rewrite(
            _ForwardRewriteRequest(
                model,
                _chunk_loss_aware_forward,
                companion_attrs={"_hp_deepseek_v41_chunk_loss_bound": True},
            )
        )
    except BaseException:
        for name, previous_value in previous_head.items():
            _restore_attr(lm_head, name, previous_value)
        raise


__all__ = ["bind_chunk_loss"]
