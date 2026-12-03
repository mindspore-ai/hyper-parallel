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


"""Optional loss-only Llama training with an unchanged native head reduction."""

from __future__ import annotations

import functools
from typing import Any

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from hyper_parallel.components.losses.native_projection_cross_entropy import NativeProjectionCausalLMLoss
from hyper_parallel.distributed._builder.forward_rewriter import (
    _ForwardRewriteRequest,
    _commit_forward_rewrite,
)


def _training_forward(
    model: nn.Module, loss_fn: NativeProjectionCausalLMLoss, kwargs: dict[str, Any]
) -> CausalLMOutputWithPast:
    """Keep native decoder execution and accept the original HF label fields."""
    labels = kwargs.pop("labels")
    targets = kwargs.pop("shift_labels", None)
    normalizer = kwargs.pop("num_items_in_batch", None)
    ignore_index = kwargs.pop("ignore_index", -100)
    if kwargs.get("past_key_values") is not None or kwargs.get("use_cache", False):
        raise ValueError("native projection loss training does not support KV cache")
    logits_to_keep = kwargs.pop("logits_to_keep", 0)
    if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
        raise ValueError("native projection loss requires logits_to_keep=0")
    if kwargs.get("return_dict") is False:
        raise ValueError("native projection loss requires return_dict=True")
    kwargs["use_cache"] = False
    outputs = model.model(**kwargs)
    loss = loss_fn.projection_loss(
        outputs.last_hidden_state, model.lm_head.weight, labels, targets, normalizer, ignore_index
    )
    return CausalLMOutputWithPast(
        loss=loss,
        logits=None,
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )


def bind_native_projection_loss(model: nn.Module, loss_fn: NativeProjectionCausalLMLoss) -> None:
    """Bind loss-only training while preserving parameters and inference forward.

    Args:
        model: Fully constructed HF-native Llama causal language model.
        loss_fn: Shared first-order native projection objective.
    """
    if getattr(model.config, "model_type", None) != "llama":
        raise TypeError("Llama native projection loss requires model_type=llama")
    if not isinstance(getattr(model, "model", None), nn.Module):
        raise TypeError("Llama native projection loss requires model.model")
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise TypeError("Llama native projection loss requires a bias-free linear head")
    owner = getattr(model, "_hp_native_projection_loss_owner", None)
    if owner is not None:
        if owner != id(loss_fn):
            raise ValueError("native projection loss is already bound to another objective")
        return
    original_forward = model.forward

    @functools.wraps(original_forward)
    def forward(*args: Any, **kwargs: Any) -> Any:
        """Forward."""
        if kwargs.get("labels") is None:
            return original_forward(*args, **kwargs)
        if args:
            raise TypeError("native projection loss training requires keyword model inputs")
        return _training_forward(model, loss_fn, kwargs)

    _commit_forward_rewrite(
        _ForwardRewriteRequest(model, forward, companion_attrs={"_hp_native_projection_loss_owner": id(loss_fn)})
    )
