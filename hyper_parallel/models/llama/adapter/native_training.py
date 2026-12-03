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

"""Opt-in Llama execution with native statistics, GEMMs and BF16 boundaries."""
from __future__ import annotations
from typing import Any
import torch
from torch import nn
from torch.nn import functional
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding
from hyper_parallel.components.functional import native_rounding
from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.distributed.activation_checkpoint import configure_attention_checkpoint_cache
from hyper_parallel.distributed._builder.forward_rewriter import _ForwardRewriteRequest, _commit_forward_rewrite


def _saved_native(tensor: torch.Tensor) -> tuple:
    return ("native", tensor.detach(), tensor._version)


def _restore_native(value: tuple) -> torch.Tensor:
    _, tensor, version = value
    if tensor._version != version:
        raise RuntimeError("An activation saved by native-boundary execution was modified")
    return tensor


def _attention(
    module: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple,
    *,
    rebuild_layout: bool,
    rotary_layout: bool = False,
) -> tuple:
    shape = hidden_states.shape[:-1]
    heads = (*shape, -1, module.head_dim)
    query = module.q_proj(hidden_states).view(heads).transpose(1, 2)
    key = module.k_proj(hidden_states).view(heads).transpose(1, 2)
    value = module.v_proj(hidden_states).view(heads).transpose(1, 2)
    # The verified native Llama rotary producer constructs duplicated halves.
    query, key = native_rounding.paired_rotary(
        query, key, *position_embeddings, verify_coefficients=False, layout_boundary=rotary_layout
    )
    raw = functional.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, scale=module.scaling, is_causal=query.shape[2] > 1, enable_gqa=True
    )
    linear_input = raw.transpose(1, 2).contiguous().reshape(*shape, -1)
    if not rebuild_layout or not torch.is_grad_enabled():
        return module.o_proj(linear_input), None
    pointer, count = linear_input.data_ptr(), linear_input.numel()
    saved_raw, version = raw.detach(), raw._version

    def _pack(tensor: torch.Tensor) -> tuple:
        if tensor.data_ptr() == pointer and tensor.numel() == count:
            return ("layout", tuple(tensor.shape))
        return _saved_native(tensor)

    def _unpack(saved: tuple) -> torch.Tensor:
        if saved[0] != "layout":
            return _restore_native(saved)
        if saved_raw._version != version:
            raise RuntimeError("The saved attention output was modified")
        return saved_raw.transpose(1, 2).contiguous().reshape(saved[1])

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        return module.o_proj(linear_input), None


def _mlp(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    gate, up = module.gate_proj(hidden_states), module.up_proj(hidden_states)
    product = native_rounding.swiglu(gate, up)
    if not torch.is_grad_enabled():
        return module.down_proj(product)
    pointer, count = product.data_ptr(), product.numel()
    saved_gate, saved_up = gate.detach(), up.detach()
    versions = (gate._version, up._version)

    def _pack(tensor: torch.Tensor) -> tuple:
        if tensor.data_ptr() == pointer and tensor.numel() == count:
            return ("product", tuple(tensor.shape))
        return _saved_native(tensor)

    def _unpack(saved: tuple) -> torch.Tensor:
        if saved[0] != "product":
            return _restore_native(saved)
        if (saved_gate._version, saved_up._version) != versions:
            raise RuntimeError("The saved gate/up activations were modified")
        with torch.no_grad():
            return native_rounding.swiglu(saved_gate, saved_up).reshape(saved[1])

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        return module.down_proj(product)


class _LazyUpProjection:
    """Rebuild one native projection once for its two backward consumers."""

    def __init__(self, hidden_states: torch.Tensor, projection: nn.Linear) -> None:
        self.sources = (hidden_states.detach(), projection.weight.detach())
        if projection.bias is not None:
            self.sources += (projection.bias.detach(),)
        self.versions = tuple(value._version for value in self.sources)
        self.cached: torch.Tensor | None = None

    def __call__(self) -> torch.Tensor:
        if tuple(value._version for value in self.sources) != self.versions:
            raise RuntimeError("A projection source changed before activation reconstruction")
        if self.cached is None:
            with torch.no_grad():
                self.cached = functional.linear(*self.sources)
        return self.cached


def _mlp_with_rematerialized_up(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Drop the up activation, sharing its exact reconstruction across backward."""
    gate, up = module.gate_proj(hidden_states), module.up_proj(hidden_states)
    up_identity = (up.data_ptr(), up.numel())
    rebuild = _LazyUpProjection(hidden_states, module.up_proj)
    saved_gate, gate_version = gate.detach(), gate._version

    def _pack(tensor: torch.Tensor) -> tuple:
        if (tensor.data_ptr(), tensor.numel()) == up_identity:
            return ("up_projection", tuple(tensor.shape))
        return _saved_native(tensor)

    def _unpack(saved: tuple) -> torch.Tensor:
        if saved[0] == "up_projection":
            return rebuild().reshape(saved[1])
        if saved[0] == "product":
            if saved_gate._version != gate_version:
                raise RuntimeError("The saved gate activation was modified")
            with torch.no_grad():
                return native_rounding.swiglu(saved_gate, rebuild()).reshape(saved[1])
        return _restore_native(saved)

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        product = native_rounding.swiglu(gate, up)
    product_identity = (product.data_ptr(), product.numel())

    def _pack_down(tensor: torch.Tensor) -> tuple:
        if (tensor.data_ptr(), tensor.numel()) == product_identity:
            return ("product", tuple(tensor.shape))
        return _pack(tensor)

    with torch.autograd.graph.saved_tensors_hooks(_pack_down, _unpack):
        return module.down_proj(product)


def _rewrite_native_norm(module: nn.Module) -> None:
    """Replace normalization while retaining the source weight and keyword API."""

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize hidden activations with native rounding.

        Args:
            hidden_states: Source hidden activations.
        """
        return native_rounding.rms_norm(hidden_states, module.weight, module.variance_epsilon)

    _commit_forward_rewrite(_ForwardRewriteRequest(module, forward))


def _validate_native_training_model(model: nn.Module) -> None:
    """Require the source architecture and native coefficient producer we verified."""
    config = model.config
    if config.model_type != "llama" or config._attn_implementation != "sdpa":
        raise ValueError("Native-boundary Llama execution requires model_type=llama and SDPA")
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    if config.hidden_act != "silu" or config.hidden_size > 1024 or head_dim != 64:
        raise ValueError("Native-boundary execution requires SiLU, hidden size<=1024 and head dimension64")
    if config.attention_dropout != 0:
        raise ValueError("Native-boundary training currently requires zero attention dropout")
    producer = model.model.rotary_emb
    producer_forward = getattr(producer.forward, "__func__", producer.forward)
    if not isinstance(producer, LlamaRotaryEmbedding) or producer_forward is not LlamaRotaryEmbedding.forward:
        raise TypeError("Paired coefficients require the native Llama rotary producer")


def configure_native_training(
    model: nn.Module,
    *,
    attention_cache_regions: int = 0,
    rematerialize_up: bool = False,
    rotary_layout: bool = False,
    retain_up_layers: int = 0,
) -> nn.Module:
    """Select exact-boundary Llama training while preserving parameters and inference.

    Args:
        model: HF-native Llama model with its checkpoint regions already selected.
        attention_cache_regions: Prefix of existing regions caching attention outputs.
        rematerialize_up: Rebuild the native MLP up projection outside whole-layer checkpoints.
        rotary_layout: Write NPU rotary results in the attention/projection consumer layouts.
        retain_up_layers: Suffix layers retaining up activations instead of rebuilding them.

    Returns:
        The same model. All source Parameter objects and optimizer matrices remain unchanged.

    Notes:
        The NPU kernels require head dimension64, hidden size at most1024, SiLU,
        and native SDPA. Inference and masked/cache calls retain the source forward.
        Only first-order training is supported by the optional kernels.
    """
    _validate_native_training_model(model)
    if (
        isinstance(retain_up_layers, bool)
        or not isinstance(retain_up_layers, int)
        or not 0 <= retain_up_layers <= len(model.model.layers)
    ):
        raise ValueError("retain_up_layers must be an integer within the decoder layer count")
    if getattr(model, "_hp_native_training_configured", False):
        if getattr(model, "_hp_native_training_storage", (False, False, 0)) != (
            rematerialize_up,
            rotary_layout,
            retain_up_layers,
        ):
            raise ValueError("Native activation storage options cannot change after forward rewriting")
        return configure_attention_checkpoint_cache(model, attention_cache_regions)
    before = {name: id(parameter) for name, parameter in model.named_parameters()}
    for layer_index, layer in enumerate(model.model.layers):
        checkpointed = isinstance(layer, CheckpointWrapper)
        for module in layer.modules():
            if isinstance(module, LlamaRMSNorm):

                _rewrite_native_norm(module)
            elif isinstance(module, LlamaAttention):
                original = module.forward

                def forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: Any = None,
                    attention_mask: Any = None,
                    past_key_values: Any = None,
                    _module: nn.Module = module,
                    _original: Any = original,
                    _checkpointed: bool = checkpointed,
                    **kwargs: Any,
                ) -> Any:
                    """Keep native execution and source parameter ownership.

                    Args:
                        hidden_states: Input hidden activations.
                        position_embeddings: Position embeddings supplied by the caller.
                        attention_mask: Attention mask supplied by the caller.
                        past_key_values: Past key values supplied by the caller.
                        _module:  module supplied by the caller.
                        _original:  original supplied by the caller.
                        _checkpointed:  checkpointed supplied by the caller."""
                    if (
                        not _module.training
                        or position_embeddings is None
                        or attention_mask is not None
                        or past_key_values is not None
                        or kwargs.get("output_attentions", False)
                    ):
                        return _original(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )
                    return _attention(
                        _module,
                        hidden_states,
                        position_embeddings,
                        rebuild_layout=not _checkpointed,
                        rotary_layout=rotary_layout,
                    )

                _commit_forward_rewrite(_ForwardRewriteRequest(module, forward))
            elif isinstance(module, LlamaMLP) and not checkpointed:
                original = module.forward

                def forward(
                    x: torch.Tensor,
                    _module: nn.Module = module,
                    _original: Any = original,
                    _rebuild: bool = layer_index < len(model.model.layers) - retain_up_layers,
                ) -> torch.Tensor:
                    """Keep native execution and source parameter ownership.

                    Args:
                        x: Source activations.
                        _module:  module supplied by the caller.
                        _original:  original supplied by the caller.
                        _rebuild: Whether this layer rematerializes up activations."""
                    if not _module.training:
                        return _original(x)
                    if rematerialize_up and _rebuild and torch.is_grad_enabled():
                        return _mlp_with_rematerialized_up(_module, x)
                    return _mlp(_module, x)

                _commit_forward_rewrite(_ForwardRewriteRequest(module, forward))
    _rewrite_native_norm(model.model.norm)
    if before != {name: id(parameter) for name, parameter in model.named_parameters()}:
        raise RuntimeError("Native-boundary execution changed source Parameter identity")
    model._hp_native_training_configured = True
    model._hp_native_training_storage = (rematerialize_up, rotary_layout, retain_up_layers)
    return configure_attention_checkpoint_cache(model, attention_cache_regions)
