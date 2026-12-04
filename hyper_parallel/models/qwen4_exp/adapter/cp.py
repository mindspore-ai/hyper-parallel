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
"""Contiguous training CP for Flash-Next's sequence-dependent decoder branches."""

from collections.abc import Callable
from functools import wraps
from inspect import signature
from typing import Any

from torch import Tensor, nn

from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.recipe_spec import inner_wrapper


def _local_slice(value: Tensor, context: CPContext) -> Tensor:
    if value.shape[1] % context.size:
        raise ValueError("Flash-Next requires sequence length divisible by CP size")
    partition = context.partition(value.shape[1] // context.size)
    return value.narrow(1, partition.offset, partition.lengths[partition.rank]).contiguous()


@inner_wrapper
def restore_backbone_outputs(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable:
    """Restore optional HF outputs before the LM head computes the router auxiliary loss."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward
    original_signature = signature(original)

    @wraps(original)
    def compute(*args, **kwargs):
        arguments = original_signature.bind(*args, **kwargs).arguments
        options = arguments.get("kwargs", {})
        if (arguments.get("cache") is not None or options.get("past_key_values") is not None
                or options.get("use_cache", target_module.config.text_config.use_cache)):
            raise ValueError("Flash-Next context parallelism requires use_cache=False")
        return_dict = kwargs.get("return_dict", target_module.config.return_dict)
        outputs = original(*args, **dict(kwargs, return_dict=True))
        batch, tokens = outputs.last_hidden_state.shape[:2]
        if outputs.router_logits is not None:
            outputs.router_logits = tuple(
                context.gather_sequence(logits.reshape(batch, -1, logits.shape[-1]))[0].flatten(0, 1)
                for logits in outputs.router_logits
            )
        if outputs.hidden_states is not None:
            outputs.hidden_states = tuple(
                context.gather_sequence(states)[0] if states is not None and states.shape[1] != tokens else states
                for states in outputs.hidden_states
            )
        if outputs.attentions is not None:
            outputs.attentions = tuple(
                context.gather_sequence(weights, dim=-2)[0] if weights is not None else None
                for weights in outputs.attentions
            )
        return outputs if return_dict else outputs.to_tuple()

    return compute


@inner_wrapper
def prepare_decoder_inputs(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
    shard_hidden_states: bool = False,
) -> Callable:
    """Split activations at the first layer and give GDN a local padding mask."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward

    uses_gdn = hasattr(target_module, "linear_attn")

    @wraps(original)
    def compute(hidden_states, position_embeddings, attention_mask=None, conv_mask=None, cache=None,
                ple_input_ids=None, **kwargs):
        if shard_hidden_states:
            hidden_states = _local_slice(hidden_states, context)
        if uses_gdn and conv_mask is not None:
            conv_mask = _local_slice(conv_mask, context)
        return original(hidden_states, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids, **kwargs)

    return compute


@inner_wrapper
def gather_mixer_output(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable:
    """Restore the global token order for the shared LM head and causal objective."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward

    @wraps(original)
    def compute(hyper_input):
        return context.gather_sequence(original(hyper_input))[0]

    return compute


@inner_wrapper
def gather_sequence_compute(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable:
    """Reconstruct the full QSA history before invoking native attention."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward

    @wraps(original)
    def compute(hidden_states, *args, **kwargs):
        full, part = context.gather_sequence(hidden_states)
        output = original(full, *args, **kwargs)
        length = hidden_states.shape[1]
        states, weights = output
        local_weights = None if weights is None else weights.narrow(-2, part.offset, length)
        return states.narrow(1, part.offset, length).contiguous(), local_weights

    return compute


@inner_wrapper
def gather_ple_inputs(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable:
    """Preserve PLE's full history while its enclosing GDN layer uses a local mask."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward

    @wraps(original)
    def compute(hidden_states, input_ids, cache, conv_mask=None):
        if conv_mask is not None and conv_mask.shape[1] == hidden_states.shape[1]:
            conv_mask = context.gather_sequence(conv_mask)[0]
        full, part = context.gather_sequence(hidden_states)
        output = original(full, input_ids, cache, conv_mask=conv_mask)
        return output.narrow(1, part.offset, hidden_states.shape[1]).contiguous()

    return compute


@inner_wrapper
def shard_mtp_embeddings(
    target_module: nn.Module, mesh: Any, tp_mesh: Any, cp_mesh: Any, ep_mesh: Any,
) -> Callable:
    """Pair each rank's MTP activations with its globally shifted embeddings."""
    del mesh, tp_mesh, ep_mesh
    context = CPContext(cp_mesh)
    original = target_module.forward

    @wraps(original)
    def compute(hidden_states, next_embeddings, position_ids, attention_mask):
        return original(hidden_states, _local_slice(next_embeddings, context), position_ids, attention_mask)

    return compute
