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
"""Qwen4 decoder components with contiguous CP intervals and routed experts."""

from collections.abc import Callable
from functools import wraps
from typing import Any

import torch
from torch import Tensor, nn
from transformers import initialization as init
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.models.replacement import method_replacement

from .moe import Qwen4ExpTextSparseMoeBlock


class DecoderInitialization:
    """Initialize the same parallel parameters in the main and draft decoders."""

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        # HF custom-code initialization skips parent blocks without direct parameters.
        if isinstance(module, hf.Qwen4ExpTextTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)
            return
        if isinstance(module, GatedDeltaNetModule):
            init.ones_(module.dt_bias)
            init.uniform_(module.A_log, 0.01, 16)
            decay = module.A_log.to_local() if isinstance(module.A_log, DTensor) else module.A_log
            decay.log_()
        elif isinstance(module, GroupedExpertsModule):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down_proj, std=self.config.initializer_range)
        else:
            super()._init_weights(module)
            return
        module._hp_reset_after_materialization = False  # pylint: disable=protected-access


class _SequenceHistory:
    """Share CP transport while retaining HF parameter names and forward equations."""

    cp: CPContext | None = None

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the planner's sequence-ordered process group."""
        self.cp = binding.cp_context

    def gather_history(self, hidden_states: Tensor) -> tuple:
        """Restore sequence order before computing cross-token dependencies."""
        return self.cp.gather_sequence(hidden_states)


class Qwen4ExpTextAttention(_SequenceHistory, hf.Qwen4ExpTextAttention):
    """Keep global rotary positions and the full QSA selection mask."""

    def forward(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor | None]:
        """Return only this rank's query interval, including optional attention weights."""
        if self.cp is None:
            return super().forward(hidden_states, *args, **kwargs)
        full, partition = self.gather_history(hidden_states)
        states, weights = super().forward(full, *args, **kwargs)
        length = hidden_states.shape[1]
        if weights is not None:
            weights = weights.narrow(-2, partition.offset, length)
        return states.narrow(1, partition.offset, length).contiguous(), weights


class Qwen4ExpTextPLELayer(_SequenceHistory, hf.Qwen4ExpTextPLELayer):
    """Preserve n-gram and dilated convolution history even for short, padded shards."""

    def forward(self, hidden_states: Tensor, input_ids: Tensor, cache: Any = None,
                conv_mask: Tensor | None = None) -> Tensor:
        """Restore the local padding mask to the same length as the global token IDs."""
        if self.cp is None:
            return super().forward(hidden_states, input_ids, cache, conv_mask=conv_mask)
        full, partition = self.gather_history(hidden_states)
        if conv_mask is not None:
            conv_mask = self.cp.gather_sequence(conv_mask)[0]
        output = super().forward(full, input_ids, cache, conv_mask=conv_mask)
        return output.narrow(1, partition.offset, hidden_states.shape[1]).contiguous()


class Qwen4ExpTextDecoderLayer(hf.Qwen4ExpTextDecoderLayer):
    """Reuse the HF residual and injection sequence around parallel components."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, layer_idx: int, context: dict | None = None) -> None:
        """Keep HF linear attention until the recipe resolves the parallel topology."""
        GradientCheckpointingLayer.__init__(self)  # pylint: disable=non-parent-init-called
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = hf.Qwen4ExpTextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4ExpTextAttention(config, layer_idx)
        self.mlp = Qwen4ExpTextSparseMoeBlock(config, context)
        self.ple = None
        if layer_idx + 1 in config.ple_layer_ids:
            self.ple = Qwen4ExpTextPLELayer(config, layer_idx, config.ple_layer_ids.index(layer_idx + 1))
        self.attn_hyper_connection = hf.Qwen4ExpTextGatedResidual(config)
        self.mlp_hyper_connection = hf.Qwen4ExpTextGatedResidual(config)


@method_replacement
def qwen4_delta_rule(
    *, module: GatedDeltaNetModule, method_fqn: str, original_method: Callable, context: Any,
) -> Callable:
    """Use FP32 Q/K normalization as in the HF eager recurrence, after Ulysses exchange."""
    del method_fqn, context
    if module.backend != "eager":
        raise ValueError("The Qwen4 Exp reference delta rule requires the eager backend")

    @wraps(original_method)
    def run_local_core(operands: tuple, info: Any) -> Tensor:
        query, key, *rest = operands
        output = original_method((query.float(), key.float(), *rest), info)
        return output.to(query.dtype)

    return run_local_core
