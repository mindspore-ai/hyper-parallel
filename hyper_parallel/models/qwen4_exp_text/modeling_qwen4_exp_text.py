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
"""Native HF Qwen4Exp composition with compact sparse attention metadata."""

from typing import Any

import torch
from torch import nn
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM as HFQwen4ExpForCausalLM, Qwen4ExpPreTrainedModel,
    Qwen4ExpTextModel as HFQwen4ExpTextModel,
)

from hyper_parallel.components.modules.attention.gated_delta_net.gated_delta_net import GatedDeltaNetModule
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qwen_sparse_attention import (
    QwenSparseAttentionModule,
)


class QwenSparseTextMixin:
    """Keep the HF decoder and forward document boundaries to the attention family."""

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize recurrent decay in place, including after FSDP materialization."""
        if isinstance(module, GatedDeltaNetModule) or type(module).__name__ in (
                "Qwen4ExpTextGatedDeltaNet", "Qwen4TextGatedDeltaNet", "Qwen4MoeTextGatedDeltaNet"):
            # Keep layout-aware random initialization, then apply the elementwise
            # transform locally: Hyper DTensor does not dispatch log_ yet.
            module.dt_bias.fill_(1)
            module.A_log.uniform_(0.01, 16)
            decay = module.A_log.to_local() if hasattr(module.A_log, "to_local") else module.A_log
            decay.log_()
            return
        super()._init_weights(module)

    def forward(self, *args: Any, attention_mask: Any = None, **kwargs: Any) -> Any:
        """Bypass dense mask construction only for the integrated sparse text path."""
        packed = any(kwargs.get(name) is not None for name in ("actual_seq_len", "cu_seq_lens_q", "cu_seq_lens_k"))
        indexed = [layer for layer in self.layers if hasattr(layer, "self_attn")]
        sparse = bool(indexed) and all(isinstance(layer.self_attn, QwenSparseAttentionModule) for layer in indexed)
        if packed and (not sparse or len(indexed) != len(self.layers)):
            raise ValueError("Packed recurrent-layer reset has not been integrated")
        if packed and getattr(self.config, "ple_layer_ids", None):
            raise ValueError("Packed PLE history reset has not been integrated")
        if sparse:
            if attention_mask is not None:
                raise ValueError("Sparse training uses cumulative document boundaries, not custom masks")
            if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise ValueError("Sparse training does not support KV cache")
            attention_mask = {"indexed_attention": None, "linear_attention": None}
        # These belong to the enclosing HF LM loss, not attention or its kernels.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        return super().forward(*args, attention_mask=attention_mask, **kwargs)


class Qwen4ExpTextModel(QwenSparseTextMixin, HFQwen4ExpTextModel):
    """Retain the Exp decoder with the common sparse-training input contract."""


class Qwen4ExpForCausalLM(HFQwen4ExpForCausalLM):
    """Compose the text decoder directly; retain the HF LM forward and loss."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the framework's native-model API."""
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Use the original HF parameter names and initialization lifecycle."""
        # Construct the decoder once instead of allocating the stock text tree first.
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4ExpTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()
