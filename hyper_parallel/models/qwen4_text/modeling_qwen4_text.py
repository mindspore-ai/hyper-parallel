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
"""Native Qwen4 decoder composition with shared sparse input handling."""

from typing import Any

from torch import nn
from transformers.models.qwen4.modeling_qwen4 import (
    Qwen4ForCausalLM as HFQwen4ForCausalLM, Qwen4PreTrainedModel,
    Qwen4TextModel as HFQwen4TextModel,
)

from hyper_parallel.models.qwen4_exp_text.modeling_qwen4_exp_text import QwenSparseTextMixin


class Qwen4TextModel(QwenSparseTextMixin, HFQwen4TextModel):
    """Keep official decoder, recurrent, residual and feed-forward components."""


class Qwen4ForCausalLM(HFQwen4ForCausalLM):
    """Retain official parameter names and LM loss while replacing only text input handling."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the native-model API."""
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Construct the text model once, preserving checkpoint parameter paths."""
        Qwen4PreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4TextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
