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
"""Optional MegaLMHead objective for native DeepSeek-V4.1 text training."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMLoss, ChunkedCausalLMOutput
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41ForCausalLM


class MegaLMHeadLoss(ChunkedCausalLMLoss):
    """Reuse the aligned-target protocol with HyperMulticore's full local projection.

    The objective owns only the parameter-free operator. The model's native
    terminal head still owns the weight and runs its usual module hooks.
    """

    def __init__(self, *, use_shmem: bool = False, max_tokens: int = 4096) -> None:
        """Configure the optional workspace.

        Args:
            use_shmem: Reuse a symmetric BF16 projection buffer during training.
            max_tokens: Maximum local microbatch size times sequence length.
        """
        super().__init__()
        if not isinstance(use_shmem, bool):
            raise TypeError("use_shmem must be a bool")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self.use_shmem = use_shmem
        self.max_tokens = max_tokens
        self._vocab_size = None
        self._mega_head = None

    def bind_model(self, model: nn.Module, distributed_setup: Any = None) -> None:
        """Validate the model and topology before importing the optional dependency.

        Args:
            model: Native DeepSeek-V4.1 model with a bias-free terminal head.
            distributed_setup: Trainer mesh used to verify the local vocabulary contract.
        """
        if not isinstance(model, DeepseekV41ForCausalLM):
            raise TypeError("MegaLMHeadLoss requires DeepseekV41ForCausalLM")
        partition = self._validate_distributed_contract(model, distributed_setup)
        if (self._parallel_size(distributed_setup, "pp_size") != 1
                or self._parallel_size(distributed_setup, "cp_size") != 1
                or (partition is not None and not partition.is_last)):
            raise NotImplementedError("MegaLMHeadLoss requires pp_size=1 and cp_size=1")
        if model.dspark is not None or getattr(model.config, "v41_dspark_depth", 0):
            raise NotImplementedError("MegaLMHeadLoss does not support DSpark")
        head = model.lm_head
        if (not isinstance(head, nn.Linear) or head.bias is not None
                or not getattr(head, "supports_chunked_cross_entropy", False)):
            raise TypeError("MegaLMHeadLoss requires a compatible bias-free terminal head")

        from hyper_multicore import MegaLMHead  # pylint: disable=import-outside-toplevel

        operator = MegaLMHead(use_shmem=self.use_shmem)
        if not isinstance(operator, nn.Module) or next(operator.parameters(), None) is not None:
            raise TypeError("MegaLMHead must be a parameter-free nn.Module")
        self._mega_head = operator
        self._vocab_size = head.out_features
        self._model_is_bound = True

    def prepare_model_inputs(
        self, model_inputs: Mapping[str, Any], loss_inputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Select the backend for this forward only, preserving ordinary and chunked calls."""
        prepared = super().prepare_model_inputs(model_inputs, loss_inputs)
        prepared["chunk_loss_backend"] = self._mega_head
        return prepared

    def forward(self, *, model_output: ChunkedCausalLMOutput, labels: torch.Tensor | None) -> torch.Tensor:
        """Match NPU NLL mean backward, which multiplies by a rounded FP32 reciprocal."""
        del labels
        count = model_output.valid_token_count.clamp_min(1).float()
        return model_output.loss_sum * count.reciprocal()

    def training_context(self) -> AbstractContextManager:
        """Keep symmetric storage alive across steps and close it before HCCL teardown."""
        if not self.use_shmem:
            return nullcontext()
        if not self._model_is_bound:
            raise RuntimeError("Bind MegaLMHeadLoss before allocating the workspace")
        return self._mega_head.shared_workspace(self.max_tokens, self._vocab_size)
