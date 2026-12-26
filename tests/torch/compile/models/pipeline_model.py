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
"""Toy causal LM for the config-driven graph-mode pipeline example.

The model follows the ``TextTrainer`` contract: ``config.to_dict()`` is
available for logging and ``forward(**model_inputs, use_cache=False)`` returns
an output object with a ``loss``. Its top-level ``layers`` container is the
decoder partition point advertised through a minimal model adapter, so the
eager-style ``pipeline.split_points`` in ``pipeline.yaml`` addresses the same
container that eager ``partition_model`` would split.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.pipeline import PipelineAdapterSpec
from hyper_parallel.models.registry import register_model_adapter
from hyper_parallel.trainer.runtime.device import get_device_type

__all__ = [
    "PPDemoConfig",
    "PPDemoOutput",
    "PPDemoModel",
    "build_model",
]


class PPDemoConfig:
    """Minimal Transformers-style config exposing ``to_dict()``."""

    def __init__(self, vocab_size: int, dim: int, hidden_dim: int, num_layers: int) -> None:
        """Record the toy model dimensions and adapter identity."""
        self.vocab_size = vocab_size
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.model_type = "pp_demo"
        self.architectures = ["PPDemoForCausalLM"]
        self.tie_word_embeddings = False

    def to_dict(self) -> dict:
        """Return the JSON-serializable config mapping used by the Trainer."""
        return {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "vocab_size": self.vocab_size,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
        }


class PPDemoOutput:
    """Model output carrying the causal-LM ``loss`` and ``logits``."""

    def __init__(self, loss: torch.Tensor | None, logits: torch.Tensor) -> None:
        """Store the loss and logits."""
        self.loss = loss
        self.logits = logits


class PPDemoModel(nn.Module):
    """Embedding -> residual MLP blocks -> norm -> head causal LM."""

    def __init__(self, config: PPDemoConfig) -> None:
        """Build the embedding, repeated blocks, norm, and LM head."""
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(config.dim, config.hidden_dim),
                nn.GELU(),
                nn.Linear(config.hidden_dim, config.dim),
            )
            for _ in range(config.num_layers)
        )
        self.norm = nn.LayerNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs: Any,
    ) -> PPDemoOutput:
        """Run the LM trunk and build the shifted next-token loss.

        Args:
            input_ids: Token IDs of shape ``(batch, seq_len)``.
            labels: Optional unshifted token IDs of shape ``(batch, seq_len)``.
            use_cache: Accepted for the Trainer forward contract; unused.
            **kwargs: Ignored extra model inputs.

        Returns:
            Output exposing ``loss`` (``None`` without labels) and ``logits``.
        """
        del use_cache, kwargs
        hidden = self.tok_embeddings(input_ids)
        for layer in self.layers:
            hidden = hidden + layer(hidden)
        logits = self.lm_head(self.norm(hidden))

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
        return PPDemoOutput(loss=loss, logits=logits)


def _install_stage(model: nn.Module, partition: Any) -> None:
    """Accept eager partition metadata; graph mode only reads ``layers_fqn``."""
    del model, partition


def _pipeline_spec() -> PipelineAdapterSpec:
    """Advertise the top-level ``layers`` container to eager/graph PP."""
    return PipelineAdapterSpec("layers", _install_stage)


register_model_adapter(
    ModelAdapterSpec(
        architecture="PPDemoForCausalLM",
        model_type="pp_demo",
        pipeline_parallel=_pipeline_spec,
    )
)


def build_model(
    *,
    vocab_size: int,
    dim: int,
    hidden_dim: int,
    num_layers: int,
    distributed_setup: Any = None,
    **kwargs: Any,
) -> PPDemoModel:
    """YAML ``model`` factory: build the toy model on the current device.

    Args:
        vocab_size: Vocabulary size.
        dim: Hidden dimension.
        hidden_dim: MLP expansion dimension.
        num_layers: Number of repeated residual blocks.
        distributed_setup: Trainer distributed setup (unused).
        **kwargs: Ignored extra Trainer build kwargs.

    Returns:
        The materialized ``PPDemoModel`` on the current device.
    """
    del distributed_setup, kwargs
    config = PPDemoConfig(
        vocab_size=vocab_size,
        dim=dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )
    return PPDemoModel(config).to(torch.device(get_device_type()))
